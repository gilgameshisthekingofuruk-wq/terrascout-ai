"""
Tile Segmenter — split a satellite area into micro-tiles and feed each one to
a multimodal model (Ollama / local VLM / OpenAI / Anthropic / Gemini) for
per-tile analysis.

Pipeline:
    1. User draws or specifies a bounding box on the world map.
    2. The system downloads a high-resolution satellite image of the bbox.
    3. The image is split into NxM tiles (preserving lat/lon for each).
    4. Each tile is sent in parallel to the chosen multimodal model with a
       custom prompt (e.g. "describe what you see, list anomalies").
    5. Per-tile descriptions + JSON anomalies are aggregated, displayed in a
       grid, and exposed to keyword filtering.

Designed to plug into the existing GeoAnalyzer (download_image / split_image),
falling back to a pure-PIL split if SAM/leafmap stack is missing.
"""

import base64
import html as html_module
import io
import json
import logging
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import requests
import streamlit as st

logger = logging.getLogger(__name__)

PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
PAL_BG = "#06080d"
PAL_PANEL = "#0d1118"
PAL_CARD = "#11151d"
PAL_LINE = "rgba(220,230,245,0.08)"
PAL_LINE_2 = "rgba(220,230,245,0.16)"
PAL_CYAN = "#5ee0ff"
PAL_GOLD = "#ffb86b"
PAL_TEXT = "#e6ecf3"
PAL_TEXT_MID = "#9aa6b8"
PAL_TEXT_DIM = "#5d6776"
PAL_GREEN = "#4ade80"
PAL_RED = "#ff4d5e"
PAL_AMBER = "#ff9f1a"


def _esc(s):
    return html_module.escape(str(s)) if s is not None else "—"


# ---------------------------------------------------------------------------
# Backend detection
# ---------------------------------------------------------------------------
def _ollama_models() -> List[str]:
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        if r.ok:
            return [
                m.get("name", "") for m in r.json().get("models", []) if m.get("name")
            ]
    except Exception:
        pass
    return []


def _provider_options() -> List[str]:
    opts = []
    if os.environ.get("ANTHROPIC_API_KEY"):
        opts.append("anthropic:claude-sonnet-4-5")
    if os.environ.get("OPENAI_API_KEY"):
        opts.append("openai:gpt-4o")
        opts.append("openai:gpt-4o-mini")
    if os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
        opts.append("google:gemini-2.0-flash-exp")
    # DeepSeek (OCR-vision capable) — required by GeoAI-Explorer spec §3
    if os.environ.get("DEEPSEEK_API_KEY"):
        opts.append("deepseek:deepseek-vl2")
        opts.append("deepseek:deepseek-ocr")
    for m in _ollama_models():
        # Only include vision-capable Ollama models (heuristic by name)
        ml = m.lower()
        if any(
            t in ml
            for t in (
                "llava",
                "bakllava",
                "vision",
                "moondream",
                "minicpm",
                "qwen2.5-vl",
                "llama3.2-vision",
                "gemma3",
                "pixtral",
            )
        ):
            opts.append(f"ollama:{m}")
    return opts or ["fallback:rule-based"]


# ---------------------------------------------------------------------------
# Image acquisition
# ---------------------------------------------------------------------------
def _download_satellite_image(
    bbox: Tuple[float, float, float, float], zoom: int = 16
) -> Optional[bytes]:
    """Download a satellite GeoTIFF for the bbox. Falls back to single Esri tile."""
    min_lon, min_lat, max_lon, max_lat = bbox
    # Try samgeo if installed
    try:
        from samgeo.common import tms_to_geotiff

        out = "output/_tile_seg_in.tif"
        os.makedirs("output", exist_ok=True)
        tms_to_geotiff(
            output=out,
            bbox=[min_lon, min_lat, max_lon, max_lat],
            zoom=zoom,
            source="Satellite",
            overwrite=True,
        )
        with open(out, "rb") as fh:
            return fh.read()
    except Exception as e:
        logger.warning("samgeo download failed (%s) — falling back to mosaic.", e)

    # Pure-PIL mosaic from XYZ Esri tiles
    try:
        from PIL import Image
    except ImportError:
        st.error("Pillow required for tile fallback.")
        return None

    def _deg2num(lat, lon, z):
        lat_r = math.radians(lat)
        n = 2**z
        x = int((lon + 180.0) / 360.0 * n)
        y = int(
            (1.0 - math.log(math.tan(lat_r) + (1 / math.cos(lat_r))) / math.pi)
            / 2.0
            * n
        )
        return x, y

    x0, y0 = _deg2num(max_lat, min_lon, zoom)
    x1, y1 = _deg2num(min_lat, max_lon, zoom)
    w = (x1 - x0 + 1) * 256
    h = (y1 - y0 + 1) * 256
    if w * h > 12_000_000:
        st.error(f"Area too large for mosaic at zoom {zoom} ({w}x{h}px).")
        return None

    canvas = Image.new("RGB", (w, h))
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            url = (
                "https://server.arcgisonline.com/ArcGIS/rest/services/"
                f"World_Imagery/MapServer/tile/{zoom}/{y}/{x}"
            )
            try:
                r = requests.get(
                    url, timeout=8, headers={"User-Agent": "TerraScout/1.0"}
                )
                if r.ok:
                    img = Image.open(io.BytesIO(r.content)).convert("RGB")
                    canvas.paste(img, ((x - x0) * 256, (y - y0) * 256))
            except Exception:
                pass
    out = io.BytesIO()
    canvas.save(out, format="PNG")
    return out.getvalue()


def _split_image_to_tiles(
    img_bytes: bytes, rows: int, cols: int
) -> List[Dict[str, Any]]:
    """Split bytes into rows×cols tiles. Returns list of dicts with PNG bytes + idx."""
    try:
        from PIL import Image
    except ImportError:
        return []
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    W, H = img.size
    tw, th = W // cols, H // rows
    out = []
    for r in range(rows):
        for c in range(cols):
            box = (
                c * tw,
                r * th,
                (c + 1) * tw if c < cols - 1 else W,
                (r + 1) * th if r < rows - 1 else H,
            )
            crop = img.crop(box)
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            out.append(
                {
                    "row": r,
                    "col": c,
                    "idx": r * cols + c,
                    "bytes": buf.getvalue(),
                    "px_box": box,
                }
            )
    return out


def _attach_geocoords(tiles, bbox, rows, cols):
    """Attach (lat,lon) center to each tile based on bbox."""
    min_lon, min_lat, max_lon, max_lat = bbox
    dlat = (max_lat - min_lat) / rows
    dlon = (max_lon - min_lon) / cols
    for t in tiles:
        r, c = t["row"], t["col"]
        # row 0 = top = max_lat
        lat_center = max_lat - (r + 0.5) * dlat
        lon_center = min_lon + (c + 0.5) * dlon
        t["lat"] = round(lat_center, 6)
        t["lon"] = round(lon_center, 6)
        t["bbox"] = [
            round(min_lon + c * dlon, 6),
            round(max_lat - (r + 1) * dlat, 6),
            round(min_lon + (c + 1) * dlon, 6),
            round(max_lat - r * dlat, 6),
        ]
    return tiles


# ---------------------------------------------------------------------------
# Multimodal dispatch
# ---------------------------------------------------------------------------
def _b64(img_bytes: bytes) -> str:
    return base64.b64encode(img_bytes).decode("ascii")


def _vlm_ollama(model: str, prompt: str, img_bytes: bytes) -> str:
    try:
        r = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "prompt": prompt,
                "images": [_b64(img_bytes)],
                "stream": False,
                "options": {"temperature": 0.2},
            },
            timeout=180,
        )
        if r.ok:
            return r.json().get("response", "")
    except Exception as e:
        logger.warning("Ollama VLM failed: %s", e)
    return ""


def _vlm_openai(model: str, prompt: str, img_bytes: bytes) -> str:
    try:
        import openai

        client = openai.OpenAI()
        b64 = _b64(img_bytes)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
            max_tokens=600,
            temperature=0.2,
        )
        return resp.choices[0].message.content or ""
    except Exception as e:
        logger.warning("OpenAI VLM failed: %s", e)
        return ""


def _vlm_anthropic(model: str, prompt: str, img_bytes: bytes) -> str:
    try:
        import anthropic

        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=model,
            max_tokens=600,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": _b64(img_bytes),
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        return "".join(b.text for b in msg.content if hasattr(b, "text"))
    except Exception as e:
        logger.warning("Anthropic VLM failed: %s", e)
        return ""


def _vlm_gemini(model: str, prompt: str, img_bytes: bytes) -> str:
    try:
        import google.generativeai as genai

        key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not key:
            return ""
        genai.configure(api_key=key)
        m = genai.GenerativeModel(model)
        from PIL import Image

        img = Image.open(io.BytesIO(img_bytes))
        resp = m.generate_content([prompt, img])
        return resp.text or ""
    except Exception as e:
        logger.warning("Gemini VLM failed: %s", e)
        return ""


def _vlm_deepseek(model: str, prompt: str, img_bytes: bytes) -> str:
    """DeepSeek VLM via the OpenAI-compatible HTTP endpoint.

    DeepSeek exposes vision-capable models (deepseek-vl2, deepseek-ocr)
    through a chat-completions API at https://api.deepseek.com/v1.
    """
    try:
        key = os.environ.get("DEEPSEEK_API_KEY")
        if not key:
            return ""
        b64 = _b64(img_bytes)
        r = requests.post(
            "https://api.deepseek.com/v1/chat/completions",
            json={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{b64}"
                                },
                            },
                        ],
                    }
                ],
                "max_tokens": 600,
                "temperature": 0.2,
            },
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            timeout=120,
        )
        if r.ok:
            data = r.json()
            choices = data.get("choices") or []
            if choices:
                return (choices[0].get("message") or {}).get("content", "")
    except Exception as e:
        logger.warning("DeepSeek VLM failed: %s", e)
    return ""


def _vlm_dispatch(provider_model: str, prompt: str, img_bytes: bytes) -> str:
    """Route to the chosen backend."""
    if ":" not in provider_model:
        return ""
    prov, model = provider_model.split(":", 1)
    if prov == "ollama":
        return _vlm_ollama(model, prompt, img_bytes)
    if prov == "openai":
        return _vlm_openai(model, prompt, img_bytes)
    if prov == "anthropic":
        return _vlm_anthropic(model, prompt, img_bytes)
    if prov == "google":
        return _vlm_gemini(model, prompt, img_bytes)
    if prov == "deepseek":
        return _vlm_deepseek(model, prompt, img_bytes)
    if prov == "fallback":
        return "(fallback) tile size + dominant brightness only — install Ollama/anthropic/openai/gemini/deepseek for real VLM"
    return ""


def _process_tile(
    tile: Dict[str, Any], provider_model: str, prompt: str
) -> Dict[str, Any]:
    """Worker — analyse one tile."""
    t0 = time.time()
    full_prompt = (
        f"{prompt}\n\nGeographic context: tile centred at "
        f"({tile['lat']:.5f}, {tile['lon']:.5f}). "
        "Be concise (≤80 words). Then on a NEW line output a JSON object "
        "with keys: features (list of strings), anomalies (list of strings), "
        "keywords (list of single-word tags)."
    )
    text = _vlm_dispatch(provider_model, full_prompt, tile["bytes"])
    parsed = _try_parse_json(text)
    return {
        "idx": tile["idx"],
        "row": tile["row"],
        "col": tile["col"],
        "lat": tile["lat"],
        "lon": tile["lon"],
        "bbox": tile["bbox"],
        "raw": text,
        "summary": text.split("{")[0].strip()[:600],
        "json": parsed,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _try_parse_json(text: str) -> Dict[str, Any]:
    if not text:
        return {}
    # Find last {...} block
    start = text.rfind("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return {}
    blob = text[start : end + 1]
    try:
        return json.loads(blob)
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Hub context summary helper
# ---------------------------------------------------------------------------
def _hub_context_summary(lat: float, lon: float) -> str:
    """Quick text snapshot of data_hub for prompt injection."""
    try:
        from src.data_hub import get_hub_data

        hub = get_hub_data(lat, lon)
        scores = hub.get("scores", {}) or {}
        raw = hub.get("raw_data", {}) or {}
        weather = (raw.get("weather") or {}).get("current", {}) or {}
        soil_layers = (raw.get("soil") or {}).get("properties", {}).get("layers", [])
        ph = "?"
        for lay in soil_layers if isinstance(soil_layers, list) else []:
            if isinstance(lay, dict) and lay.get("name") == "phh2o":
                d = (lay.get("depths") or [{}])[0]
                v = (d.get("values") or {}).get("mean")
                if v:
                    ph = round(v / 10, 1)
        eq = (raw.get("earthquakes") or {}).get("features") or []
        lines = [
            f"Center: {lat:.4f}, {lon:.4f}",
            f"Overall posture: {hub.get('overall_label')} "
            f"({(hub.get('overall_score') or 0):.0f}/100)",
            "Top scores: "
            + ", ".join(
                f"{k}={int(float(v))}"
                for k, v in sorted(
                    scores.items(), key=lambda kv: float(kv[1] or 0), reverse=True
                )[:5]
            ),
            f"Weather: T={weather.get('temperature_2m','?')}°C, "
            f"H={weather.get('relative_humidity_2m','?')}%, "
            f"wind={weather.get('wind_speed_10m','?')}km/h",
            f"Soil pH: {ph}",
            f"Earthquakes (yr): {len(eq)}",
        ]
        return "\n".join(lines)
    except Exception as e:
        logger.warning("Hub context summary failed: %s", e)
        return f"Center: {lat:.4f}, {lon:.4f}"


# ---------------------------------------------------------------------------
# Streamlit page
# ---------------------------------------------------------------------------
def render_tile_segmenter_tab():
    """Main render."""
    try:
        from src.foundry_context_bar import render_foundry_context_bar

        render_foundry_context_bar("Tile Segmenter")
    except Exception:
        pass
    st.markdown(
        '<div class="pal-frame" style="margin-bottom:14px;">'
        f'<div style="font-family:{PAL_MONO};font-size:0.65rem;color:{PAL_TEXT_DIM};'
        'letter-spacing:0.18em;text-transform:uppercase;">'
        "Multimodal Tile Pipeline</div>"
        f'<div style="font-family:{PAL_MONO};font-size:1.15rem;color:{PAL_CYAN};'
        "letter-spacing:0.16em;text-transform:uppercase;font-weight:600;"
        'margin-top:2px;">Tile Segmenter</div>'
        f'<div style="font-family:{PAL_MONO};font-size:0.72rem;color:{PAL_TEXT_MID};'
        'margin-top:4px;letter-spacing:0.04em;">'
        "Splits any satellite area into micro-tiles and dispatches each one to "
        "a multimodal vision-language model. Per-tile descriptions, anomalies, "
        "and keywords are aggregated and made searchable."
        "</div></div>",
        unsafe_allow_html=True,
    )

    seed = st.session_state.get("local_ai_seed") or {}
    seed_summary = (seed or {}).get("summary", "")

    # --- Bounding box input ---
    with st.expander("Bounding box (lat/lon)", expanded=True):
        c1, c2 = st.columns(2)
        with c1:
            min_lat = st.number_input(
                "Min lat (south)",
                -90.0,
                90.0,
                float(seed.get("lat", 41.89)) - 0.01,
                format="%.5f",
                key="ts_minlat",
            )
            min_lon = st.number_input(
                "Min lon (west)",
                -180.0,
                180.0,
                float(seed.get("lon", 12.49)) - 0.01,
                format="%.5f",
                key="ts_minlon",
            )
        with c2:
            max_lat = st.number_input(
                "Max lat (north)",
                -90.0,
                90.0,
                float(seed.get("lat", 41.89)) + 0.01,
                format="%.5f",
                key="ts_maxlat",
            )
            max_lon = st.number_input(
                "Max lon (east)",
                -180.0,
                180.0,
                float(seed.get("lon", 12.49)) + 0.01,
                format="%.5f",
                key="ts_maxlon",
            )

    cc1, cc2, cc3, cc4 = st.columns(4)
    with cc1:
        rows = st.slider("Rows", 1, 8, 3, key="ts_rows")
    with cc2:
        cols = st.slider("Cols", 1, 8, 3, key="ts_cols")
    with cc3:
        zoom = st.slider("Sat. zoom", 13, 19, 16, key="ts_zoom")
    with cc4:
        parallel = st.slider("Parallel", 1, 8, 3, key="ts_par")

    providers = _provider_options()
    pc1, pc2 = st.columns([2, 1])
    with pc1:
        provider_model = st.selectbox(
            "Multimodal model",
            providers,
            key="ts_provider",
        )
    with pc2:
        st.markdown(
            f'<div style="font-family:{PAL_MONO};font-size:0.65rem;color:{PAL_TEXT_DIM};'
            f'padding-top:24px;">{len(providers)} backends available</div>',
            unsafe_allow_html=True,
        )

    prompt = st.text_area(
        "Per-tile prompt",
        seed.get("prompt")
        or "Describe this satellite tile in 1-2 sentences. List visible features "
        "(buildings, vegetation, water, roads, vehicles, anomalies, "
        "geometric patterns). Flag anything unusual or man-made hidden in "
        "vegetation, archaeological signatures, or industrial sites.",
        height=110,
        key="ts_prompt",
    )

    # Optional: enrich VLM prompt with hub context (zone-aware analysis)
    use_ctx = st.checkbox(
        "Inject zone context into per-tile prompt (uses Data Hub summary)",
        value=bool(seed_summary),
        key="ts_use_ctx",
    )
    if use_ctx:
        ctx_default = seed_summary or _hub_context_summary(
            (min_lat + max_lat) / 2,
            (min_lon + max_lon) / 2,
        )
        ctx_text = st.text_area(
            "Zone context (prepended to each tile prompt)",
            ctx_default[:2000],
            height=120,
            key="ts_ctx",
        )
        if ctx_text:
            prompt = (
                "Zone context (preliminary intelligence about the wider "
                f"area):\n{ctx_text}\n\nNow analyse THIS tile:\n{prompt}"
            )

    bc1, bc2, bc3 = st.columns([1, 1, 2])
    with bc1:
        run = st.button(
            "⛶ DISPATCH TILES", type="primary", width='stretch', key="ts_run"
        )
    with bc2:
        if st.button("🗑 Clear results", width='stretch', key="ts_clear"):
            st.session_state.pop("ts_results", None)
            st.rerun()

    # --- Run pipeline ---
    if run:
        bbox = (min_lon, min_lat, max_lon, max_lat)
        with st.spinner(f"Downloading satellite image @ zoom {zoom}…"):
            img = _download_satellite_image(bbox, zoom=zoom)
        if not img:
            st.error("Image download failed.")
            return
        st.image(img, caption="Source area", width='stretch')

        with st.spinner(f"Splitting into {rows}×{cols} = {rows*cols} tiles…"):
            tiles = _split_image_to_tiles(img, rows, cols)
            tiles = _attach_geocoords(tiles, bbox, rows, cols)

        st.markdown(
            f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_CYAN};'
            'padding:6px 0;letter-spacing:0.14em;">'
            f"⏵ DISPATCHING {len(tiles)} TILES → {provider_model}"
            "</div>",
            unsafe_allow_html=True,
        )
        progress = st.progress(0.0)
        results: List[Dict[str, Any]] = []

        with ThreadPoolExecutor(max_workers=parallel) as ex:
            futures = {
                ex.submit(_process_tile, t, provider_model, prompt): t for t in tiles
            }
            done = 0
            for fut in as_completed(futures):
                try:
                    res = fut.result()
                    results.append(res)
                except Exception as e:
                    logger.exception("Tile worker failed")
                    results.append(
                        {
                            "idx": -1,
                            "raw": f"ERROR: {e}",
                            "summary": "(error)",
                            "json": {},
                        }
                    )
                done += 1
                progress.progress(done / len(tiles))

        results.sort(key=lambda r: r.get("idx", 0))
        st.session_state["ts_results"] = {
            "bbox": bbox,
            "rows": rows,
            "cols": cols,
            "zoom": zoom,
            "model": provider_model,
            "prompt": prompt,
            "tiles": tiles,
            "image": img,
            "results": results,
            "ts": datetime.now(timezone.utc).isoformat() + "Z",
        }

    # --- Render results ---
    payload = st.session_state.get("ts_results")
    if not payload:
        return

    results = payload["results"]
    rows = payload["rows"]
    cols = payload["cols"]
    tiles = payload["tiles"]

    # Keyword filter
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_CYAN};'
        'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
        f"━ Aggregated Findings ({len(results)} tiles) ━</div>",
        unsafe_allow_html=True,
    )

    fc1, fc2, fc3 = st.columns([2, 1, 1])
    with fc1:
        kw = (
            st.text_input(
                "Filter by keyword (e.g. 'house', 'pool', 'ruins')", "", key="ts_filter"
            )
            .strip()
            .lower()
        )
    with fc2:
        only_anom = st.checkbox("Only anomalies", value=False, key="ts_only_a")
    with fc3:
        st.download_button(
            "📥 Export JSON",
            data=json.dumps(
                {
                    "bbox": payload["bbox"],
                    "model": payload["model"],
                    "ts": payload["ts"],
                    "results": results,
                },
                default=str,
                indent=2,
            ),
            file_name="tile_seg_results.json",
            mime="application/json",
            key="ts_dl",
            width='stretch',
        )

    def _matches(res):
        if only_anom and not (res.get("json") or {}).get("anomalies"):
            return False
        if kw:
            blob = (
                res.get("raw", "")
                + " "
                + " ".join((res.get("json") or {}).get("keywords", []))
                + " "
                + " ".join((res.get("json") or {}).get("features", []))
                + " "
                + " ".join((res.get("json") or {}).get("anomalies", []))
            ).lower()
            return kw in blob
        return True

    visible = [r for r in results if _matches(r)]
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_TEXT_MID};'
        'margin:4px 0 8px;">'
        f"{len(visible)} / {len(results)} tiles match filter</div>",
        unsafe_allow_html=True,
    )

    # Render grid
    for r in range(rows):
        cs = st.columns(cols)
        for c in range(cols):
            idx = r * cols + c
            tile = tiles[idx] if idx < len(tiles) else None
            res = next((x for x in results if x.get("idx") == idx), None)
            highlighted = res is not None and res in visible
            with cs[c]:
                if tile is None or res is None:
                    st.markdown("&nbsp;", unsafe_allow_html=True)
                    continue
                border = PAL_CYAN if highlighted else PAL_LINE
                opacity = "1" if highlighted else "0.35"
                anom = (res.get("json") or {}).get("anomalies") or []
                kws = (res.get("json") or {}).get("keywords") or []
                anom_pill = ""
                if anom:
                    anom_pill = (
                        f'<span style="background:{PAL_RED};color:#04060a;'
                        f"font-family:{PAL_MONO};font-size:0.55rem;"
                        "padding:1px 5px;border-radius:2px;"
                        'letter-spacing:0.08em;margin-right:4px;">'
                        f"⚠ {len(anom)}</span>"
                    )
                kw_pills = " ".join(
                    f'<span style="background:{PAL_PANEL};color:{PAL_CYAN};'
                    f"border:1px solid {PAL_CYAN}33;"
                    f"font-family:{PAL_MONO};font-size:0.55rem;"
                    "padding:1px 5px;border-radius:2px;"
                    "letter-spacing:0.06em;margin:0 2px 2px 0;"
                    f'display:inline-block;">{_esc(k)[:14]}</span>'
                    for k in kws[:5]
                )
                st.image(tile["bytes"], width='stretch')
                st.markdown(
                    f'<div style="background:{PAL_PANEL};border:1px solid {border};'
                    "border-radius:3px;padding:6px 8px;margin-bottom:8px;"
                    f'opacity:{opacity};">'
                    f'<div style="font-family:{PAL_MONO};font-size:0.58rem;'
                    f"color:{PAL_TEXT_DIM};letter-spacing:0.1em;"
                    'display:flex;justify-content:space-between;">'
                    f'<span>R{r}C{c} · {res["lat"]:.4f},{res["lon"]:.4f}</span>'
                    f'<span>{res.get("elapsed_s", 0)}s</span>'
                    "</div>"
                    f'<div style="margin-top:3px;">{anom_pill}'
                    '<span style="font-family:Inter;font-size:0.72rem;'
                    f'color:{PAL_TEXT};">{_esc(res["summary"])[:240]}</span>'
                    "</div>"
                    f'<div style="margin-top:4px;">{kw_pills}</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )

    # Anomaly digest
    all_anomalies = []
    for res in results:
        for a in (res.get("json") or {}).get("anomalies", []):
            all_anomalies.append(
                {
                    "tile": f"R{res['row']}C{res['col']}",
                    "lat": res["lat"],
                    "lon": res["lon"],
                    "anomaly": a,
                }
            )
    if all_anomalies:
        st.markdown(
            f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_RED};'
            'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
            f"⚠ ANOMALY DIGEST ({len(all_anomalies)})</div>",
            unsafe_allow_html=True,
        )
        st.dataframe(all_anomalies, width='stretch', hide_index=True)
