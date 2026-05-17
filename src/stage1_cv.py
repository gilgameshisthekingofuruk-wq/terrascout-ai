"""
Stage-1 Computer Vision Pre-Processor.

Implements the local CV / ML pipeline required by the GeoAI-Explorer spec:
  - Canny + Sobel edge detection
  - Hough line and circle transforms
  - Detection of unnatural geometric patterns (90-degree corners, perfect circles)
    indicating hidden human-made structures (archaeology, ruins, infrastructure)

Each tile is processed independently and the filtered visualisations are
persisted alongside the originals so they can be displayed in the tile
inspection UI (carousel of filters → AI textual report).

Pure stdlib + numpy + Pillow + (optional) OpenCV.  If OpenCV is missing the
module falls back to a numpy-only implementation of the most useful filters
(Sobel + simple thresholding) so the pipeline still produces output.
"""

from __future__ import annotations

import io
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Optional imports — the module degrades gracefully when any are missing.
try:
    import cv2  # type: ignore

    HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore
    HAS_CV2 = False

try:
    import numpy as np

    HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    HAS_NUMPY = False

try:
    from PIL import Image

    HAS_PIL = True
except ImportError:
    Image = None  # type: ignore
    HAS_PIL = False


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class Stage1Result:
    """Container for the Stage-1 analysis of a single tile."""

    tile_id: str  # row/col tag, e.g. "R0C0"
    lat: Optional[float] = None
    lon: Optional[float] = None
    width: int = 0
    height: int = 0

    # Filter outputs as PNG bytes (so the UI can show them as images)
    edges_canny_png: Optional[bytes] = None
    edges_sobel_png: Optional[bytes] = None
    grayscale_png: Optional[bytes] = None
    overlay_png: Optional[bytes] = None  # original + detected lines/circles

    # Hough-detected primitives
    lines: List[Tuple[int, int, int, int]] = None  # [(x1,y1,x2,y2), ...]
    circles: List[Tuple[int, int, int]] = None  # [(cx, cy, radius), ...]
    right_angles: int = 0  # count of 90° corners

    # Anomaly score 0-100: higher = more man-made / archaeological signal
    anomaly_score: float = 0.0
    anomaly_label: str = "NATURAL"
    indicators: List[str] = None

    backend: str = "none"  # "opencv" | "numpy" | "none"
    error: Optional[str] = None

    def __post_init__(self):
        if self.lines is None:
            self.lines = []
        if self.circles is None:
            self.circles = []
        if self.indicators is None:
            self.indicators = []

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tile_id": self.tile_id,
            "lat": self.lat,
            "lon": self.lon,
            "size": [self.width, self.height],
            "lines_count": len(self.lines),
            "circles_count": len(self.circles),
            "right_angles": self.right_angles,
            "anomaly_score": round(self.anomaly_score, 2),
            "anomaly_label": self.anomaly_label,
            "indicators": list(self.indicators),
            "backend": self.backend,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_image(image: Any):
    """Accept PIL.Image, bytes, or filesystem path. Return RGB PIL.Image."""
    if not HAS_PIL:
        raise RuntimeError("Pillow is required for Stage-1 CV.")
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(image)).convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if hasattr(image, "convert"):
        return image.convert("RGB")
    raise TypeError(f"Unsupported image type: {type(image)}")


def _pil_to_png_bytes(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _np_to_png_bytes(arr) -> bytes:
    if not HAS_PIL:
        return b""
    if arr.ndim == 2:
        img = Image.fromarray(arr.astype("uint8"), mode="L")
    elif arr.ndim == 3 and arr.shape[2] == 3:
        img = Image.fromarray(arr.astype("uint8"), mode="RGB")
    else:
        return b""
    return _pil_to_png_bytes(img)


def _angle_between(x1, y1, x2, y2) -> float:
    """Return polar angle of segment in degrees [0, 180)."""
    dx, dy = x2 - x1, y2 - y1
    if dx == 0 and dy == 0:
        return 0.0
    deg = math.degrees(math.atan2(dy, dx)) % 180.0
    return deg


def _count_right_angles(
    lines: List[Tuple[int, int, int, int]], tol_deg: float = 8.0
) -> int:
    """Count near-90° intersections between line pairs (signal of buildings)."""
    if not lines or len(lines) < 2:
        return 0
    angles = [_angle_between(*l) for l in lines]
    cnt = 0
    n = len(angles)
    for i in range(n):
        for j in range(i + 1, n):
            diff = abs(angles[i] - angles[j])
            if 90 - tol_deg <= diff <= 90 + tol_deg:
                cnt += 1
    return cnt


# ---------------------------------------------------------------------------
# Anomaly scoring heuristic
# ---------------------------------------------------------------------------


def _score_anomaly(
    n_lines: int, n_circles: int, right_angles: int, width: int, height: int
) -> Tuple[float, str, List[str]]:
    """Heuristic 0-100 score combining geometric primitives.

    Higher score = more likely man-made structure / archaeological feature.
    """
    indicators: List[str] = []

    # Density: lines per Mpx
    mpx = max(1.0, (width * height) / 1_000_000.0)
    line_density = n_lines / mpx
    circle_density = n_circles / mpx
    ra_density = right_angles / mpx

    score = 0.0

    # Long straight lines = strong man-made signal
    if line_density > 10:
        score += 30
        indicators.append(f"high_line_density ({line_density:.1f}/Mpx)")
    elif line_density > 5:
        score += 18
        indicators.append(f"line_density ({line_density:.1f}/Mpx)")
    elif line_density > 2:
        score += 8
        indicators.append(f"low_line_density ({line_density:.1f}/Mpx)")

    # Right-angle intersections = canonical building signal
    if ra_density > 8:
        score += 35
        indicators.append(f"many_90deg_corners ({right_angles})")
    elif ra_density > 3:
        score += 22
        indicators.append(f"90deg_corners ({right_angles})")
    elif right_angles > 0:
        score += 8
        indicators.append(f"few_90deg_corners ({right_angles})")

    # Perfect circles = wells, towers, archaeological foundations
    if circle_density > 5:
        score += 25
        indicators.append(f"many_circles ({n_circles})")
    elif circle_density > 1:
        score += 14
        indicators.append(f"circular_features ({n_circles})")
    elif n_circles > 0:
        score += 5
        indicators.append(f"few_circles ({n_circles})")

    # Mixed signal bonus
    if n_lines > 0 and n_circles > 0 and right_angles > 0:
        score += 10
        indicators.append("mixed_geometric_signal")

    score = max(0.0, min(100.0, score))

    if score >= 70:
        label = "STRONG_MANMADE"
    elif score >= 45:
        label = "LIKELY_MANMADE"
    elif score >= 20:
        label = "AMBIGUOUS"
    elif score > 0:
        label = "MOSTLY_NATURAL"
    else:
        label = "NATURAL"

    return score, label, indicators


# ---------------------------------------------------------------------------
# OpenCV implementation
# ---------------------------------------------------------------------------


def _process_with_opencv(
    pil_img,
    *,
    hough_thresh: int = 80,
    hough_min_line: int = 30,
    hough_max_gap: int = 10,
    canny_lo: int = 60,
    canny_hi: int = 160,
) -> Dict[str, Any]:
    arr = np.array(pil_img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Canny
    edges_canny = cv2.Canny(gray, canny_lo, canny_hi, L2gradient=True)

    # Sobel — magnitude of horizontal+vertical gradient
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype("uint8")

    # Hough lines (probabilistic)
    raw_lines = cv2.HoughLinesP(
        edges_canny,
        rho=1,
        theta=np.pi / 180,
        threshold=hough_thresh,
        minLineLength=hough_min_line,
        maxLineGap=hough_max_gap,
    )
    lines: List[Tuple[int, int, int, int]] = []
    if raw_lines is not None:
        for ln in raw_lines:
            x1, y1, x2, y2 = ln[0]
            lines.append((int(x1), int(y1), int(x2), int(y2)))

    # Hough circles
    raw_circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=20,
        param1=120,
        param2=40,
        minRadius=8,
        maxRadius=120,
    )
    circles: List[Tuple[int, int, int]] = []
    if raw_circles is not None:
        for c in raw_circles[0]:
            cx, cy, r = c
            circles.append((int(cx), int(cy), int(r)))

    # Overlay visualisation
    overlay = arr.copy()
    for x1, y1, x2, y2 in lines[:300]:  # cap drawing for perf
        cv2.line(overlay, (x1, y1), (x2, y2), (94, 224, 255), 1, cv2.LINE_AA)
    for cx, cy, r in circles[:150]:
        cv2.circle(overlay, (cx, cy), r, (255, 184, 107), 1, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), 2, (255, 77, 94), 2, cv2.LINE_AA)

    return {
        "gray": gray,
        "canny": edges_canny,
        "sobel": mag_norm,
        "overlay": overlay,
        "lines": lines,
        "circles": circles,
        "backend": "opencv",
    }


# ---------------------------------------------------------------------------
# Numpy fallback (no OpenCV)
# ---------------------------------------------------------------------------


def _process_with_numpy(pil_img) -> Dict[str, Any]:
    arr = np.array(pil_img).astype("float32")
    if arr.ndim == 3:
        gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    else:
        gray = arr

    # Sobel via simple convolution
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype="float32")
    ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype="float32")
    pad = np.pad(gray, 1, mode="edge")
    gx = (
        kx[0, 0] * pad[:-2, :-2]
        + kx[0, 1] * pad[:-2, 1:-1]
        + kx[0, 2] * pad[:-2, 2:]
        + kx[1, 0] * pad[1:-1, :-2]
        + kx[1, 1] * pad[1:-1, 1:-1]
        + kx[1, 2] * pad[1:-1, 2:]
        + kx[2, 0] * pad[2:, :-2]
        + kx[2, 1] * pad[2:, 1:-1]
        + kx[2, 2] * pad[2:, 2:]
    )
    gy = (
        ky[0, 0] * pad[:-2, :-2]
        + ky[0, 1] * pad[:-2, 1:-1]
        + ky[0, 2] * pad[:-2, 2:]
        + ky[1, 0] * pad[1:-1, :-2]
        + ky[1, 1] * pad[1:-1, 1:-1]
        + ky[1, 2] * pad[1:-1, 2:]
        + ky[2, 0] * pad[2:, :-2]
        + ky[2, 1] * pad[2:, 1:-1]
        + ky[2, 2] * pad[2:, 2:]
    )
    mag = np.sqrt(gx * gx + gy * gy)
    if mag.max() > 0:
        mag = mag * (255.0 / mag.max())
    mag = mag.astype("uint8")

    # Cheap Canny-like: threshold on magnitude
    canny = (mag > 110).astype("uint8") * 255

    return {
        "gray": gray.astype("uint8"),
        "canny": canny,
        "sobel": mag,
        "overlay": np.array(pil_img),  # no overlay without cv2
        "lines": [],
        "circles": [],
        "backend": "numpy",
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def analyse_tile(
    image: Any,
    *,
    tile_id: str = "tile",
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    hough_thresh: int = 80,
    hough_min_line: int = 30,
    hough_max_gap: int = 10,
    canny_lo: int = 60,
    canny_hi: int = 160,
) -> Stage1Result:
    """Run the full Stage-1 pipeline on a single tile and return a Stage1Result.

    *image* can be a PIL.Image, raw bytes, or a filesystem path.
    """
    if not (HAS_NUMPY and HAS_PIL):
        return Stage1Result(
            tile_id=tile_id,
            lat=lat,
            lon=lon,
            error="numpy/Pillow not available",
            backend="none",
        )

    try:
        pil_img = _load_image(image)
    except Exception as e:
        return Stage1Result(
            tile_id=tile_id,
            lat=lat,
            lon=lon,
            error=f"image load failed: {e}",
            backend="none",
        )

    width, height = pil_img.size
    try:
        if HAS_CV2:
            out = _process_with_opencv(
                pil_img,
                hough_thresh=hough_thresh,
                hough_min_line=hough_min_line,
                hough_max_gap=hough_max_gap,
                canny_lo=canny_lo,
                canny_hi=canny_hi,
            )
        else:
            out = _process_with_numpy(pil_img)
    except Exception as e:
        logger.exception("Stage-1 processing failed for %s", tile_id)
        return Stage1Result(
            tile_id=tile_id,
            lat=lat,
            lon=lon,
            width=width,
            height=height,
            error=f"processing failed: {e}",
            backend="opencv" if HAS_CV2 else "numpy",
        )

    lines = out.get("lines", [])
    circles = out.get("circles", [])
    right_angles = _count_right_angles(lines)
    score, label, indicators = _score_anomaly(
        len(lines),
        len(circles),
        right_angles,
        width,
        height,
    )

    return Stage1Result(
        tile_id=tile_id,
        lat=lat,
        lon=lon,
        width=width,
        height=height,
        edges_canny_png=_np_to_png_bytes(out["canny"]),
        edges_sobel_png=_np_to_png_bytes(out["sobel"]),
        grayscale_png=_np_to_png_bytes(out["gray"]),
        overlay_png=_np_to_png_bytes(out["overlay"]),
        lines=lines,
        circles=circles,
        right_angles=right_angles,
        anomaly_score=score,
        anomaly_label=label,
        indicators=indicators,
        backend=out["backend"],
    )


def analyse_tiles(
    tiles: List[Dict[str, Any]], *, max_workers: int = 4, **kwargs
) -> List[Stage1Result]:
    """Process a list of tiles in parallel.

    Each *tiles* dict must contain at least ``bytes`` (PNG/JPEG) and may
    include ``row``, ``col``, ``lat``, ``lon``.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _one(t: Dict[str, Any]) -> Stage1Result:
        tid = t.get("tile_id") or f"R{t.get('row', '?')}C{t.get('col', '?')}"
        return analyse_tile(
            t.get("bytes"), tile_id=tid, lat=t.get("lat"), lon=t.get("lon"), **kwargs
        )

    results: List[Stage1Result] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_one, t): t for t in tiles}
        for fut in as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as e:
                t = futs[fut]
                results.append(
                    Stage1Result(
                        tile_id=f"R{t.get('row','?')}C{t.get('col','?')}",
                        error=f"thread error: {e}",
                        backend="none",
                    )
                )
    # Stable ordering by tile_id
    results.sort(key=lambda r: r.tile_id)
    return results


def aggregate(results: List[Stage1Result]) -> Dict[str, Any]:
    """Aggregate per-tile results into a global digest."""
    if not results:
        return {"tiles": 0}

    n = len(results)
    n_anom = sum(1 for r in results if r.anomaly_score >= 45)
    n_strong = sum(1 for r in results if r.anomaly_score >= 70)
    avg = sum(r.anomaly_score for r in results) / n
    top = sorted(results, key=lambda r: r.anomaly_score, reverse=True)[:10]

    label_counts: Dict[str, int] = {}
    for r in results:
        label_counts[r.anomaly_label] = label_counts.get(r.anomaly_label, 0) + 1

    return {
        "tiles": n,
        "avg_anomaly_score": round(avg, 1),
        "anomalous_tiles": n_anom,
        "strong_manmade_tiles": n_strong,
        "label_counts": label_counts,
        "top_tiles": [r.to_dict() for r in top],
        "backend": results[0].backend,
        "has_opencv": HAS_CV2,
    }


# ---------------------------------------------------------------------------
# Streamlit render
# ---------------------------------------------------------------------------


def render_stage1_cv_tab():
    """Streamlit page entry point for the Stage-1 CV pre-processor."""
    import streamlit as st
    from html import escape

    try:
        from src.foundry_context_bar import render_foundry_context_bar

        render_foundry_context_bar("Stage-1 CV Pre-Processor")
    except Exception:
        pass

    PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
    PAL_PANEL = "#0d1118"
    PAL_LINE = "rgba(220,230,245,0.08)"
    PAL_CYAN = "#5ee0ff"
    PAL_GOLD = "#ffb86b"
    PAL_GREEN = "#4ade80"
    PAL_RED = "#ff4d5e"
    PAL_TEXT = "#e6ecf3"
    PAL_TEXT_MID = "#9aa6b8"
    PAL_TEXT_DIM = "#5d6776"

    st.markdown(
        '<div class="pal-frame" style="margin-bottom:14px;">'
        f'<div style="font-family:{PAL_MONO};font-size:0.65rem;color:{PAL_TEXT_DIM};'
        'letter-spacing:0.18em;text-transform:uppercase;">'
        "Local CV / ML — Stage 1 of the GeoAI pipeline</div>"
        f'<div style="font-family:{PAL_MONO};font-size:1.15rem;color:{PAL_CYAN};'
        "letter-spacing:0.16em;text-transform:uppercase;font-weight:600;"
        'margin-top:2px;">Edge & Geometric Anomaly Scanner</div>'
        f'<div style="font-family:{PAL_MONO};font-size:0.72rem;color:{PAL_TEXT_MID};'
        'margin-top:4px;letter-spacing:0.04em;">'
        "Canny + Sobel + Hough lines/circles + 90° corner detection. "
        "Outputs filtered visualisations + anomaly score (0–100). "
        f'Backend: {"OpenCV" if HAS_CV2 else "numpy fallback"}.</div></div>',
        unsafe_allow_html=True,
    )

    if not HAS_CV2:
        st.warning(
            "OpenCV not installed — running in numpy fallback "
            "(no Hough transforms). Install with `pip install opencv-python-headless`."
        )

    upl = st.file_uploader(
        "Upload one or more satellite/aerial tiles (PNG/JPEG)",
        type=["png", "jpg", "jpeg", "tif", "tiff"],
        accept_multiple_files=True,
        key="stage1_upl",
    )

    cc = st.columns(5)
    with cc[0]:
        canny_lo = st.slider("Canny low", 10, 200, 60, 5, key="s1_clo")
    with cc[1]:
        canny_hi = st.slider("Canny high", 50, 400, 160, 10, key="s1_chi")
    with cc[2]:
        hough_thresh = st.slider("Hough thresh", 30, 200, 80, 5, key="s1_ht")
    with cc[3]:
        hough_min = st.slider("Min line len", 10, 200, 30, 5, key="s1_hm")
    with cc[4]:
        hough_gap = st.slider("Max line gap", 0, 50, 10, 1, key="s1_hg")

    if not upl:
        st.info("⬆ Upload at least one tile to run the analysis.")
        return

    if st.button(
        "⛛ RUN STAGE-1 ANALYSIS", type="primary", width='stretch', key="s1_run"
    ):
        with st.spinner(f"Processing {len(upl)} tile(s)…"):
            tiles_in: List[Dict[str, Any]] = []
            for i, f in enumerate(upl):
                tiles_in.append(
                    {
                        "tile_id": f.name,
                        "row": 0,
                        "col": i,
                        "bytes": f.read(),
                    }
                )
            results = analyse_tiles(
                tiles_in,
                max_workers=4,
                canny_lo=canny_lo,
                canny_hi=canny_hi,
                hough_thresh=hough_thresh,
                hough_min_line=hough_min,
                hough_max_gap=hough_gap,
            )

        digest = aggregate(results)

        # Aggregate strip
        st.markdown(
            '<div style="display:flex;gap:8px;margin:12px 0;">'
            f'<div style="flex:1;background:{PAL_PANEL};border:1px solid {PAL_LINE};'
            f'border-left:2px solid {PAL_CYAN};padding:10px 14px;border-radius:3px;">'
            f'<div style="font-family:{PAL_MONO};font-size:0.6rem;color:{PAL_TEXT_DIM};'
            'letter-spacing:0.12em;text-transform:uppercase;">TILES</div>'
            f'<div style="font-family:{PAL_MONO};font-size:1.4rem;color:{PAL_TEXT};'
            f'font-weight:600;">{digest["tiles"]}</div></div>'
            f'<div style="flex:1;background:{PAL_PANEL};border:1px solid {PAL_LINE};'
            f'border-left:2px solid {PAL_GOLD};padding:10px 14px;border-radius:3px;">'
            f'<div style="font-family:{PAL_MONO};font-size:0.6rem;color:{PAL_TEXT_DIM};'
            'letter-spacing:0.12em;text-transform:uppercase;">AVG SCORE</div>'
            f'<div style="font-family:{PAL_MONO};font-size:1.4rem;color:{PAL_GOLD};'
            f'font-weight:600;">{digest["avg_anomaly_score"]}</div></div>'
            f'<div style="flex:1;background:{PAL_PANEL};border:1px solid {PAL_LINE};'
            f'border-left:2px solid {PAL_RED};padding:10px 14px;border-radius:3px;">'
            f'<div style="font-family:{PAL_MONO};font-size:0.6rem;color:{PAL_TEXT_DIM};'
            'letter-spacing:0.12em;text-transform:uppercase;">STRONG SIGNAL</div>'
            f'<div style="font-family:{PAL_MONO};font-size:1.4rem;color:{PAL_RED};'
            f'font-weight:600;">{digest["strong_manmade_tiles"]}</div></div>'
            f'<div style="flex:1;background:{PAL_PANEL};border:1px solid {PAL_LINE};'
            f'border-left:2px solid {PAL_GREEN};padding:10px 14px;border-radius:3px;">'
            f'<div style="font-family:{PAL_MONO};font-size:0.6rem;color:{PAL_TEXT_DIM};'
            'letter-spacing:0.12em;text-transform:uppercase;">BACKEND</div>'
            f'<div style="font-family:{PAL_MONO};font-size:1rem;color:{PAL_TEXT};'
            f'font-weight:600;">{digest["backend"].upper()}</div></div>'
            "</div>",
            unsafe_allow_html=True,
        )

        # Per-tile carousel of filters + score
        for r in results:
            color = (
                PAL_RED
                if r.anomaly_score >= 70
                else PAL_GOLD if r.anomaly_score >= 45 else PAL_TEXT_MID
            )

            st.markdown(
                f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
                f"border-left:3px solid {color};border-radius:3px;padding:10px 14px;"
                'margin:14px 0 6px;">'
                '<div style="display:flex;justify-content:space-between;align-items:center;">'
                f'<div style="font-family:{PAL_MONO};color:{PAL_TEXT};">'
                f"<b>{escape(r.tile_id)}</b>  "
                f'<span style="color:{PAL_TEXT_DIM};">'
                f"{r.width}×{r.height} · lines:{len(r.lines)} · "
                f"circles:{len(r.circles)} · 90°:{r.right_angles}</span>"
                "</div>"
                f'<div style="font-family:{PAL_MONO};color:{color};font-weight:600;'
                f'letter-spacing:0.12em;">{r.anomaly_score:.0f}/100 · '
                f"{escape(r.anomaly_label)}</div>"
                "</div></div>",
                unsafe_allow_html=True,
            )

            if r.error:
                st.error(f"⚠ {r.error}")
                continue

            tabs = st.tabs(
                [
                    "Original (overlay)" if r.overlay_png else "Original",
                    "Grayscale",
                    "Canny edges",
                    "Sobel magnitude",
                ]
            )
            with tabs[0]:
                if r.overlay_png:
                    st.image(
                        r.overlay_png,
                        width='stretch',
                        caption="Cyan = Hough lines · Gold = Hough circles",
                    )
            with tabs[1]:
                if r.grayscale_png:
                    st.image(r.grayscale_png, width='stretch')
            with tabs[2]:
                if r.edges_canny_png:
                    st.image(r.edges_canny_png, width='stretch')
            with tabs[3]:
                if r.edges_sobel_png:
                    st.image(r.edges_sobel_png, width='stretch')

            if r.indicators:
                pills = "".join(
                    f'<span style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
                    f"color:{PAL_CYAN};padding:2px 8px;border-radius:2px;"
                    f"font-family:{PAL_MONO};font-size:0.7rem;"
                    f'letter-spacing:0.08em;margin-right:4px;">{escape(ind)}</span>'
                    for ind in r.indicators
                )
                st.markdown(
                    f'<div style="margin-top:6px;">{pills}</div>',
                    unsafe_allow_html=True,
                )


__all__ = [
    "Stage1Result",
    "analyse_tile",
    "analyse_tiles",
    "aggregate",
    "render_stage1_cv_tab",
    "HAS_CV2",
]
