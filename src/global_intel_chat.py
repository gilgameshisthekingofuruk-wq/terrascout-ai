"""
Global Intelligence Chat — chat with an LLM over real-time global feeds.

Aggregates live data from open intelligence sources (USGS earthquakes,
NASA EONET, GDELT, NOAA alerts, NASA FIRMS, ReliefWeb, ISS, space weather)
and lets the user query that synthesised intelligence in natural language.

LLM dispatch order (first available wins):
    1. Anthropic Claude   (ANTHROPIC_API_KEY)
    2. OpenAI             (OPENAI_API_KEY)
    3. Google Gemini      (GOOGLE_API_KEY / GEMINI_API_KEY)
    4. Local Ollama       (http://localhost:11434)
    5. Rule-based summariser (always available)
"""

import html as html_module
import json
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests
import streamlit as st

logger = logging.getLogger(__name__)

PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
PAL_BG = "#06080d"
PAL_PANEL = "#0d1118"
PAL_LINE = "rgba(220,230,245,0.08)"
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
# Live feed aggregators (cached)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=600)
def _feed_usgs_earthquakes(min_mag=4.5):
    """USGS significant earthquakes last 24h."""
    try:
        url = (
            "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/"
            f"{min_mag}_day.geojson"
        )
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        data = r.json()
        out = []
        for feat in (data.get("features") or [])[:20]:
            props = feat.get("properties", {})
            geom = feat.get("geometry", {})
            coords = geom.get("coordinates", [None, None, None])
            out.append(
                {
                    "kind": "earthquake",
                    "title": props.get("title", ""),
                    "mag": props.get("mag"),
                    "place": props.get("place", ""),
                    "time": datetime.utcfromtimestamp(
                        (props.get("time") or 0) / 1000
                    ).isoformat()
                    + "Z",
                    "url": props.get("url", ""),
                    "lat": coords[1],
                    "lon": coords[0],
                    "depth_km": coords[2],
                }
            )
        return out
    except Exception as e:
        logger.warning("USGS feed failed: %s", e)
        return []


@st.cache_data(ttl=900)
def _feed_nasa_eonet():
    """NASA EONET active natural events (volcanoes, storms, fires, icebergs)."""
    try:
        r = requests.get(
            "https://eonet.gsfc.nasa.gov/api/v3/events",
            params={"status": "open", "limit": 30},
            timeout=10,
        )
        r.raise_for_status()
        data = r.json()
        out = []
        for ev in (data.get("events") or [])[:25]:
            cats = [c.get("title", "") for c in (ev.get("categories") or [])]
            geoms = ev.get("geometry") or []
            last = geoms[-1] if geoms else {}
            coords = last.get("coordinates", [None, None])
            if isinstance(coords, list) and len(coords) >= 2:
                lon, lat = coords[0], coords[1]
            else:
                lat, lon = None, None
            out.append(
                {
                    "kind": "eonet",
                    "title": ev.get("title", ""),
                    "categories": cats,
                    "date": last.get("date", ""),
                    "id": ev.get("id"),
                    "url": (
                        ev.get("link")
                        or ((ev.get("sources") or [{}])[0].get("url", ""))
                    ),
                    "lat": lat,
                    "lon": lon,
                }
            )
        return out
    except Exception as e:
        logger.warning("EONET feed failed: %s", e)
        return []


@st.cache_data(ttl=600)
def _feed_gdelt_top():
    """GDELT 2.0 top global news last 24h (no API key)."""
    try:
        r = requests.get(
            "https://api.gdeltproject.org/api/v2/doc/doc",
            params={
                "query": "(crisis OR conflict OR disaster OR breaking) sourcecountry:any",
                "mode": "ArtList",
                "format": "json",
                "maxrecords": 25,
                "sort": "datedesc",
                "timespan": "24h",
            },
            timeout=12,
        )
        if not r.ok:
            return []
        data = r.json()
        out = []
        for art in (data.get("articles") or [])[:20]:
            out.append(
                {
                    "kind": "news",
                    "title": art.get("title", ""),
                    "url": art.get("url", ""),
                    "domain": art.get("domain", ""),
                    "date": art.get("seendate", ""),
                    "language": art.get("language", "?"),
                    "country": art.get("sourcecountry", ""),
                }
            )
        return out
    except Exception as e:
        logger.warning("GDELT feed failed: %s", e)
        return []


@st.cache_data(ttl=600)
def _feed_noaa_alerts():
    """NOAA active weather alerts (US)."""
    try:
        r = requests.get(
            "https://api.weather.gov/alerts/active",
            headers={
                "User-Agent": "TerraScout-AI/1.0",
                "Accept": "application/geo+json",
            },
            params={"limit": 20, "severity": "Severe,Extreme"},
            timeout=10,
        )
        if not r.ok:
            return []
        data = r.json()
        out = []
        for feat in (data.get("features") or [])[:15]:
            props = feat.get("properties", {})
            out.append(
                {
                    "kind": "noaa",
                    "title": props.get("event", ""),
                    "headline": props.get("headline", ""),
                    "severity": props.get("severity", ""),
                    "area": props.get("areaDesc", ""),
                    "effective": props.get("effective", ""),
                    "expires": props.get("expires", ""),
                }
            )
        return out
    except Exception as e:
        logger.warning("NOAA feed failed: %s", e)
        return []


@st.cache_data(ttl=900)
def _feed_iss_position():
    """Current ISS position."""
    try:
        r = requests.get("https://api.wheretheiss.at/v1/satellites/25544", timeout=6)
        if r.ok:
            d = r.json()
            # wheretheiss.at returns lat/lon at top level
            return {
                "lat": float(d["latitude"]),
                "lon": float(d["longitude"]),
                "ts": d.get("timestamp"),
            }
    except Exception as e:
        logger.warning("ISS feed failed: %s", e)
    return {}


@st.cache_data(ttl=900)
def _feed_reliefweb():
    """ReliefWeb humanitarian disasters last 7 days."""
    try:
        r = requests.get(
            "https://api.reliefweb.int/v1/disasters",
            params={
                "appname": "terrascout",
                "sort[]": "date:desc",
                "limit": 12,
                "filter[field]": "status",
                "filter[value]": "current",
                "fields[include][]": "name,date,country.name,type.name,url",
            },
            timeout=10,
        )
        if not r.ok:
            return []
        data = r.json()
        out = []
        for it in (data.get("data") or [])[:15]:
            f = it.get("fields", {})
            out.append(
                {
                    "kind": "reliefweb",
                    "name": f.get("name", ""),
                    "date": (f.get("date") or {}).get("created", ""),
                    "country": ", ".join(
                        c.get("name", "") for c in (f.get("country") or [])
                    ),
                    "type": ", ".join(t.get("name", "") for t in (f.get("type") or [])),
                    "url": f.get("url", ""),
                }
            )
        return out
    except Exception as e:
        logger.warning("ReliefWeb feed failed: %s", e)
        return []


def collect_global_intel() -> Dict[str, Any]:
    """Aggregate every feed into a single dict (cached individually)."""
    return {
        "earthquakes": _feed_usgs_earthquakes(),
        "natural_events": _feed_nasa_eonet(),
        "news": _feed_gdelt_top(),
        "noaa_alerts": _feed_noaa_alerts(),
        "iss": _feed_iss_position(),
        "reliefweb": _feed_reliefweb(),
        "ts": datetime.now(timezone.utc).isoformat() + "Z",
    }


# ---------------------------------------------------------------------------
# LLM providers
# ---------------------------------------------------------------------------
def _build_system_prompt(intel: Dict[str, Any]) -> str:
    """System prompt fed to the LLM with the live feed snapshot."""
    summary_lines = [
        "You are a Palantir-style global intelligence analyst. The user can ask "
        "anything about the live world situation. Answer using ONLY the data "
        "below (last refresh inside this prompt). Cite specific events when "
        "possible. Be concise, factual, structured. Use markdown.",
        "",
        f"Snapshot timestamp: {intel.get('ts')}",
        "",
    ]

    eq = intel.get("earthquakes") or []
    if eq:
        summary_lines.append(f"## Active earthquakes (M≥4.5, 24h) — {len(eq)}")
        for e in eq[:10]:
            summary_lines.append(
                f"- M{e.get('mag')} {e.get('place')} @ {e.get('time')}"
            )

    eo = intel.get("natural_events") or []
    if eo:
        summary_lines.append(f"\n## NASA EONET active events — {len(eo)}")
        for e in eo[:10]:
            summary_lines.append(
                f"- {e.get('title')} [{', '.join(e.get('categories', []))}]"
            )

    nw = intel.get("news") or []
    if nw:
        summary_lines.append(f"\n## GDELT top news (24h) — {len(nw)}")
        for n in nw[:10]:
            summary_lines.append(
                f"- {n.get('title')} ({n.get('domain')}, {n.get('country')})"
            )

    no = intel.get("noaa_alerts") or []
    if no:
        summary_lines.append(f"\n## NOAA severe alerts — {len(no)}")
        for a in no[:8]:
            summary_lines.append(
                f"- {a.get('title')} [{a.get('severity')}] — {a.get('area', '')[:80]}"
            )

    rw = intel.get("reliefweb") or []
    if rw:
        summary_lines.append(f"\n## ReliefWeb active disasters — {len(rw)}")
        for r in rw[:8]:
            summary_lines.append(
                f"- {r.get('name')} ({r.get('country')}, {r.get('type')})"
            )

    iss = intel.get("iss") or {}
    if iss:
        summary_lines.append(f"\n## ISS position: {iss.get('lat')}, {iss.get('lon')}")

    return "\n".join(summary_lines)


def _llm_anthropic(system: str, user: str) -> Optional[str]:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic

        client = anthropic.Anthropic()
        msg = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=1500,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if hasattr(b, "text"))
    except Exception as e:
        logger.warning("Anthropic call failed: %s", e)
        return None


def _llm_openai(system: str, user: str) -> Optional[str]:
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    try:
        import openai

        client = openai.OpenAI()
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=1500,
            temperature=0.2,
        )
        return resp.choices[0].message.content
    except Exception as e:
        logger.warning("OpenAI call failed: %s", e)
        return None


def _llm_gemini(system: str, user: str) -> Optional[str]:
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
        model = genai.GenerativeModel("gemini-2.0-flash-exp", system_instruction=system)
        resp = model.generate_content(user)
        return resp.text
    except Exception as e:
        logger.warning("Gemini call failed: %s", e)
        return None


def _llm_ollama(system: str, user: str) -> Optional[str]:
    try:
        # Find first available model
        tags = requests.get("http://localhost:11434/api/tags", timeout=3).json()
        models = [m.get("name") for m in tags.get("models", []) if m.get("name")]
        if not models:
            return None
        prefer = ["llama3.1", "llama3", "qwen2.5", "mistral"]
        chosen = next((m for m in prefer if any(m in x for x in models)), models[0])
        r = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": chosen,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
            },
            timeout=120,
        )
        if r.ok:
            return r.json().get("message", {}).get("content")
    except Exception as e:
        logger.warning("Ollama call failed: %s", e)
    return None


def _llm_rule_based(system: str, user: str, intel: Dict[str, Any]) -> str:
    """Fallback when no LLM is available — keyword-based filter."""
    q = user.lower()
    matches = []

    def _add(label, items, keys):
        for it in items[:30]:
            text = " ".join(str(it.get(k, "")) for k in keys).lower()
            if any(w in text for w in q.split() if len(w) > 3):
                matches.append((label, it))

    _add("earthquake", intel.get("earthquakes", []), ["place", "title", "mag"])
    _add("natural", intel.get("natural_events", []), ["title", "categories"])
    _add("news", intel.get("news", []), ["title", "country", "domain"])
    _add("alert", intel.get("noaa_alerts", []), ["title", "headline", "area"])
    _add("disaster", intel.get("reliefweb", []), ["name", "country", "type"])

    if not matches:
        return (
            "**No LLM configured and no keyword match found.**\n\n"
            "Set `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GOOGLE_API_KEY`, "
            "or run a local Ollama instance to enable natural-language Q&A.\n\n"
            "Live feed snapshot:\n```\n" + system[:2000] + "\n```"
        )

    out = [f"**{len(matches)} matches** for `{user}`:"]
    for label, it in matches[:15]:
        out.append(f"- _{label}_ — {json.dumps(it)[:250]}")
    return "\n".join(out)


def _ask_llm(system: str, user: str, intel: Dict[str, Any]) -> str:
    """Try providers in order, fall back to rule-based."""
    for fn in (_llm_anthropic, _llm_openai, _llm_gemini, _llm_ollama):
        try:
            answer = fn(system, user)
            if answer:
                return answer
        except Exception:
            continue
    return _llm_rule_based(system, user, intel)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def _provider_status() -> List[Dict[str, Any]]:
    return [
        {"name": "Anthropic", "ok": bool(os.environ.get("ANTHROPIC_API_KEY"))},
        {"name": "OpenAI", "ok": bool(os.environ.get("OPENAI_API_KEY"))},
        {
            "name": "Gemini",
            "ok": bool(
                os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
            ),
        },
        {"name": "Ollama (local)", "ok": _ollama_alive()},
    ]


def _ollama_alive() -> bool:
    try:
        return requests.get("http://localhost:11434/api/tags", timeout=2).ok
    except Exception:
        return False


def render_global_intel_chat_tab():
    """Streamlit page entry point."""
    try:
        from src.foundry_context_bar import render_foundry_context_bar

        render_foundry_context_bar("Realtime Intel Chat")
    except Exception:
        pass
    st.markdown(
        '<div class="pal-frame" style="margin-bottom:14px;">'
        f'<div style="font-family:{PAL_MONO};font-size:0.65rem;color:{PAL_TEXT_DIM};'
        'letter-spacing:0.18em;text-transform:uppercase;">'
        "Global Intelligence Module</div>"
        f'<div style="font-family:{PAL_MONO};font-size:1.15rem;color:{PAL_CYAN};'
        "letter-spacing:0.16em;text-transform:uppercase;font-weight:600;"
        'margin-top:2px;">Realtime Intel Chat</div>'
        f'<div style="font-family:{PAL_MONO};font-size:0.72rem;color:{PAL_TEXT_MID};'
        'margin-top:4px;letter-spacing:0.04em;">'
        "Aggregates live USGS, NASA EONET, GDELT, NOAA, ReliefWeb and ISS feeds, "
        "and answers natural-language questions about the world right now."
        "</div></div>",
        unsafe_allow_html=True,
    )

    # Provider status row
    cols = st.columns(4)
    for col, p in zip(cols, _provider_status()):
        with col:
            color = PAL_GREEN if p["ok"] else PAL_TEXT_DIM
            sym = "✓" if p["ok"] else "·"
            st.markdown(
                f'<div style="font-family:{PAL_MONO};font-size:0.7rem;'
                f"border:1px solid {color}55;color:{color};padding:5px 8px;"
                'border-radius:2px;text-align:center;">'
                f'{sym} {p["name"]}</div>',
                unsafe_allow_html=True,
            )

    # Refresh button
    cc1, cc2 = st.columns([3, 1])
    with cc2:
        if st.button("🔄 Refresh feeds", key="gic_refresh", width='stretch'):
            st.cache_data.clear()
            st.rerun()

    with st.spinner("Pulling live global feeds…"):
        intel = collect_global_intel()

    # === Telemetry counters ===
    counts = {
        "EQ M≥4.5/24h": len(intel.get("earthquakes", [])),
        "EONET active": len(intel.get("natural_events", [])),
        "GDELT 24h": len(intel.get("news", [])),
        "NOAA alerts": len(intel.get("noaa_alerts", [])),
        "ReliefWeb": len(intel.get("reliefweb", [])),
        "ISS lat": (intel.get("iss") or {}).get("lat", "—"),
    }
    cols = st.columns(len(counts))
    for col, (k, v) in zip(cols, counts.items()):
        with col:
            st.markdown(
                f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
                f'border-left:2px solid {PAL_CYAN};padding:8px 10px;border-radius:3px;">'
                f'<div style="font-family:{PAL_MONO};font-size:0.6rem;'
                f'color:{PAL_TEXT_DIM};text-transform:uppercase;letter-spacing:0.12em;">'
                f"{_esc(k)}</div>"
                f'<div style="font-family:{PAL_MONO};font-size:1.2rem;color:{PAL_TEXT};'
                f'font-weight:600;font-variant-numeric:tabular-nums;">{_esc(v)}</div>'
                "</div>",
                unsafe_allow_html=True,
            )

    # === Chat ===
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_CYAN};'
        'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
        "━ Conversation ━</div>",
        unsafe_allow_html=True,
    )

    # Seed from zone dossier if present
    seed = st.session_state.pop("global_chat_seed", None)
    if seed and not st.session_state.get("gic_chat"):
        st.session_state["gic_chat"] = [
            {
                "role": "user",
                "content": f"Context from zone dossier:\n```\n{seed[:1500]}\n```\n\n"
                "Cross-reference this zone with current global events.",
            },
        ]

    chat = st.session_state.get("gic_chat", [])
    for msg in chat[-30:]:
        with st.chat_message(msg.get("role", "user")):
            st.markdown(msg.get("content", ""))

    user_msg = st.chat_input("Ask about real-time global intelligence…")
    if user_msg:
        st.session_state.setdefault("gic_chat", []).append(
            {
                "role": "user",
                "content": user_msg,
            }
        )
        system = _build_system_prompt(intel)
        with st.spinner("Thinking…"):
            answer = _ask_llm(system, user_msg, intel)
        st.session_state["gic_chat"].append(
            {
                "role": "assistant",
                "content": answer,
            }
        )
        st.rerun()

    # === Raw feed expander ===
    with st.expander("Raw live feed (snapshot)"):
        st.json({k: (len(v) if isinstance(v, list) else v) for k, v in intel.items()})
        for k in ("earthquakes", "natural_events", "news", "noaa_alerts", "reliefweb"):
            if intel.get(k):
                st.markdown(f"**{k}**")
                st.dataframe(intel[k][:15], width='stretch')
