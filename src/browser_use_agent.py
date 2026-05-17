"""
Browser-Use Agent integration — OSINT autonomous research.

Wraps the `browser-use` library (https://github.com/browser-use/browser-use)
to let an LLM autonomously navigate the web, gather news + live data for the
locked zone, and return structured findings.  The user can then chat with
the agent to drill down on specific questions.

Graceful degradation: if `browser-use` or an LLM provider is not installed,
we fall back to a simple HTTP-based OSINT pipeline (news APIs + Wikipedia +
Wikidata + DuckDuckGo) so the page is still useful.
"""

import asyncio
import html as html_module
import logging
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

import requests
import streamlit as st

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------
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


def _esc(s):
    return html_module.escape(str(s)) if s is not None else "—"


# ---------------------------------------------------------------------------
# Detection of optional deps
# ---------------------------------------------------------------------------
def _has_browser_use():
    try:
        import browser_use  # noqa: F401

        return True
    except ImportError:
        return False


def _llm_provider_available():
    """Return ('openai'|'anthropic'|'google'|'ollama', model) or (None, None)."""
    if os.environ.get("OPENAI_API_KEY"):
        return "openai", "gpt-4o"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic", "claude-sonnet-4-5"
    if os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
        return "google", "gemini-2.0-flash-exp"
    # Ollama — check if local server reachable
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        if r.ok:
            models = r.json().get("models", [])
            if models:
                return "ollama", models[0].get("name", "llama3.1")
    except Exception:
        pass
    return None, None


# ---------------------------------------------------------------------------
# Fallback OSINT pipeline (no browser-use needed)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=900)
def _fallback_wikipedia_summary(query: str) -> Dict[str, Any]:
    try:
        r = requests.get(
            "https://en.wikipedia.org/api/rest_v1/page/summary/"
            + requests.utils.quote(query),
            timeout=8,
        )
        if r.ok:
            return r.json()
    except Exception as e:
        logger.warning("Wikipedia fallback failed: %s", e)
    return {}


@st.cache_data(ttl=900)
def _fallback_news_search(query: str, limit: int = 6) -> List[Dict[str, Any]]:
    """Free OSINT news sources: GDELT + Wikipedia current events."""
    out = []
    # GDELT 2.0 free public endpoint
    try:
        r = requests.get(
            "https://api.gdeltproject.org/api/v2/doc/doc",
            params={
                "query": query,
                "mode": "ArtList",
                "format": "json",
                "maxrecords": limit,
                "sort": "datedesc",
            },
            timeout=10,
        )
        if r.ok:
            data = r.json()
            for art in (data.get("articles") or [])[:limit]:
                out.append(
                    {
                        "title": art.get("title", ""),
                        "url": art.get("url", ""),
                        "domain": art.get("domain", ""),
                        "date": art.get("seendate", ""),
                        "language": art.get("language", "?"),
                        "source": "GDELT",
                    }
                )
    except Exception as e:
        logger.warning("GDELT fallback failed: %s", e)
    return out


@st.cache_data(ttl=900)
def _fallback_overpass_landmarks(
    lat: float, lon: float, radius_km: int = 10
) -> List[Dict[str, Any]]:
    """Pull notable POIs/landmarks via Overpass for context."""
    try:
        from src.overpass_client import query_overpass

        r = radius_km * 1000
        q = f"""
        [out:json][timeout:30];
        (
          node["historic"](around:{r},{lat},{lon});
          node["tourism"~"^(museum|attraction|monument)$"](around:{r},{lat},{lon});
          node["amenity"="university"](around:{r},{lat},{lon});
        );
        out body 30;
        """
        data = query_overpass(q)
        out = []
        if isinstance(data, dict):
            for el in (data.get("elements") or [])[:30]:
                tags = el.get("tags", {}) if isinstance(el, dict) else {}
                if not tags.get("name"):
                    continue
                out.append(
                    {
                        "name": tags.get("name", ""),
                        "kind": tags.get("historic")
                        or tags.get("tourism")
                        or tags.get("amenity"),
                        "lat": el.get("lat"),
                        "lon": el.get("lon"),
                    }
                )
        return out
    except Exception as e:
        logger.warning("Overpass fallback failed: %s", e)
        return []


def _run_fallback_research(
    payload: Dict[str, Any], user_question: str
) -> Dict[str, Any]:
    """OSINT research without browser-use — uses public APIs."""
    lat = payload.get("lat", 0)
    lon = payload.get("lon", 0)
    summary = payload.get("summary", "")
    label = payload.get("label", "")

    # Build query from address if available
    query_parts = []
    if user_question:
        query_parts.append(user_question)
    else:
        query_parts.append("recent news events")
    query_parts.append(f"latitude {lat:.2f}")
    query_parts.append(f"longitude {lon:.2f}")
    query = " ".join(query_parts)

    findings = {
        "agent": "fallback-osint",
        "query": query,
        "timestamp": datetime.now(timezone.utc).isoformat() + "Z",
        "wiki": _fallback_wikipedia_summary(f"{lat},{lon}") or {},
        "news": _fallback_news_search(query),
        "landmarks": _fallback_overpass_landmarks(lat, lon),
        "context_summary": summary,
    }
    return findings


# ---------------------------------------------------------------------------
# Browser-use agent invocation
# ---------------------------------------------------------------------------
async def _run_browser_use(
    prompt: str, model_name: str, provider: str
) -> Dict[str, Any]:
    """Run browser-use Agent asynchronously and return its result."""
    try:
        from browser_use import Agent
    except ImportError:
        return {"error": "browser_use not installed"}

    # LLM selection
    llm = None
    try:
        if provider == "openai":
            from langchain_openai import ChatOpenAI

            llm = ChatOpenAI(model=model_name, temperature=0)
        elif provider == "anthropic":
            from langchain_anthropic import ChatAnthropic

            llm = ChatAnthropic(model=model_name, temperature=0)
        elif provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(model=model_name, temperature=0)
        elif provider == "ollama":
            from langchain_ollama import ChatOllama

            llm = ChatOllama(model=model_name, temperature=0)
    except ImportError as e:
        return {"error": f"LLM provider package not installed: {e}"}

    if llm is None:
        return {"error": "no LLM available"}

    try:
        agent = Agent(task=prompt, llm=llm)
        history = await agent.run(max_steps=15)
        result_text = ""
        try:
            result_text = history.final_result() or str(history)
        except Exception:
            result_text = str(history)
        return {
            "agent": f"browser-use+{provider}:{model_name}",
            "result": result_text,
            "steps": len(getattr(history, "history", []) or []),
            "timestamp": datetime.now(timezone.utc).isoformat() + "Z",
        }
    except Exception as e:
        logger.exception("browser-use run failed")
        return {"error": str(e)}


def _run_browser_use_sync(
    prompt: str, model_name: str, provider: str
) -> Dict[str, Any]:
    """Synchronous wrapper around the async agent runner."""
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(_run_browser_use(prompt, model_name, provider))
    except Exception as e:
        return {"error": f"event loop error: {e}"}
    finally:
        try:
            loop.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def render_browser_use_agent_tab():
    """Main page for the Browser-Use OSINT agent."""
    try:
        from src.foundry_context_bar import render_foundry_context_bar

        render_foundry_context_bar("Browser-Use Agent")
    except Exception:
        pass

    has_bu = _has_browser_use()
    provider, model = _llm_provider_available()

    # Header
    st.markdown(
        '<div class="pal-frame" style="margin-bottom:14px;">'
        f'<div style="font-family:{PAL_MONO};font-size:0.65rem;color:{PAL_TEXT_DIM};'
        'letter-spacing:0.18em;text-transform:uppercase;">'
        "Autonomous OSINT Module</div>"
        f'<div style="font-family:{PAL_MONO};font-size:1.15rem;color:{PAL_CYAN};'
        "letter-spacing:0.16em;text-transform:uppercase;font-weight:600;"
        'margin-top:2px;">Browser-Use Agent</div>'
        f'<div style="font-family:{PAL_MONO};font-size:0.72rem;color:{PAL_TEXT_MID};'
        'margin-top:4px;letter-spacing:0.04em;">'
        "Dispatches an autonomous browser agent (browser-use) to research news, "
        "live data, weather, and contextual intelligence for the active zone, "
        "then exposes a chat interface for follow-up questions."
        "</div></div>",
        unsafe_allow_html=True,
    )

    # Capability badges
    bu_badge = (
        f'<span style="font-family:{PAL_MONO};font-size:0.65rem;padding:3px 8px;'
        f"border-radius:2px;border:1px solid {PAL_GREEN if has_bu else PAL_RED}55;"
        f'color:{PAL_GREEN if has_bu else PAL_RED};margin-right:8px;">'
        f'{"✓ BROWSER-USE INSTALLED" if has_bu else "✗ BROWSER-USE MISSING"}</span>'
    )
    llm_badge = (
        f'<span style="font-family:{PAL_MONO};font-size:0.65rem;padding:3px 8px;'
        f"border-radius:2px;border:1px solid {PAL_GREEN if provider else PAL_GOLD}55;"
        f'color:{PAL_GREEN if provider else PAL_GOLD};">'
        f'{"✓ LLM "+ provider.upper() +" / "+ model if provider else "⚠ NO LLM CONFIGURED"}</span>'
    )
    st.markdown(bu_badge + llm_badge, unsafe_allow_html=True)

    payload = st.session_state.get("browser_use_payload")
    if not payload:
        st.info(
            "No zone payload received. Open Zone Dossier and click "
            "'Send to Browser-Use Agent' to seed this module."
        )
        st.markdown(
            f'<div style="margin-top:14px;font-family:{PAL_MONO};font-size:0.7rem;'
            f'color:{PAL_TEXT_DIM};">Or use the manual prompt below to ask anything.</div>',
            unsafe_allow_html=True,
        )

    # Manual prompt fallback
    with st.expander("Manual coordinates / prompt", expanded=not payload):
        c1, c2 = st.columns(2)
        with c1:
            man_lat = st.number_input(
                "Lat", -90.0, 90.0, 41.9028, format="%.5f", key="bua_lat"
            )
        with c2:
            man_lon = st.number_input(
                "Lon", -180.0, 180.0, 12.4964, format="%.5f", key="bua_lon"
            )
        man_prompt = st.text_area(
            "Initial research prompt",
            "Search for the latest news and live information about events at "
            f"this location ({man_lat}, {man_lon}). Include current temperature, "
            "any active conflicts/disasters, and recent press coverage.",
            height=110,
            key="bua_manual_prompt",
        )
        if st.button("Use this prompt", key="bua_set_manual"):
            st.session_state["browser_use_payload"] = {
                "lat": man_lat,
                "lon": man_lon,
                "summary": "(manual entry)",
                "label": "manual",
                "manual_prompt": man_prompt,
            }
            st.rerun()

    payload = st.session_state.get("browser_use_payload")
    if not payload:
        return

    # Show the seed payload
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_CYAN};'
        'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
        "━ Active Zone Payload ━</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="pal-frame">'
        f'<pre style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_TEXT};'
        'white-space:pre-wrap;margin:0;">'
        f'{_esc(payload.get("summary", str(payload)))[:2000]}'
        "</pre></div>",
        unsafe_allow_html=True,
    )

    # === Run controls ===
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_CYAN};'
        'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
        "━ Research Dispatch ━</div>",
        unsafe_allow_html=True,
    )

    default_prompt = payload.get("manual_prompt") or (
        "You are an OSINT analyst. Research the latest news, live data, and "
        f"any active events near coordinates ({payload.get('lat'):.4f}, "
        f"{payload.get('lon'):.4f}). Look for: current weather, active "
        "conflicts, recent natural disasters, breaking news, local government "
        "announcements, and any other intelligence relevant to this area. "
        "Use 5-10 web searches. Return a structured summary."
    )
    research_prompt = st.text_area(
        "Research prompt",
        default_prompt,
        height=140,
        key="bua_research_prompt",
    )

    c1, c2 = st.columns([1, 3])
    with c1:
        run_btn = st.button(
            "🤖 RUN AGENT", type="primary", width='stretch', key="bua_run"
        )
    with c2:
        mode = "browser-use" if (has_bu and provider) else "fallback OSINT"
        st.markdown(
            f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_TEXT_MID};'
            f'padding:8px 0;">Mode: <span style="color:{PAL_CYAN};">{mode}</span></div>',
            unsafe_allow_html=True,
        )

    # === Run the agent ===
    if run_btn:
        with st.spinner("Agent navigating the web…"):
            if has_bu and provider:
                result = _run_browser_use_sync(research_prompt, model, provider)
            else:
                result = _run_fallback_research(payload, research_prompt)
            st.session_state.setdefault("bua_history", []).append(
                {
                    "ts": datetime.now(timezone.utc).isoformat() + "Z",
                    "prompt": research_prompt,
                    "result": result,
                }
            )
            # Add as initial chat message
            st.session_state.setdefault("bua_chat", []).append(
                {
                    "role": "assistant",
                    "content": _format_result_for_chat(result),
                }
            )

    # === Render results history ===
    history = st.session_state.get("bua_history", [])
    if history:
        st.markdown(
            f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_CYAN};'
            'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
            "━ Research Findings ━</div>",
            unsafe_allow_html=True,
        )
        latest = history[-1]
        result = latest.get("result", {})

        if isinstance(result, dict) and result.get("error"):
            st.error(f"Agent error: {result['error']}")

        # Display structured findings
        if "wiki" in result and result["wiki"]:
            wiki = result["wiki"]
            st.markdown(
                f'<div class="pal-frame" style="border-left:2px solid {PAL_GOLD};">'
                f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_GOLD};'
                'text-transform:uppercase;letter-spacing:0.14em;">Wikipedia Context</div>'
                '<div style="font-family:Inter,sans-serif;font-size:0.85rem;'
                f'color:{PAL_TEXT};margin-top:6px;">{_esc(wiki.get("extract", ""))[:600]}</div>'
                "</div>",
                unsafe_allow_html=True,
            )

        if "news" in result and result["news"]:
            st.markdown(
                f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_GOLD};'
                'text-transform:uppercase;letter-spacing:0.14em;margin:8px 0 6px;">'
                f'NEWS / LIVE FEEDS ({len(result["news"])})</div>',
                unsafe_allow_html=True,
            )
            for item in result["news"][:8]:
                title = _esc(item.get("title", "—"))
                url = _esc(item.get("url", "#"))
                date = _esc(item.get("date", ""))
                domain = _esc(item.get("domain", ""))
                st.markdown(
                    f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
                    f"border-left:2px solid {PAL_CYAN};padding:8px 12px;"
                    'margin:4px 0;border-radius:3px;">'
                    f'<a href="{url}" target="_blank" style="color:{PAL_TEXT};'
                    "font-family:Inter;font-size:0.85rem;text-decoration:none;"
                    f'font-weight:500;">{title[:160]}</a>'
                    f'<div style="font-family:{PAL_MONO};font-size:0.62rem;'
                    f'color:{PAL_TEXT_DIM};margin-top:3px;">{domain} · {date}</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )

        if "landmarks" in result and result["landmarks"]:
            with st.expander(f"Nearby landmarks ({len(result['landmarks'])})"):
                for lm in result["landmarks"][:30]:
                    st.markdown(
                        f"- **{_esc(lm.get('name'))}** ({_esc(lm.get('kind'))}) — "
                        f"`{lm.get('lat'):.4f}, {lm.get('lon'):.4f}`"
                    )

        if "result" in result and isinstance(result["result"], str):
            # browser-use full text result
            st.markdown(
                f'<div class="pal-frame" style="border-left:2px solid {PAL_GREEN};">'
                f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_GREEN};'
                'text-transform:uppercase;letter-spacing:0.14em;">'
                "Agent Final Output</div>"
                f'<pre style="font-family:{PAL_MONO};font-size:0.78rem;color:{PAL_TEXT};'
                f'white-space:pre-wrap;margin-top:6px;">{_esc(result["result"])[:5000]}'
                "</pre></div>",
                unsafe_allow_html=True,
            )

    # === Chat interface ===
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_CYAN};'
        'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
        "━ Follow-Up Chat ━</div>",
        unsafe_allow_html=True,
    )

    chat = st.session_state.get("bua_chat", [])
    for msg in chat[-20:]:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        with st.chat_message(role):
            st.markdown(content)

    user_msg = st.chat_input("Ask the agent (Enter to send)…")
    if user_msg:
        st.session_state.setdefault("bua_chat", []).append(
            {
                "role": "user",
                "content": user_msg,
            }
        )
        # If browser-use available, dispatch a focused subtask; else local LLM Q&A
        with st.spinner("Agent thinking…"):
            if has_bu and provider:
                ctx = (payload.get("summary", "") or "")[:1500]
                followup = (
                    f"Context (from previous zone dossier):\n{ctx}\n\n"
                    f"User question: {user_msg}\n"
                    "Use 3-5 web searches to find a precise, up-to-date answer."
                )
                resp = _run_browser_use_sync(followup, model, provider)
                content = (
                    (resp.get("result") if isinstance(resp, dict) else None)
                    or (resp.get("error") if isinstance(resp, dict) else None)
                    or "(no answer)"
                )
            else:
                # Fallback: GDELT search around the user query + the zone
                fb = _run_fallback_research(payload, user_msg)
                content = _format_result_for_chat(fb)
        st.session_state["bua_chat"].append(
            {
                "role": "assistant",
                "content": content,
            }
        )
        st.rerun()


def _format_result_for_chat(result: Dict[str, Any]) -> str:
    """Render the result dict as a Markdown chat message."""
    if not isinstance(result, dict):
        return str(result)
    if result.get("error"):
        return f"**⚠ Agent error**: `{result['error']}`"

    parts = []
    if result.get("agent"):
        parts.append(f"_Agent: `{result['agent']}`_")

    if result.get("wiki"):
        wiki = result["wiki"]
        title = wiki.get("title", "")
        ext = wiki.get("extract", "")
        if title or ext:
            parts.append(f"### 🔵 {title}\n{ext[:500]}")

    news = result.get("news") or []
    if news:
        parts.append(f"### 📰 News ({len(news)})")
        for n in news[:6]:
            t = n.get("title", "—")
            u = n.get("url", "#")
            d = n.get("date", "")
            parts.append(f"- [{t}]({u}) — _{d}_")

    landmarks = result.get("landmarks") or []
    if landmarks:
        parts.append(f"### 🗺️ Landmarks ({len(landmarks)})")
        for lm in landmarks[:6]:
            parts.append(f"- {lm.get('name')} ({lm.get('kind')})")

    if result.get("result"):
        parts.append("### 🤖 Agent output\n" + str(result["result"])[:2000])

    return "\n\n".join(parts) if parts else "_(no findings)_"
