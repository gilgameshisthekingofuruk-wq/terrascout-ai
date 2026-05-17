"""
Telegram Bot Bridge — exposes the Foundry stack via a Telegram chat.

Run as a standalone process (NOT inside Streamlit) — the bot uses long
polling and dispatches commands to the underlying Foundry modules,
isolating each Telegram user inside a private session sandbox via
src.user_isolation.

Setup:
    1. Create a bot via @BotFather → get the token.
    2. Set env: TELEGRAM_BOT_TOKEN=<token>
    3. Optional: TELEGRAM_ALLOWED_USERS=<id1,id2>  to restrict access.
    4. pip install python-telegram-bot>=21.0
    5. python -m src.telegram_bot

Commands:
    /start              register and show help
    /help               full command list
    /set <lat> <lon>    lock target zone
    /dossier            generate Zone Dossier (compact text + HTML attachment)
    /auto               run Auto Analyzer (10 tasks parallel)
    /pipeline           run full Foundry Pipeline + send HTML report
    /osint <prompt>     dispatch Browser-Use Agent
    /chat <question>    Realtime Intel Chat one-shot Q&A
    /history            recent events for the user
    /whoami             session info
"""

import asyncio
import io
import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, Optional

logger = logging.getLogger("telegram_bot")
logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Imports of optional Telegram dependency
# ---------------------------------------------------------------------------
def _import_telegram():
    try:
        from telegram import Update, InputFile
        from telegram.constants import ParseMode, ChatAction
        from telegram.ext import (
            Application, CommandHandler, MessageHandler, ContextTypes, filters,
        )
        return {
            "Update": Update,
            "InputFile": InputFile,
            "ParseMode": ParseMode,
            "ChatAction": ChatAction,
            "Application": Application,
            "CommandHandler": CommandHandler,
            "MessageHandler": MessageHandler,
            "ContextTypes": ContextTypes,
            "filters": filters,
        }
    except ImportError as e:
        logger.error("python-telegram-bot is required: pip install python-telegram-bot>=21.0")
        logger.error("import error: %s", e)
        return None


# ---------------------------------------------------------------------------
# Allowed users
# ---------------------------------------------------------------------------
def _allowed_user(user_id: int) -> bool:
    raw = os.environ.get("TELEGRAM_ALLOWED_USERS", "").strip()
    if not raw:
        return True
    allowed = {int(x.strip()) for x in raw.split(",") if x.strip().isdigit()}
    return user_id in allowed


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------
def _bot_session(tg_user_id: int):
    """Get isolated session for the Telegram user."""
    from src.user_isolation import get_or_create_session_by_id
    return get_or_create_session_by_id(f"tg_{tg_user_id}", label="telegram")


def _get_target(tg_user_id: int) -> Optional[Dict[str, float]]:
    sess = _bot_session(tg_user_id)
    target_path = sess.user_dir / "_target.json"
    if target_path.exists():
        try:
            return json.loads(target_path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _set_target(tg_user_id: int, lat: float, lon: float):
    sess = _bot_session(tg_user_id)
    target_path = sess.user_dir / "_target.json"
    target_path.write_text(
        json.dumps({"lat": float(lat), "lon": float(lon),
                    "set_at": datetime.now(timezone.utc).isoformat() + "Z"}),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------
HELP_TEXT = (
    "*TerraScout Foundry — Telegram Bridge*\n\n"
    "*Setup*\n"
    "`/set <lat> <lon>` — lock a target zone\n"
    "`/whoami` — show session info\n\n"
    "*Intelligence*\n"
    "`/dossier` — Zone Dossier for current target\n"
    "`/auto` — Auto Analyzer (10 parallel tasks)\n"
    "`/pipeline` — full Foundry Pipeline + HTML report\n\n"
    "*OSINT & chat*\n"
    "`/osint <prompt>` — Browser-Use research (≤5 searches)\n"
    "`/chat <question>` — Realtime Intel Chat one-shot\n\n"
    "*History*\n"
    "`/history` — last events for your session\n"
)


async def cmd_start(update, context):
    user = update.effective_user
    if not _allowed_user(user.id):
        await update.message.reply_text("⛔ Not authorised.")
        return
    sess = _bot_session(user.id)
    msg = (
        f"👋 *Welcome*, {user.first_name or 'analyst'}.\n\n"
        f"Session: `{sess.short_sid}…`\n"
        f"Sandbox: `{sess.user_dir}`\n\n"
        + HELP_TEXT
    )
    await update.message.reply_text(msg, parse_mode="Markdown")


async def cmd_help(update, context):
    if not _allowed_user(update.effective_user.id):
        return
    await update.message.reply_text(HELP_TEXT, parse_mode="Markdown")


async def cmd_whoami(update, context):
    user = update.effective_user
    if not _allowed_user(user.id):
        return
    sess = _bot_session(user.id)
    target = _get_target(user.id)
    msg = (
        f"*Session*\n"
        f"`{sess.sid}`\n\n"
        f"*Target*\n"
        f"`{target['lat']}, {target['lon']}`" if target else "*Target*\n_no target locked_"
    )
    await update.message.reply_text(msg, parse_mode="Markdown")


async def cmd_set(update, context):
    user = update.effective_user
    if not _allowed_user(user.id):
        return
    args = context.args
    if len(args) < 2:
        await update.message.reply_text("Usage: `/set <lat> <lon>`",
                                         parse_mode="Markdown")
        return
    try:
        lat = float(args[0])
        lon = float(args[1])
    except ValueError:
        await update.message.reply_text("Invalid coordinates.")
        return
    _set_target(user.id, lat, lon)
    await update.message.reply_text(
        f"🎯 Target locked at `{lat:.5f}, {lon:.5f}`",
        parse_mode="Markdown",
    )
    from src.user_isolation import log_event, get_or_create_session_by_id
    log_event("target_set", {"lat": lat, "lon": lon},
              sess=get_or_create_session_by_id(f"tg_{user.id}", label="telegram"))


async def _ensure_target(update, user_id: int):
    target = _get_target(user_id)
    if not target:
        await update.message.reply_text(
            "⚠ No target. Use `/set <lat> <lon>` first.",
            parse_mode="Markdown",
        )
        return None
    return target


async def cmd_dossier(update, context):
    user = update.effective_user
    if not _allowed_user(user.id):
        return
    target = await _ensure_target(update, user.id)
    if not target:
        return
    await update.message.chat.send_action("typing")
    await update.message.reply_text("🛰 Aggregating Zone Dossier…")
    try:
        # Use a thread to avoid blocking the asyncio loop on heavy IO
        from src.data_hub import get_hub_data
        hub = await asyncio.to_thread(get_hub_data, target["lat"], target["lon"])

        scores = hub.get("scores", {}) or {}
        score = hub.get("overall_score", 0)
        label = hub.get("overall_label", "—")

        top_scores = sorted(
            ((k, float(v)) for k, v in scores.items()
             if isinstance(v, (int, float))),
            key=lambda kv: kv[1], reverse=True,
        )[:5]

        msg = (
            f"📍 *{target['lat']:.4f}, {target['lon']:.4f}*\n"
            f"Overall: *{score:.1f}/100* — {label}\n\n"
            f"*Top domains*\n"
            + "\n".join(f"• {k}: {v:.0f}" for k, v in top_scores)
        )
        await update.message.reply_text(msg, parse_mode="Markdown")

        # Save and attach JSON
        from src.user_isolation import save_analysis, get_or_create_session_by_id
        sess = get_or_create_session_by_id(f"tg_{user.id}", label="telegram")
        path = save_analysis(
            f"dossier_{target['lat']:.3f}_{target['lon']:.3f}",
            {"target": target, "hub_summary": {
                "overall_score": score, "label": label, "scores": scores}},
            sess=sess,
        )
        with open(path, "rb") as fh:
            await update.message.reply_document(
                document=fh, filename=path.name,
                caption="📦 dossier JSON",
            )
    except Exception as e:
        logger.exception("dossier failed")
        await update.message.reply_text(f"❌ Error: `{e}`",
                                         parse_mode="Markdown")


async def cmd_auto(update, context):
    user = update.effective_user
    if not _allowed_user(user.id):
        return
    target = await _ensure_target(update, user.id)
    if not target:
        return
    await update.message.reply_text(
        "⚙ Dispatching Auto Analyzer (10 tasks)…",
    )
    try:
        from src.auto_analyzer import (
            run_auto_analysis, TASK_REGISTRY, _synthesise,
        )
        tasks = list(TASK_REGISTRY.keys())
        res = await asyncio.to_thread(
            run_auto_analysis, target["lat"], target["lon"],
            tasks, 4, 120,
        )
        synth = _synthesise(res.get("tasks", []))
        n_ok = sum(1 for r in res.get("tasks", []) if r.get("status") == "ok")
        n_total = len(res.get("tasks", []))
        msg = (
            f"⚙ *Auto Analyzer complete*\n"
            f"{n_ok}/{n_total} tasks ok · {res.get('total_elapsed_s')}s\n\n"
            f"*Synthesis*\n"
            + "\n".join(f"• {s}" for s in synth[:8])
        )
        await update.message.reply_text(msg, parse_mode="Markdown")

        from src.user_isolation import save_analysis, get_or_create_session_by_id
        sess = get_or_create_session_by_id(f"tg_{user.id}", label="telegram")
        path = save_analysis(
            f"auto_{target['lat']:.3f}_{target['lon']:.3f}",
            res, sess=sess,
        )
        with open(path, "rb") as fh:
            await update.message.reply_document(
                document=fh, filename=path.name, caption="📦 auto-analysis JSON",
            )
    except Exception as e:
        logger.exception("auto failed")
        await update.message.reply_text(f"❌ Error: `{e}`",
                                         parse_mode="Markdown")


async def cmd_pipeline(update, context):
    user = update.effective_user
    if not _allowed_user(user.id):
        return
    target = await _ensure_target(update, user.id)
    if not target:
        return
    await update.message.reply_text(
        "⚛ Foundry Pipeline running (Dossier → Auto → OSINT)…",
    )
    try:
        from src.foundry_pipeline import (
            _stage_dossier, _stage_auto_analyzer, _stage_browser_use,
            _build_html_report,
        )
        payload: Dict[str, Any] = {
            "lat": target["lat"], "lon": target["lon"],
            "started": datetime.now(timezone.utc).isoformat() + "Z",
            "errors": {},
        }
        try:
            payload["dossier"] = await asyncio.to_thread(
                _stage_dossier, target["lat"], target["lon"],
            )
        except Exception as e:
            payload["errors"]["dossier"] = str(e)
            payload["dossier"] = {"error": str(e)}
        try:
            payload["auto_analysis"] = await asyncio.to_thread(
                _stage_auto_analyzer, target["lat"], target["lon"], 4, 120,
            )
        except Exception as e:
            payload["errors"]["auto"] = str(e)
            payload["auto_analysis"] = {"error": str(e)}
        seed = json.dumps(payload.get("dossier", {}), default=str)[:1000]
        try:
            payload["osint"] = await asyncio.to_thread(
                _stage_browser_use, target["lat"], target["lon"], seed, None,
            )
        except Exception as e:
            payload["errors"]["osint"] = str(e)
            payload["osint"] = {"error": str(e)}

        html = _build_html_report(payload)
        await update.message.reply_text(
            "✅ Pipeline complete — sending HTML + JSON…"
        )
        # Send HTML
        html_bytes = io.BytesIO(html.encode("utf-8"))
        html_bytes.name = f"pipeline_{target['lat']:.3f}_{target['lon']:.3f}.html"
        await update.message.reply_document(
            document=html_bytes, filename=html_bytes.name,
            caption="📄 HTML pipeline report",
        )
        # Send JSON (saved to sandbox)
        from src.user_isolation import save_analysis, get_or_create_session_by_id
        sess = get_or_create_session_by_id(f"tg_{user.id}", label="telegram")
        path = save_analysis(
            f"pipeline_{target['lat']:.3f}_{target['lon']:.3f}",
            payload, sess=sess,
        )
        with open(path, "rb") as fh:
            await update.message.reply_document(
                document=fh, filename=path.name, caption="📦 pipeline JSON",
            )
    except Exception as e:
        logger.exception("pipeline failed")
        await update.message.reply_text(f"❌ Error: `{e}`",
                                         parse_mode="Markdown")


async def cmd_osint(update, context):
    user = update.effective_user
    if not _allowed_user(user.id):
        return
    target = await _ensure_target(update, user.id)
    if not target:
        return
    prompt = " ".join(context.args).strip() or None
    await update.message.reply_text("🤖 Browser-Use dispatching…")
    try:
        from src.foundry_pipeline import _stage_browser_use
        seed = json.dumps(target)
        res = await asyncio.to_thread(
            _stage_browser_use, target["lat"], target["lon"], seed, prompt,
        )
        if res.get("error"):
            await update.message.reply_text(f"❌ {res['error']}")
            return
        if res.get("result"):
            text = str(res["result"])[:3500]
            await update.message.reply_text(f"```\n{text}\n```",
                                             parse_mode="Markdown")
            return
        # Fallback OSINT
        parts = []
        wiki = res.get("wiki") or {}
        if wiki.get("extract"):
            parts.append(f"*{wiki.get('title','')}*\n{wiki['extract'][:600]}")
        news = res.get("news") or []
        if news:
            parts.append("*Top news*")
            for n in news[:5]:
                parts.append(f"• [{n.get('title','')[:120]}]({n.get('url','#')})")
        await update.message.reply_text(
            "\n\n".join(parts) or "_(no findings)_",
            parse_mode="Markdown", disable_web_page_preview=True,
        )
    except Exception as e:
        logger.exception("osint failed")
        await update.message.reply_text(f"❌ Error: `{e}`",
                                         parse_mode="Markdown")


async def cmd_chat(update, context):
    user = update.effective_user
    if not _allowed_user(user.id):
        return
    question = " ".join(context.args).strip()
    if not question:
        await update.message.reply_text("Usage: `/chat <question>`",
                                         parse_mode="Markdown")
        return
    await update.message.reply_text("💬 Querying global feeds…")
    try:
        from src.global_intel_chat import (
            collect_global_intel, _build_system_prompt, _ask_llm,
        )
        intel = await asyncio.to_thread(collect_global_intel)
        system = _build_system_prompt(intel)
        answer = await asyncio.to_thread(_ask_llm, system, question, intel)
        # Telegram has 4096 char limit
        for chunk in [answer[i:i+3500] for i in range(0, len(answer), 3500)]:
            await update.message.reply_text(chunk, parse_mode="Markdown")
    except Exception as e:
        logger.exception("chat failed")
        await update.message.reply_text(f"❌ Error: `{e}`",
                                         parse_mode="Markdown")


async def cmd_history(update, context):
    user = update.effective_user
    if not _allowed_user(user.id):
        return
    from src.user_isolation import read_history, get_or_create_session_by_id
    sess = get_or_create_session_by_id(f"tg_{user.id}", label="telegram")
    events = read_history(sess, limit=20)
    if not events:
        await update.message.reply_text("_(no history)_", parse_mode="Markdown")
        return
    lines = []
    for ev in events[-15:]:
        lines.append(
            f"`{ev.get('ts','')[:19]}`  *{ev.get('event','?')}*"
        )
    await update.message.reply_text("\n".join(lines), parse_mode="Markdown")


async def on_text(update, context):
    """Default handler — treat free text as /chat shorthand."""
    user = update.effective_user
    if not _allowed_user(user.id):
        return
    text = update.message.text.strip()
    if text.startswith("/"):
        return
    # Route to /chat if no command
    context.args = text.split()
    await cmd_chat(update, context)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    logging.basicConfig(level=logging.INFO,
                         format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        print("ERROR: set TELEGRAM_BOT_TOKEN env variable.", file=sys.stderr)
        sys.exit(1)

    tg = _import_telegram()
    if not tg:
        sys.exit(1)

    app = tg["Application"].builder().token(token).build()

    app.add_handler(tg["CommandHandler"]("start", cmd_start))
    app.add_handler(tg["CommandHandler"]("help", cmd_help))
    app.add_handler(tg["CommandHandler"]("whoami", cmd_whoami))
    app.add_handler(tg["CommandHandler"]("set", cmd_set))
    app.add_handler(tg["CommandHandler"]("dossier", cmd_dossier))
    app.add_handler(tg["CommandHandler"]("auto", cmd_auto))
    app.add_handler(tg["CommandHandler"]("pipeline", cmd_pipeline))
    app.add_handler(tg["CommandHandler"]("osint", cmd_osint))
    app.add_handler(tg["CommandHandler"]("chat", cmd_chat))
    app.add_handler(tg["CommandHandler"]("history", cmd_history))
    app.add_handler(tg["MessageHandler"](
        tg["filters"].TEXT & ~tg["filters"].COMMAND, on_text,
    ))

    logger.info("TerraScout Foundry Telegram bot online.")
    app.run_polling(allowed_updates=tg["Update"].ALL_TYPES)


if __name__ == "__main__":
    main()
