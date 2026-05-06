# import os
# import re
# import uuid
# import math
# import requests
# from datetime import datetime, timedelta
# from flask import Flask, render_template, request, jsonify, session
# from dotenv import load_dotenv
# from layer_registry import LAYERS, find_layers, fuzzy_score
# from ollama_client import parse_intent, geocode_place, _parse_latlon


# load_dotenv()

# app = Flask(__name__)
# app.secret_key = os.getenv("FLASK_SECRET", "geochat-wms-secret-2026")

# active_layers_store = {}
# pending_store = {}

import os
import re
import uuid
import math
import threading
import requests
import json
from datetime import datetime, timedelta
from flask import Flask, render_template, request, jsonify, session
from dotenv import load_dotenv
from layer_registry import LAYERS, find_layers, fuzzy_score, rebuild_layer_index
from ollama_client import parse_intent, geocode_place, _parse_latlon
import hashlib
from functools import lru_cache
from collections import OrderedDict

# ── NEW: vector store setup ──
from vector_store import setup_tables

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET", "geochat-wms-secret-2026")

active_layers_store = {}
pending_store = {}

# ── Initialise pgvector tables (safe, idempotent) ──
setup_tables()


# ── Rebuild layer vector index in background ──
# threading.Thread(target=rebuild_layer_index, daemon=True).start()
def _startup_vector():
    """
    Phase 1: warm the embedding model (loads weights into RAM).
    Phase 2: rebuild layer index.
    Both run in background — Flask serves requests immediately.
    """
    from vector_store import warm_model

    warm_model()  # blocks only this thread
    rebuild_layer_index()  # runs after model is warm


threading.Thread(target=_startup_vector, daemon=True).start()

# DATASET_IDS = {
#     "awifs_rgb": "T0S1P1",
#     "sentinel2_ndvi": "T3S1P1",
#     "modis_ndwi": "T3S1P7",
#     "modis_ndvi": "T3S1P2",
# }


# ─────────────────────────────────────────────
# DATE HELPERS
# ─────────────────────────────────────────────


def parse_vedas_date(raw: str) -> str:
    """Extract YYYYMMDD from '20211025 00:00:00+0530'"""
    return raw.strip()[:8]


_date_cache: dict = {}


def get_available_dates(layer_id: str) -> list:
    if (
        layer_id in _date_cache and _date_cache[layer_id]
    ):  # ← only return non-empty cache
        return _date_cache[layer_id]

    ldef = LAYERS.get(layer_id)
    if not ldef:
        return []
    dataset_id = ldef.get("dataset_id")
    date_url = ldef.get(
        "date_url", "https://vedas.sac.gov.in/ridam/meta/dataset_timestamp"
    )
    if not dataset_id:
        return []
    try:
        r = requests.get(date_url, params={"prefix": dataset_id}, timeout=20)
        r.raise_for_status()
        data = r.json()
        raw_dates = data.get("result", {}).get(dataset_id, [])
        sorted_dates = sorted(set(parse_vedas_date(d) for d in raw_dates))
        if sorted_dates:  # ← only cache if non-empty
            _date_cache[layer_id] = sorted_dates
        return sorted_dates
    except Exception as e:
        print(f"[DateAPI] {layer_id}: {e}", flush=True)
        return []


def get_latest_date(layer_id: str) -> dict | None:
    dates = get_available_dates(layer_id)
    if not dates:
        return None
    latest = dates[-1]
    return {"from": latest, "to": latest}


def extract_dates(text: str) -> dict | None:
    text = text.strip()
    today = datetime.utcnow()

    # ── Explicit range: "20260201 to 20260210" ──
    range_match = re.search(r"\b(20\d{6})\s+to\s+(20\d{6})\b", text, re.I)
    if range_match:
        return {"from": range_match.group(1), "to": range_match.group(2)}

    # ── Single date: "20260201" ──
    single_match = re.search(r"\b(20\d{6})\b", text)
    if single_match:
        d = single_match.group(1)
        return {"from": d, "to": d}

    # ── "last N days" / "past N days" ──
    last_n = re.search(r"\blast\s+(\d+)\s+days?\b|\bpast\s+(\d+)\s+days?\b", text, re.I)
    if last_n:
        n = int(last_n.group(1) or last_n.group(2))
        return {
            "from": (today - timedelta(days=n)).strftime("%Y%m%d"),
            "to": today.strftime("%Y%m%d"),
        }

    if re.search(r"\blast\s+week\b", text, re.I):
        return {
            "from": (today - timedelta(days=7)).strftime("%Y%m%d"),
            "to": today.strftime("%Y%m%d"),
        }

    if re.search(r"\blast\s+month\b", text, re.I):
        return {
            "from": (today - timedelta(days=30)).strftime("%Y%m%d"),
            "to": today.strftime("%Y%m%d"),
        }

    # ── REMOVED: composite/shorthand blocks ("5d composite", "10 days composite", "30d")
    #    These are now handled by resolve_composite_dates() which anchors to VEDAS latest ──

    return None


# ─────────────────────────────────────────────
# SESSION HELPERS
# ─────────────────────────────────────────────


def get_sid():
    if "sid" not in session:
        session["sid"] = str(uuid.uuid4())
    return session["sid"]


def get_active(sid: str) -> dict:
    return active_layers_store.setdefault(sid, {})


# ─────────────────────────────────────────────
# EXECUTE ACTION
# ─────────────────────────────────────────────


def execute_action(sid, active, action, lid, ldef, dates):
    pending_store.pop(sid, None)

    if action == "remove":
        if lid in active:
            del active[lid]
            active_layers_store[sid] = active
            return jsonify(
                {  # ✅ each dict must close with })
                    "reply": f"🗑️ Removed {ldef['name']}",
                    "type": "success",
                    "layers": active,
                }
            )
        return jsonify(
            {
                "reply": f"⚠️ {ldef['name']} is not currently active.",
                "type": "warn",
                "layers": active,
            }
        )

    if not dates or dates.get("from") is None:
        return jsonify(
            {
                "reply": (
                    f"📅 What date range for {ldef['name']}? "
                    f"e.g. latest or 20260201 to 20260210"
                ),
                "type": "warn",
                "layers": active,
            }
        )

    active[lid] = {"name": ldef["name"], "from": dates["from"], "to": dates["to"]}
    active_layers_store[sid] = active
    return jsonify(
        {
            "reply": f"✅ Added {ldef['name']} 📅 {dates['from']} → {dates['to']}",
            "type": "success",
            "layers": active,
            "new_layer": lid,
        }
    )


# ─────────────────────────────────────────────
# KNOWN COMMANDS — used to escape pending states
# ─────────────────────────────────────────────

_KNOWN_CMDS = [
    "help",
    "info",
    "commands",
    "clear all",
    "remove all",
    "clear everything",
    "active layers",
    "current layers",
    "what is on",
    "what's on",
    "whats on",
    "show active",
    "latest date",
    "last available",
    "newest date",
    "latest data",
    "how to zoom",
    "how to pan",
    "map controls",
    "instructions",
    "how to use",
    "reset zoom",
    "zoom reset",
    "full india",
    "show india",
    "zoom to india",
    "go home",
    "back to india",
    "reset view",
    "reset map view",
    "show full map",
    "zoom",
    "go to",
    "navigate to",
    "focus on",
    "show me",
    "add ",
    "remove ",
    "show ",
    "delete ",
    "hide ",
]


def _is_known_cmd(text_lower: str) -> bool:
    return any(text_lower == k or text_lower.startswith(k) for k in _KNOWN_CMDS)


def _build_welcome() -> str:
    """Build a stylish welcome hint with forced HTML line breaks."""
    examples = list(LAYERS.values())[:3]

    # Use <br> for new lines and non-breaking spaces for indentation
    ex_lines = "".join(
        f"&nbsp;&nbsp;• <code>add {ldef['name'].lower()} latest</code><br>"
        for ldef in examples
    )

    first_name = list(LAYERS.values())[0]["name"].lower() if LAYERS else "modis ndvi"

    return (
        f"✨ <b>Welcome!</b> Try typing these commands:<br><br>"
        f"{ex_lines}"
        f"&nbsp;&nbsp;• <code>zoom to Gujarat</code><br>"
        f"&nbsp;&nbsp;• <code>remove {first_name}</code><br><br>"
        f"💡 Type <b>help</b> for the full command list."
    )


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────


# @app.route("/")
# def index():
#     sid = get_sid()
#     return render_template("index.html", active_layers=get_active(sid))


# @app.route("/")
# def index():
#     sid = get_sid()
#     return render_template(
#         "index.html",
#         active_layers=get_active(sid),
#         welcome_msg=_build_welcome(),  # ← pass to template
#     )


@app.route("/")
def index():
    sid = get_sid()
    return render_template(
        "index.html",
        active_layers=get_active(sid),
        welcome_msg=_build_welcome(),
        layer_configs=json.dumps(_get_layer_wms_configs()),
    )


@app.route("/layer_configs")
def layer_configs_api():
    return jsonify(_get_layer_wms_configs())


@app.route("/chat", methods=["POST"])
def chat():
    sid = get_sid()
    active = get_active(sid)
    text = request.json.get("message", "").strip()
    if not text:
        return jsonify(
            {"reply": "Please type something.", "type": "warn", "layers": active}
        )

    pending = pending_store.get(sid)
    text_lower = text.lower()

    # ── Greeting handler ──
    if re.match(
        r"^\s*(hi+|hello+|hey+|hii+|helo|howdy|sup|yo|namaste|namaskar)\s*[!.?]*\s*$",
        text,
        re.I,
    ):
        return jsonify(
            {
                "reply": (
                    "👋 Hello! I'm your GeoChat assistant.<br>"
                    "Type <b>help</b> to see all available layers and commands."
                ),
                "type": "bot",
                "layers": active,
            }
        )

    # ─────────────────────────────────────────────
    # PRIORITY: pending states FIRST
    # ─────────────────────────────────────────────

    # ── 1. Pending: yes/no typo confirmation ──
    if pending and pending["type"] == "confirm_typo":
        if _is_known_cmd(text_lower):
            pending_store.pop(sid)
            # fall through
        elif re.search(r"\byes\b|\byep\b|\bya\b|\bsure\b|\bok\b", text, re.I):
            pending_store.pop(sid)
            lid, ldef = pending["layer"]
            dates = pending["dates"]
            if not dates and pending["action"] == "add":
                auto = get_latest_date(lid)
                if auto:
                    return execute_action(
                        sid, active, pending["action"], lid, ldef, auto
                    )
                pending_store[sid] = {"type": "need_date", "layer": (lid, ldef)}
                return jsonify(
                    {
                        "reply": (
                            f"📅 What date range for <b>{ldef['name']}</b>?<br>"
                            f"e.g. <i>20260201 to 20260210</i> or <i>latest</i>"
                        ),
                        "type": "warn",
                        "layers": active,
                    }
                )
            return execute_action(sid, active, pending["action"], lid, ldef, dates)
        else:
            pending_store.pop(sid)
            return jsonify(
                {"reply": "❌ Cancelled.", "type": "error", "layers": active}
            )

    # ── 2. Pending: disambiguation ──
    if pending and pending["type"] == "disambiguate":
        candidates = pending["candidates"]
        if _is_known_cmd(text_lower):
            pending_store.pop(sid)
            # fall through

        # Multi-select: "1,2" / "1 2" / "1-2" / single digit
        elif re.match(r"^[\d\s,\-]+$", text.strip()):
            indices = [int(n) - 1 for n in re.findall(r"\d+", text)]
            valid = [i for i in indices if 0 <= i < len(candidates)]
            if not valid:
                return jsonify(
                    {
                        "reply": f"Please type a number 1–{len(candidates)}.",
                        "type": "warn",
                        "layers": active,
                    }
                )
            pending_action = pending["action"]
            pending_dates = pending["dates"]
            pending_store.pop(sid)
            multi_replies = []
            for idx in valid:
                lid, ldef, _ = candidates[idx]
                d = pending_dates
                if not d and pending_action == "add":
                    auto = get_latest_date(lid)
                    d = auto
                if d:
                    active[lid] = {
                        "name": ldef["name"],
                        "from": d["from"],
                        "to": d["to"],
                    }
                    multi_replies.append(
                        f"✅ Added <b>{ldef['name']}</b> · {d['from']} → {d['to']}"
                    )
                else:
                    multi_replies.append(
                        f"⚠️ No date available for <b>{ldef['name']}</b>"
                    )
            active_layers_store[sid] = active
            return jsonify(
                {
                    "reply": (
                        "<br>".join(multi_replies) if multi_replies else "✅ Done."
                    ),
                    "type": "success",
                    "layers": active,
                }
            )
        else:
            for lid, ldef, _ in candidates:
                if fuzzy_score(text, ldef["name"]) > 0.6:
                    dates = pending["dates"]
                    if not dates and pending["action"] == "add":
                        auto = get_latest_date(lid)
                        if auto:
                            pending_store.pop(sid)
                            return execute_action(
                                sid, active, pending["action"], lid, ldef, auto
                            )
                        pending_store[sid] = {"type": "need_date", "layer": (lid, ldef)}
                        return jsonify(
                            {
                                "reply": f"📅 What date range for <b>{ldef['name']}</b>?",
                                "type": "warn",
                                "layers": active,
                            }
                        )
                    pending_store.pop(sid)
                    return execute_action(
                        sid, active, pending["action"], lid, ldef, dates
                    )
            return jsonify(
                {
                    "reply": f"Please type a number 1–{len(candidates)}.",
                    "type": "warn",
                    "layers": active,
                }
            )

    # ── 3. Pending: need date ──
    if pending and pending["type"] == "need_date":
        lid, ldef = pending["layer"]
        if _is_known_cmd(text_lower):
            pending_store.pop(sid)
            # fall through
        elif re.search(r"\blatest\b|\brecent\b|\bnow\b", text, re.I):
            auto = resolve_composite_dates(text, lid) or get_latest_date(lid)
            if auto:
                pending_store.pop(sid)
                return execute_action(sid, active, "add", lid, ldef, auto)
            return jsonify(
                {
                    "reply": "⚠️ Could not fetch latest date. Provide manually: <i>YYYYMMDD</i>",
                    "type": "warn",
                    "layers": active,
                }
            )
        else:
            dates = resolve_composite_dates(text, best_lid) or extract_dates(text)
            if dates:
                pending_store.pop(sid)
                return execute_action(sid, active, "add", lid, ldef, dates)
            return jsonify(
                {
                    "reply": (
                        "⚠️ Couldn't parse date. Try:<br>"
                        "<i>20260201 to 20260210</i>, <i>last 7 days</i>, or <i>latest</i>"
                    ),
                    "type": "warn",
                    "layers": active,
                }
            )

    # ─────────────────────────────────────────────
    # KEYWORD INTENTS
    # ─────────────────────────────────────────────

    if any(
        k in text_lower
        for k in [
            "which layers",
            "what layers",
            "available layers",
            "list layers",
            "show layers",
            "what can",
            "help",
            "commands",
            "what do you",
            "what layer",
            "info",
            "what is available",
            "what is supported",
        ]
    ):
        layer_list = "".join(
            f"<b>• {ldef['name']}</b> "
            f"<small style='color:#8b949e'>({lid})</small><br>"
            for lid, ldef in LAYERS.items()
        )
        return jsonify(
            {
                "reply": (
                    f"🗺️ <b>Available layers:</b><br>{layer_list}<br>"
                    f"<b>Commands:</b><br>"
                    f"• <b>add &lt;layer&gt;</b> — latest date auto<br>"
                    f"• <b>add &lt;layer&gt; and &lt;layer&gt;</b> — multiple at once<br>"
                    f"• <b>add &lt;layer&gt; last 7 days</b><br>"
                    f"• <b>add &lt;layer&gt; 20260201 to 20260210</b><br>"
                    f"• <b>zoom to &lt;place&gt;</b> — any state/district/village<br>"
                    f"• <b>remove &lt;layer&gt;</b> / <b>clear all</b>"
                ),
                "type": "bot",
            }
        )

    if any(
        k in text_lower
        for k in [
            "active layers",
            "current layers",
            "what is on",
            "what's on",
            "whats on",
            "show active",
            "what have",
            "what is active",
            "what are active",
        ]
    ):
        if not active:
            return jsonify(
                {
                    "reply": "🗺️ No layers active.<br>Try: <b>add modis ndvi</b>",
                    "type": "warn",
                }
            )
        items = "".join(
            f"<b>• {info['name']}</b> — {info['from']} → {info['to']}<br>"
            for info in active.values()
        )
        return jsonify(
            {"reply": f"🗺️ <b>Active layers:</b><br>{items}", "type": "success"}
        )

    if any(
        k in text_lower
        for k in [
            "clear all",
            "remove all",
            "clear everything",
            "reset map",
            "clear map",
            "remove everything",
        ]
    ):
        active.clear()
        active_layers_store[sid] = active
        pending_store.pop(sid, None)
        return jsonify(
            {"reply": "🧹 All layers cleared.", "type": "success", "layers": active}
        )

    if any(
        k in text_lower
        for k in [
            "latest date",
            "last available",
            "newest date",
            "latest data",
            "when was",
            "latest available",
        ]
    ):
        results = ""
        for lid, ldef in LAYERS.items():
            latest = get_latest_date(lid)
            date = latest["to"] if latest else "N/A"
            results += f"<b>• {ldef['name']}</b>: {date}<br>"
        return jsonify(
            {
                "reply": f"📅 <b>Latest available dates:</b><br>{results}",
                "type": "success",
            }
        )

    if any(
        k in text_lower
        for k in [
            "how to zoom",
            "how to pan",
            "how do i zoom",
            "how do i pan",
            "how to navigate",
            "navigation help",
            "map controls",
            "instructions",
            "how to use",
        ]
    ):
        return jsonify(
            {
                "reply": (
                    "🗺️ <b>Map controls:</b><br>"
                    "• <b>Scroll wheel</b> — zoom in/out<br>"
                    "• <b>Drag</b> — pan the map<br>"
                    "• <b>+/−</b> buttons — zoom<br>"
                    "• <b>Click layer badge</b> — see available dates<br>"
                    "• <b>Click a date</b> — switch layer to that date<br>"
                    "• <b>✕ on badge</b> — remove that layer"
                ),
                "type": "bot",
            }
        )

    if any(
        k in text_lower
        for k in [
            "reset zoom",
            "zoom reset",
            "zoom out",
            "full india",
            "home",
            "reset view",
            "initial view",
            "show india",
            "go home",
            "back to india",
            "reset map view",
            "zoom to india",
            "show full map",
        ]
    ):
        return jsonify(
            {
                "reply": "🗺️ Reset to full India view.",
                "type": "success",
                "layers": active,
                "zoom_to": {"lat": 22.0, "lon": 80.0, "zoom": 5},
            }
        )

    # ─────────────────────────────────────────────
    # NORMAL FLOW — pre-checks before Ollama
    # ─────────────────────────────────────────────

    # ── Pre-check: "show/list dates for <layer>" ──
    dates_for_match = re.match(
        r"^\s*(?:show|list|get|what(?:'s| are| is)?)\s+"
        r"(?:a\s+)?dates?\s+(?:for|of|available\s+for)\s+(.+)",
        text,
        re.I,
    )
    if dates_for_match:
        layer_hint = dates_for_match.group(1).strip()
        matches = find_layers(layer_hint)
        if matches and matches[0][2] >= 0.50:
            best_lid, best_ldef, _ = matches[0]
            avail = get_available_dates(best_lid)
            if avail:
                recent = avail[-5:]
                total = len(avail)
                items = "".join(f"<b>• {d}</b><br>" for d in reversed(recent))
                return jsonify(
                    {
                        "reply": (
                            f"📅 <b>Available dates for {best_ldef['name']}</b> "
                            f"<small style='color:#8b949e'>({total} total)</small>:<br>"
                            f"{items}"
                            f"<small style='color:#8b949e'>Click a badge on the map to see all.</small>"
                        ),
                        "type": "success",
                        "layers": active,
                    }
                )
            return jsonify(
                {
                    "reply": f"⚠️ No dates available for <b>{best_ldef['name']}</b>.",
                    "type": "warn",
                    "layers": active,
                }
            )
        return jsonify(
            {
                "reply": (
                    f"❌ No layer found for <b>'{layer_hint}'</b>.<br>"
                    f"Type <b>help</b> to see available layers."
                ),
                "type": "error",
                "layers": active,
            }
        )

    # ── Pre-check: "remove X and add Y [date]" ──
    remove_add_match = re.match(
        r"^\s*(?:remove|delete|hide)\s+(.+?)\s+and\s+(?:add|show|load|display)\s+(.+)$",
        text,
        re.I,
    )
    if remove_add_match:
        remove_hint = remove_add_match.group(1).strip()
        add_part = remove_add_match.group(2).strip()
        combo_replies = []

        # Remove part
        rm_matches = find_layers(remove_hint)
        if rm_matches and rm_matches[0][2] >= 0.60:
            rm_lid, rm_ldef, _ = rm_matches[0]
            if rm_lid in active:
                del active[rm_lid]
                combo_replies.append(f"🗑️ Removed <b>{rm_ldef['name']}</b>")
            else:
                combo_replies.append(f"⚠️ <b>{rm_ldef['name']}</b> is not active.")

        # Add part
        add_dates = extract_dates(add_part)
        add_hint_clean = re.sub(
            r"\s*(last\s+\d+\s+days?|last\s+week|last\s+month|latest|\d{8}.*)\s*$",
            "",
            add_part,
            flags=re.I,
        ).strip()
        add_matches = find_layers(add_hint_clean)
        if add_matches and add_matches[0][2] >= 0.60:
            add_lid, add_ldef, _ = add_matches[0]
            if not add_dates:
                add_dates = get_latest_date(add_lid)
            if add_dates:
                active[add_lid] = {
                    "name": add_ldef["name"],
                    "from": add_dates["from"],
                    "to": add_dates["to"],
                }
                combo_replies.append(
                    f"✅ Added <b>{add_ldef['name']}</b> · "
                    f"{add_dates['from']} → {add_dates['to']}"
                )

        active_layers_store[sid] = active
        return jsonify(
            {
                "reply": "<br>".join(combo_replies) if combo_replies else "✅ Done.",
                "type": "success",
                "layers": active,
            }
        )

    # ── Pre-check: regex remove detection ──
    remove_match = re.match(
        r"^\s*(?:remove|delete|hide|take\s+off|clear)\s+(.+)", text, re.I
    )
    if remove_match:
        layer_hint = re.sub(
            r"\s+(?:layer|map|overlay|from\s+map)$",
            "",
            remove_match.group(1).strip(),
            flags=re.I,
        ).strip()
        matches = find_layers(layer_hint)
        if matches and matches[0][2] >= 0.75:
            best_lid, best_ldef, _ = matches[0]
            if best_lid in active:
                del active[best_lid]
                active_layers_store[sid] = active
                return jsonify(
                    {
                        "reply": f"🗑️ Removed <b>{best_ldef['name']}</b>",
                        "type": "success",
                        "layers": active,
                    }
                )
            return jsonify(
                {
                    "reply": f"⚠️ <b>{best_ldef['name']}</b> is not active.",
                    "type": "warn",
                    "layers": active,
                }
            )

    # ── Initialize zoom state ──
    zoom_reply = None
    zoom_msg = ""

    # ── Raw lat/lon shortcut — e.g. "23.02, 72.57 and add modis ndvi" ──
    raw_latlon = _parse_latlon(text)
    if raw_latlon:
        zoom_reply = {
            "lat": raw_latlon["lat"],
            "lon": raw_latlon["lon"],
            "zoom": raw_latlon["zoom"],
        }
        zoom_msg = (
            f"🗺️ Zoomed to <b>{raw_latlon['name']}</b><br>"
            f"<small style='color:#8b949e'>"
            f"lat:{raw_latlon['lat']:.4f} lon:{raw_latlon['lon']:.4f} "
            f"zoom:{raw_latlon['zoom']}</small>"
        )
        # Check for remaining layer command after coordinates
        remaining = re.sub(
            r"[-+]?\d+\.?\d*\s*,\s*[-+]?\d+\.?\d*", "", text, flags=re.I
        ).strip()
        remaining = re.sub(r"^[\s,]*(?:and\s+)?", "", remaining, flags=re.I).strip()

        if not remaining or len(remaining) < 4:
            return jsonify(
                {
                    "reply": zoom_msg,
                    "type": "success",
                    "layers": active,
                    "zoom_to": zoom_reply,
                }
            )
        text = (
            remaining  # fall through with remaining text e.g. "add modis ndvi latest"
        )

    # ── Fuzzy zoom keyword — catches typos: "zooma", "zom", "zomm" ──
    zoom_keyword_match = re.search(
        r"\b(zoo+m+[a-z]*|zom+|zoam+|z[aeiou]m+[a-z]*)\s+(?:to|in|on|into|at)?\s*(.+)",
        text,
        re.I,
    )
    zoom_clean_match = re.search(
        r"\b(?:zoom\s+(?:to|in|on|into|at)|go\s+to|navigate\s+to|focus\s+on)\s+(.+)",
        # "show me" intentionally excluded — too greedy, catches "show me ndwi"
        text,
        re.I,
    )

    if zoom_keyword_match or zoom_clean_match:
        if zoom_keyword_match:
            target = zoom_keyword_match.group(2).strip()
            full_match_str = zoom_keyword_match.group(0)
        else:
            target = zoom_clean_match.group(1).strip()
            full_match_str = zoom_clean_match.group(0)

        # ── Capture "and show/add ..." BEFORE stripping it from target ──
        trailing_cmd_match = re.search(
            r"\s+and\s+((?:add|show|load|display)\s+.+)$", target, re.I
        )
        trailing_cmd = None
        if trailing_cmd_match:
            trailing_cmd = trailing_cmd_match.group(
                1
            ).strip()  # "show sentinel2 tcc last 5 days"
            target = target[: trailing_cmd_match.start()].strip()  # "dharavi mumbai"

        # Fallback strip (catches "with layer..." etc.)
        target = re.sub(
            r"\s+(?:and\s+add.*|and\s+show.*|and\s+load.*|with\s+layer.*)$",
            "",
            target,
            flags=re.I,
        ).strip()

        coords = geocode_place(target)
        if coords:
            zoom_reply = {
                "lat": coords["lat"],
                "lon": coords["lon"],
                "zoom": coords["zoom"],
            }
            zoom_msg = (
                f"🗺️ Zoomed to <b>{coords.get('name', target)}</b><br>"
                f"<small style='color:#8b949e'>"
                f"lat:{coords['lat']:.3f} lon:{coords['lon']:.3f} "
                f"zoom:{coords['zoom']}</small>"
            )

            # ── Use captured trailing cmd as remaining ──
            if trailing_cmd:
                remaining = trailing_cmd  # "show sentinel2 tcc last 5 days"
            else:
                remaining = re.sub(
                    re.escape(full_match_str), "", text, flags=re.I
                ).strip()
                remaining = re.sub(
                    r"^(and\s+|\s+and$)", "", remaining, flags=re.I
                ).strip()

            if not remaining or len(remaining) < 4:
                return jsonify(
                    {
                        "reply": zoom_msg,
                        "type": "success",
                        "layers": active,
                        "zoom_to": zoom_reply,
                    }
                )
            text = remaining  # ← "show sentinel2 tcc last 5 days" — falls through to layer processing
        else:
            return jsonify(
                {
                    "reply": (
                        f"❌ Could not locate <b>{target}</b>.<br>"
                        f"Try: <i>Madhya Pradesh</i>, <i>MP</i>, <i>Wayanad Kerala</i>"
                    ),
                    "type": "error",
                    "layers": active,
                }
            )

    # ── Pre-check: "add <layer> [date] and zoom to <place>" ──
    combined_match = re.match(
        r"^\s*(?:add|show|load|display|show\s+me)\s+(.+?)\s+and\s+"
        r"(?:zoom\s+(?:to|in|on)|go\s+to|navigate\s+to|focus\s+on)\s+(.+)$",
        text,
        re.I,
    )
    if combined_match:
        layer_part = combined_match.group(1).strip()
        place_part = combined_match.group(2).strip()

        # dates_part = extract_dates(layer_part)
        dates_part = resolve_composite_dates(layer_part, best_lid) or extract_dates(
            layer_part
        )
        date_strip_re = re.compile(
            r"\s*(last\s+\d+\s+days?|last\s+week|last\s+month|"
            r"today|\b20\d{6}\b.*|latest|recent)\s*",
            re.I,
        )
        combo_replies = []

        # ── Support "add X and Y [date] and zoom to place" ──
        # Split layer_part by " and " — each part may be a separate layer
        sub_parts = re.split(r"\s+and\s+", layer_part, flags=re.I)

        for sp in sub_parts:
            sp_clean = date_strip_re.sub("", sp).strip()
            if not sp_clean:
                continue
            matches = find_layers(sp_clean)
            if matches and matches[0][2] >= 0.50:
                best_lid, best_ldef, _ = matches[0]
                d = dates_part
                if not d:
                    d = get_latest_date(best_lid)
                if d:
                    active[best_lid] = {
                        "name": best_ldef["name"],
                        "from": d["from"],
                        "to": d["to"],
                    }
                    combo_replies.append(
                        f"✅ Added <b>{best_ldef['name']}</b> · "
                        f"{d['from']} → {d['to']}"
                    )

        coords = geocode_place(place_part)
        if coords:
            zoom_reply = {
                "lat": coords["lat"],
                "lon": coords["lon"],
                "zoom": coords["zoom"],
            }
            combo_replies.append(
                f"🗺️ Zoomed to <b>{coords.get('name', place_part)}</b><br>"
                f"<small style='color:#8b949e'>"
                f"lat:{coords['lat']:.3f} lon:{coords['lon']:.3f} "
                f"zoom:{coords['zoom']}</small>"
            )
        else:
            combo_replies.append(f"❌ Could not locate <b>{place_part}</b>.")

        active_layers_store[sid] = active
        response = {
            "reply": "<br>".join(combo_replies) if combo_replies else "✅ Done.",
            "type": "success",
            "layers": active,
        }
        if zoom_reply:
            response["zoom_to"] = zoom_reply
        return jsonify(response)

    # ── Pre-check: multi-layer "add X and Y [date]" ──
    multi_layer_match = re.match(
        r"^\s*(?:add|show|load|display)\s+(.+?)\s+and\s+"
        r"(.+?)(?:\s+(?:for\s+)?(?:last\s+\d+\s+days?|last\s+week|last\s+month|latest|\d{8}.*))?$",
        text,
        re.I,
    )
    if multi_layer_match:
        part1 = multi_layer_match.group(1).strip()
        part2 = multi_layer_match.group(2).strip()
        matches1 = find_layers(part1)
        part2_layer = re.sub(
            r"\s*(for\s+)?(last\s+\d+\s+days?|last\s+week|last\s+month|latest|\d{8}.*)\s*$",
            "",
            part2,
            flags=re.I,
        ).strip()
        matches2 = find_layers(part2_layer)

        if (
            matches1
            and matches1[0][2] >= 0.60
            and matches2
            and matches2[0][2] >= 0.60
            and not re.search(r"\bzoom\b|\bgo\s+to\b|\bnavigate\b", part2, re.I)
        ):
            # dates_shared = extract_dates(text)
            dates_shared = resolve_composite_dates(text, layer_hint) or extract_dates(
                text
            )

            multi_replies = []

            for layer_hint, matches in [(part1, matches1), (part2_layer, matches2)]:
                best_lid, best_ldef, _ = matches[0]
                d = (
                    dates_shared
                    or resolve_composite_dates(text, best_lid)
                    or get_latest_date(best_lid)
                )
                if d:
                    active[best_lid] = {
                        "name": best_ldef["name"],
                        "from": d["from"],
                        "to": d["to"],
                    }
                    multi_replies.append(
                        f"✅ Added <b>{best_ldef['name']}</b> · {d['from']} → {d['to']}"
                    )
                else:
                    multi_replies.append(
                        f"⚠️ No date available for <b>{best_ldef['name']}</b>"
                    )

            active_layers_store[sid] = active
            return jsonify(
                {
                    "reply": "<br>".join(multi_replies),
                    "type": "success",
                    "layers": active,
                }
            )

    # ─────────────────────────────────────────────
    # Ollama intent parsing
    # ─────────────────────────────────────────────
    intents = parse_intent(text)
    if not isinstance(intents, list):
        intents = [intents]

    replies = []

    # Vendor lock table — used to break disambiguation when vendor is explicit
    _VENDOR_KEYS = {
        "sentinel": ["sentinel2_ndvi", "sentinel2_tcc", "sentinel2_fcc"],
        "modis": ["modis_ndvi", "modis_ndwi"],
        "awifs": ["awifs_rgb", "awifs_fcc"],
    }

    for intent in intents:
        action = intent.get("action", "add")
        layer_hint = (intent.get("layer") or "").strip()
        confidence = float(intent.get("confidence", 0.0))
        from_date = intent.get("from_date")
        to_date = intent.get("to_date")
        place = (intent.get("place") or "").strip()
        # dates = {"from": from_date, "to": to_date} if from_date else extract_dates(text)
        dates = (
            {"from": from_date, "to": to_date}
            if from_date
            else (resolve_composite_dates(text, best_lid) or extract_dates(text))
        )

        # Force correct action if Ollama got it wrong
        if re.match(r"^\s*(?:remove|delete|hide|take\s+off)\s+", text, re.I):
            action = "remove"
        elif re.match(r"^\s*(?:add|show|load|display)\s+", text, re.I):
            action = "add"

        # ── Zoom ──
        if action == "zoom":
            target = place or layer_hint
            if not target:
                replies.append(
                    {
                        "reply": "❌ No place specified. Try: <b>zoom to Ahmedabad</b>",
                        "type": "error",
                    }
                )
                continue
            coords = geocode_place(target)
            if coords:
                zoom_reply = {
                    "lat": coords["lat"],
                    "lon": coords["lon"],
                    "zoom": coords["zoom"],
                }
                zoom_msg = (
                    f"🗺️ Zoomed to <b>{coords.get('name', target)}</b><br>"
                    f"<small style='color:#8b949e'>"
                    f"lat:{coords['lat']:.3f} lon:{coords['lon']:.3f} "
                    f"zoom:{coords['zoom']}</small>"
                )
                replies.append({"reply": zoom_msg, "type": "success"})
            else:
                replies.append(
                    {
                        "reply": (
                            f"❌ Could not locate <b>{target}</b>.<br>"
                            f"Try: <i>Wayanad Kerala</i>, <i>Leh Ladakh</i>, <i>Dharavi Mumbai</i>"
                        ),
                        "type": "error",
                    }
                )
            continue

        # ── Info ──
        if action == "info":
            layer_list = "".join(
                f"<b>• {ldef['name']}</b><br>" for ldef in LAYERS.values()
            )
            replies.append(
                {
                    "reply": (
                        f"🗺️ <b>Available layers:</b><br>{layer_list}<br>"
                        f"Type: <b>add &lt;layer&gt;</b> to add one."
                    ),
                    "type": "bot",
                }
            )
            continue

        # ── Clear ──
        if action == "clear":
            active.clear()
            active_layers_store[sid] = active
            replies.append({"reply": "🧹 All layers cleared.", "type": "success"})
            continue

        # ── Add / Remove ──
        if not layer_hint:
            continue

        matches = find_layers(layer_hint)
        if not matches:
            matches = find_layers(text)
        if not matches:
            replies.append(
                {
                    "reply": (
                        f"❌ No layer found for <b>'{layer_hint}'</b>.<br>"
                        f"Type <b>help</b> to see available layers."
                    ),
                    "type": "error",
                }
            )
            continue

        best_lid, best_ldef, best_score = matches[0]

        # Typo confirm — score < 0.75, single intent only
        if best_score < 0.75 and len(intents) == 1:
            if best_score < 0.50:
                replies.append(
                    {
                        "reply": (
                            f"❓ Not sure what you meant by <b>'{text}'</b>.<br>"
                            f"Type <b>help</b> for available commands."
                        ),
                        "type": "warn",
                    }
                )
                continue
            pending_store[sid] = {
                "type": "confirm_typo",
                "action": action,
                "layer": (best_lid, best_ldef),
                "dates": dates,
            }
            replies.append(
                {
                    "reply": (
                        f"🤔 Did you mean <b>{best_ldef['name']}</b>?<br>"
                        f"<small style='color:#8b949e'>You typed: <i>'{layer_hint}'</i> "
                        f"({best_score*100:.0f}% match)</small><br>"
                        f"Reply <b>yes</b> or <b>no</b>."
                    ),
                    "type": "warn",
                }
            )
            continue

        # Multiple close matches
        if len(matches) > 1 and matches[1][2] >= 0.80 and len(intents) == 1:

            # ── NEW: if top match is exact/perfect, skip disambiguation entirely ──
            if best_score >= 0.99:
                pass  # fall through directly to add/remove execution below

            else:
                # Vendor lock check
                vendor_lock = None
                for vkey, vlids in _VENDOR_KEYS.items():
                    if vkey in layer_hint.lower():
                        vendor_matches = [m for m in matches if m[0] in vlids]
                        if len(vendor_matches) == 1:
                            vendor_lock = vendor_matches[0]
                        break

                if vendor_lock:
                    best_lid, best_ldef, best_score = vendor_lock
                    matches = [vendor_lock]
                else:
                    top = matches[:4]
                    options_html = "".join(
                        f"<b>{i+1}.</b> {m[1]['name']} "
                        f"<small style='color:#8b949e'>({m[2]*100:.0f}%)</small><br>"
                        for i, m in enumerate(top)
                    )
                    pending_store[sid] = {
                        "type": "disambiguate",
                        "action": action,
                        "candidates": top,
                        "dates": dates,
                    }
                    replies.append(
                        {
                            "reply": f"Found {len(top)} layers:<br>{options_html}Which? (1–{len(top)})",
                            "type": "warn",
                        }
                    )
                    continue

        # No date → auto latest
        # if action == "add" and not dates:
        #     dates = resolve_composite_dates(
        #         text, best_lid
        #     )  # ← composite anchor to VEDAS latest
        #     if not dates:
        #         dates = get_latest_date(best_lid)  # ← single latest date
        #     if not dates:
        #         pending_store[sid] = {
        #             "type": "need_date",
        #             "layer": (best_lid, best_ldef),
        #         }
        #         avail = get_available_dates(best_lid)
        #         recent = avail[-3:] if avail else []
        #         hint = "<br>Recent: " + ", ".join(recent) if recent else ""
        #         replies.append(
        #             {
        #                 "reply": (
        #                     f"📅 Date for <b>{best_ldef['name']}</b>?<br>"
        #                     f"e.g. <i>latest</i> or <i>20260201 to 20260210</i>.{hint}"
        #                 ),
        #                 "type": "warn",
        #             }
        #         )
        #         continue
        if action == "add" and not dates:
            # Try composite first (anchors to VEDAS latest date, not today)
            dates = resolve_composite_dates(text, best_lid)
            if not dates:
                # Fall back to single latest date from VEDAS
                dates = get_latest_date(best_lid)
            if not dates:
                pending_store[sid] = {
                    "type": "need_date",
                    "layer": (best_lid, best_ldef),
                }
                avail = get_available_dates(best_lid)
                recent = avail[-3:] if avail else []
                hint = "Recent: " + ", ".join(recent) if recent else ""
                replies.append(
                    {
                        "reply": f"📅 Date for {best_ldef['name']}?\ne.g. latest or 20260201 to 20260210. {hint}",
                        "type": "warn",
                    }
                )
                continue

        # Execute
        if action == "remove":
            if best_lid in active:
                del active[best_lid]
                replies.append(
                    {
                        "reply": f"🗑️ Removed <b>{best_ldef['name']}</b>",
                        "type": "success",
                    }
                )
            else:
                replies.append(
                    {
                        "reply": f"⚠️ <b>{best_ldef['name']}</b> is not active.",
                        "type": "warn",
                    }
                )
        else:
            active[best_lid] = {
                "name": best_ldef["name"],
                "from": dates["from"],
                "to": dates["to"],
            }
            replies.append(
                {
                    "reply": f"✅ Added <b>{best_ldef['name']}</b> · {dates['from']} → {dates['to']}",
                    "type": "success",
                }
            )

    active_layers_store[sid] = active

    # ── Build combined reply ──
    layer_replies = "<br>".join(r["reply"] for r in replies) if replies else ""

    if zoom_msg and layer_replies:
        combined_reply = zoom_msg + "<br>" + layer_replies
    elif zoom_msg:
        combined_reply = zoom_msg
    elif layer_replies:
        combined_reply = layer_replies
    else:
        combined_reply = "✅ Done."

    has_error = any(r.get("type") == "error" for r in replies)
    has_warn = any(r.get("type") == "warn" for r in replies)
    combined_type = "error" if has_error else ("warn" if has_warn else "success")

    response = {"reply": combined_reply, "type": combined_type, "layers": active}
    if zoom_reply:
        response["zoom_to"] = zoom_reply

    return jsonify(response)


# ── REPLACE @app.route("/wms_proxy/<layer_id>") entirely with this ──


def extract_composite_n(text: str) -> int | None:
    """Extract N from any composite/composition phrasing."""
    m = re.search(
        r"\bcomposit(?:e|ion)\s+(?:of\s+)?(\d+)\s*d(?:ays?)?\b"  # "composition of 30 days"
        r"|\b(\d+)\s*d(?:ays?)?\s+composit(?:e|ion)\b"  # "30 days composition"
        r"|\b(\d+)\s*d(?:ays?)\s+mosaic\b"  # "30 day mosaic"
        r"|\b(1|5|10|15|30)d\b",  # bare "5d", "30d"
        text,
        re.I,
    )
    if not m:
        return None
    return int(next(g for g in m.groups() if g is not None))


def resolve_composite_dates(text: str, layer_id: str) -> dict | None:
    n = extract_composite_n(text)
    if n is None:
        return None

    # Use cached available dates — populated by _prefetch_dates() at startup
    avail = get_available_dates(layer_id)
    if not avail:
        # VEDAS dates unavailable — return None so user gets prompted for date
        print(
            f"[Composite] {layer_id}: n={n}d, no dates available → prompting",
            flush=True,
        )
        return None

    # Anchor composite range to ACTUAL last available VEDAS date
    anchor = datetime.strptime(avail[-1], "%Y%m%d")
    from_d = (anchor - timedelta(days=n)).strftime("%Y%m%d")
    to_d = anchor.strftime("%Y%m%d")
    print(
        f"[Composite] {layer_id}: n={n}d → {from_d} to {to_d} (VEDAS latest={avail[-1]})",
        flush=True,
    )

    return {"from": from_d, "to": to_d}


@app.route("/wms_params/<layer_id>")
def wms_params(layer_id):
    """
    Returns pre-built WMS params as JSON.
    Called ONCE per layer add — NOT per tile.
    JS appends &BBOX= per tile and calls VEDAS directly.
    """
    if layer_id not in LAYERS:
        return jsonify({"error": f"Layer not found: {layer_id}"}), 404

    from_date = request.args.get("from", "")
    to_date = request.args.get("to", from_date)

    ldef = LAYERS[layer_id]

    # build_params() substitutes from_date, to_date + all band defaults
    params = ldef["build_params"](from_date, to_date)

    # Remove keys that should NOT be sent to VEDAS / to JS
    params.pop("BBOX", None)  # JS computes per tile
    params.pop("wms", None)  # accidentally added by build_params

    return jsonify(
        {
            "base_url": ldef["wms_base"],
            "params": params,
        }
    )


@app.route("/available_dates/<layer_id>")
def available_dates(layer_id):
    if layer_id not in LAYERS:
        return jsonify({"error": f"Unknown layer: {layer_id}"}), 404

    dates = get_available_dates(layer_id)
    if not dates:
        return jsonify({"error": "No dates found for this layer"}), 404

    ldef = LAYERS[layer_id]
    return jsonify(
        {
            "layer_id": layer_id,
            "dataset_id": ldef.get("dataset_id"),  # ← was DATASET_IDS.get(layer_id)
            "count": len(dates),
            "first": dates[0],
            "latest": dates[-1],
            "dates": dates,
        }
    )


import struct, zlib


def _transparent_png_1x1() -> bytes:
    """Return a 1x1 transparent PNG as bytes."""

    def chunk(name: bytes, data: bytes) -> bytes:
        c = struct.pack(">I", len(data)) + name + data
        return c + struct.pack(">I", zlib.crc32(name + data) & 0xFFFFFFFF)

    signature = b"\x89PNG\r\n\x1a\n"
    ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0))
    idat = chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00\x00"))
    iend = chunk(b"IEND", b"")
    return signature + ihdr + idat + iend


@app.route("/available_dates_all")
def available_dates_all():
    results = {}
    for layer_id, ldef in LAYERS.items():  # ← was DATASET_IDS
        dates = get_available_dates(layer_id)
        results[layer_id] = {
            "dataset_id": ldef.get("dataset_id"),
            "count": len(dates),
            "first": dates[0] if dates else None,
            "latest": dates[-1] if dates else None,
            "dates": dates,
        }
    return jsonify(results)


@app.route("/layers/active")
def layers_active():
    return jsonify(get_active(get_sid()))


@app.route("/wms_tile/<layer_id>")
def wms_tile(layer_id):
    if layer_id not in LAYERS:
        return transparent_png_1x1(), 200, {"Content-Type": "image/png"}

    ldef = LAYERS[layer_id]
    wms = ldef.get("wms", {})
    if not wms:
        return transparent_png_1x1(), 200, {"Content-Type": "image/png"}

    from_date = request.args.get("from", "")
    to_date = request.args.get("to", from_date)
    bbox = request.args.get("bbox", "")

    # Build ARGS: substitute dates + band param defaults
    args = wms.get("args_template", "")
    args = args.replace("{from_date}", from_date).replace("{to_date}", to_date)
    band_params = ldef.get("band_params", {})
    for key, bp in band_params.items():
        args = args.replace(f"{{{key}}}", str(bp.get("default", "")))

    params = {
        "SERVICE": "WMS",
        "VERSION": "1.3.0",
        "REQUEST": "GetMap",
        "FORMAT": "image/png",
        "TRANSPARENT": "true",
        "name": wms.get("name", ""),
        "layers": wms.get("layers", ""),
        "PROJECTION": wms.get("projection", "EPSG:4326"),
        "CRS": wms.get("projection", "EPSG:4326"),
        "WIDTH": "256",  # ← always 256, ignore layer JSON width
        "HEIGHT": "256",  # ← always 256, ignore layer JSON height
        "STYLES": "",
        "ARGS": args,
        "BBOX": bbox,
    }

    try:
        r = requests.get(
            wms.get("url", ""),
            params=params,
            timeout=15,
            stream=True,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; GeoChat/1.0)",
                "Referer": "https://vedas.sac.gov.in/",
            },
        )
        return (
            r.content,
            200,
            {
                "Content-Type": "image/png",
                "Cache-Control": "public, max-age=3600",
                "Access-Control-Allow-Origin": "*",  # ← OL canvas can read tile
            },
        )
    except Exception as e:
        print(f"[wms_tile] {layer_id} error: {e}", flush=True)
        return transparent_png_1x1(), 200, {"Content-Type": "image/png"}


@app.route("/layers/clear", methods=["POST"])
def layers_clear():
    sid = get_sid()
    active_layers_store[sid] = {}
    pending_store.pop(sid, None)
    # Optional: clear tile cache too so user gets fresh tiles after reset
    # _tile_cache._cache.clear()   # ← uncomment if you want full cache bust on clear
    return jsonify({"reply": "🧹 All layers cleared.", "type": "success", "layers": {}})


# @app.route("/ollama_health")
# def ollama_health():
#     host = os.getenv("OLLAMA_HOST", "http://192.168.2.213:11434")
#     try:
#         r = requests.get(f"{host}/api/tags", timeout=3)
#         return jsonify({"status": "ok"}), 200
#     except Exception as e:
#         return jsonify({"status": "error", "detail": str(e)}), 503


def _get_layer_wms_configs():
    out = {}
    for lid, ldef in LAYERS.items():
        wms = ldef.get("wms", {})
        if not wms:
            continue
        out[lid] = {
            "id": lid,
            "name": ldef.get("name", lid),
            "wms": {
                "url": wms.get("url", ""),
                "name": wms.get("name", ""),
                "layers": wms.get("layers", ""),
                "projection": wms.get("projection", "EPSG:4326"),
                "args_template": wms.get("args_template", ""),
            },
        }
    return out


@app.route("/ollama_health")
def ollama_health():
    try:
        r = requests.get(
            "http://192.168.2.213:11434/api/tags",
            timeout=2,  # ← hard 2s cap, was missing
        )
        models = [m["name"] for m in r.json().get("models", [])]
        return jsonify({"status": "ok", "models": models})
    except requests.exceptions.Timeout:
        return jsonify({"status": "timeout", "error": "Ollama too slow"}), 503
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 503


def transparent_png_1x1():
    return (
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
        b"\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
        b"\x00\x00\x00\x0aIDATx\x9cc`\x00\x00\x00\x00\x00\x01"
        b"\x00\x01\x5c\xa3\xc4\x00\x00\x00\x00IEND\xaeB`\x82"
    )


def tile_to_bbox(z, x, y, tile_size=256):
    n = 2.0**z
    lon_left = (x / n) * 360.0 - 180.0
    lon_right = ((x + 1) / n) * 360.0 - 180.0
    lat_top = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    lat_bottom = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y + 1) / n))))
    return f"{lat_bottom:.6f},{lon_left:.6f},{lat_top:.6f},{lon_right:.6f}"


@app.route("/wmts_proxy/<int:z>/<int:col>/<int:row>.png")
def wmts_proxy(z, col, row):
    url = "https://vedas.sac.gov.in/geoserver/admin_gwc/service/wmts"
    params = {
        "layer": "vedas_gis:india_admin_boundary_grp_07032025",
        "tilematrixset": "EPSG:4326",
        "Service": "WMTS",
        "Request": "GetTile",
        "Version": "1.0.0",
        "Format": "image/png",
        "TileMatrix": f"EPSG:4326:{z}",
        "TileCol": col,
        "TileRow": row,
    }
    # ← VEDAS blocks plain Python requests — spoof a browser
    proxy_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://vedas.sac.gov.in/",
        "Accept": "image/png,image/*,*/*;q=0.8",
    }
    try:
        r = requests.get(url, params=params, headers=proxy_headers, timeout=15)
        ct = r.headers.get("Content-Type", "")

        # ← WMTS often returns XML ServiceException with HTTP 200 — catch it
        if "image" not in ct:
            print(
                f"[WMTS] Non-image response z={z} col={col} row={row} "
                f"status={r.status_code} ct={ct}\n{r.text[:400]}",
                flush=True,
            )
            return transparent_png_1x1(), 200, {"Content-Type": "image/png"}

        return (
            r.content,
            200,
            {
                "Content-Type": "image/png",
                "Cache-Control": "public, max-age=86400",
                "Access-Control-Allow-Origin": "*",  # ← allow OL canvas to read tiles
            },
        )
    except Exception as e:
        print(f"[WMTS] proxy error z={z} col={col} row={row}: {e}", flush=True)
        return transparent_png_1x1(), 200, {"Content-Type": "image/png"}


class _TileCache:
    """
    Simple thread-safe LRU in-memory tile cache.
    Stores raw PNG bytes. 512 tiles ≈ 8–12 MB RAM.
    TTL: 3600s (1 hour) — WMS tiles don't change that fast.
    """

    def __init__(self, maxsize: int = 512, ttl: int = 3600):
        self._cache = OrderedDict()
        self._times = {}
        self._maxsize = maxsize
        self._ttl = ttl
        self._lock = threading.Lock()

    def _key(self, layer_id, from_date, to_date, bbox) -> str:
        raw = f"{layer_id}|{from_date}|{to_date}|{bbox}"
        return hashlib.md5(raw.encode()).hexdigest()

    def get(self, layer_id, from_date, to_date, bbox) -> bytes | None:
        import time

        key = self._key(layer_id, from_date, to_date, bbox)
        with self._lock:
            if key not in self._cache:
                return None
            # TTL check
            if time.time() - self._times[key] > self._ttl:
                del self._cache[key]
                del self._times[key]
                return None
            self._cache.move_to_end(key)  # LRU refresh
            return self._cache[key]

    def set(self, layer_id, from_date, to_date, bbox, data: bytes) -> None:
        import time

        key = self._key(layer_id, from_date, to_date, bbox)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            else:
                if len(self._cache) >= self._maxsize:
                    evicted = next(iter(self._cache))
                    del self._cache[evicted]
                    del self._times[evicted]
                self._cache[key] = data
            self._times[key] = time.time()


_tile_cache = _TileCache(maxsize=512, ttl=3600)


@app.route("/session/clear", methods=["POST"])
def session_clear():
    sid = get_sid()
    active_layers_store.pop(sid, None)
    pending_store.pop(sid, None)
    return jsonify({"status": "ok"})


import threading


def _prefetch_dates():
    for lid in LAYERS:
        try:
            get_available_dates(lid)
            print(f"[Prefetch] Cached dates for {lid}", flush=True)
        except Exception as e:
            print(f"[Prefetch] Failed {lid}: {e}", flush=True)


threading.Thread(target=_prefetch_dates, daemon=True).start()


if __name__ == "__main__":

    app.run(debug=True, host="0.0.0.0", port=1712)
