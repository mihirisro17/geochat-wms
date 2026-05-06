# layer_registry.py
import os
import re
import json
import glob
from difflib import SequenceMatcher

LAYERS_DIR = os.path.join(os.path.dirname(__file__), "layers")
INDIA_BBOX = "6.5,68.0,37.5,97.5"


def _load_layers() -> dict:
    """Load all layer JSON files from layers/ and build LAYERS dict."""
    layers = {}
    for path in sorted(glob.glob(os.path.join(LAYERS_DIR, "*.json"))):
        try:
            with open(path, "r") as f:
                cfg = json.load(f)
            lid = cfg["id"]
            layers[lid] = _build_layer(cfg)
            print(f"[LayerRegistry] Loaded: {lid}", flush=True)
        except Exception as e:
            print(f"[LayerRegistry] Failed to load {path}: {e}", flush=True)
    return layers


def _build_layer(cfg: dict) -> dict:
    """Convert JSON config dict into a LAYERS-compatible entry."""
    wms = cfg["wms"]
    tpl = wms["args_template"]
    band_def = cfg.get("band_params", {})
    lid = cfg["id"]

    def build_params(from_date: str, to_date: str, band_overrides: dict = None) -> dict:
        bp = {k: v["default"] for k, v in band_def.items()}
        if band_overrides:
            bp.update(band_overrides)
        args = tpl.format(from_date=from_date, to_date=to_date, **bp)
        return {
            "SERVICE": "WMS",
            "VERSION": "1.3.0",
            "REQUEST": "GetMap",
            "FORMAT": "image/png",
            "TRANSPARENT": "true",
            "name": wms["name"],
            "layers": wms["layers"],
            "PROJECTION": wms["projection"],
            "CRS": wms["projection"],
            "WIDTH": str(wms.get("width", 256)),
            "HEIGHT": str(wms.get("height", 256)),
            "BBOX": INDIA_BBOX,
            "ARGS": args,
            "STYLES": wms.get("styles", ""),
        }  # ✅ FIX 1: was missing this closing }

    return {
        "id": lid,
        "name": cfg["name"],
        "description": cfg.get("description", ""),
        "dataset_id": cfg["dataset_id"],
        "date_url": cfg.get("date_url", ""),
        "composite_options": cfg.get(
            "composite_options", ["1d", "5d", "10d", "15d", "30d"]
        ),
        "default_composite": cfg.get("default_composite", "5d"),
        "split_date_at": cfg.get("split_date_at", 0),
        "aliases": cfg.get("aliases", []),
        "band_params": band_def,
        "wms_base": wms["url"],
        "wms": wms,  # ✅ FIX 6: was missing — needed by _get_layer_wms_configs
        "build_params": build_params,
    }  # ✅ FIX 2: was missing this closing }


# ── Load once at import time ──
LAYERS: dict = _load_layers()


# ─────────────────────────────────────────────
# VECTOR INDEX
# ─────────────────────────────────────────────


def rebuild_layer_index() -> None:
    """
    (Re)build the pgvector layer index from current LAYERS dict.
    Safe to call every startup — upserts, not blind inserts.
    """
    try:
        from vector_store import upsert_layer

        for lid, ldef in LAYERS.items():
            upsert_layer(
                layer_id=lid,
                name=ldef["name"],
                description=ldef.get("description", ""),
                aliases=ldef.get("aliases", []),
                dataset_id=ldef.get("dataset_id", ""),
            )  # ✅ FIX 3: was missing this closing )

        print("[LayerRegistry] Vector index rebuild complete.", flush=True)
    except Exception as e:
        print(f"[LayerRegistry] Vector index rebuild failed: {e}", flush=True)


# ─────────────────────────────────────────────
# FUZZY MATCHING
# ─────────────────────────────────────────────


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fuzzy_score(query: str, target: str) -> float:
    q = normalize(query)
    t = normalize(target)

    if q == t:
        return 1.0

    if q in t or t in q:
        return 0.90 + 0.09 * (min(len(q), len(t)) / max(len(q), len(t)))

    q_words = set(q.split())
    t_words = set(t.split())
    if q_words and t_words:
        word_overlap = len(q_words & t_words) / len(q_words | t_words)
        if word_overlap >= 0.5:
            return 0.75 + 0.20 * word_overlap

    return SequenceMatcher(None, q, t).ratio()


def find_layers(query: str) -> list:
    """
    Multi-stage layer search:
    1. Fuzzy string matching (fast, deterministic)
    2. Vector semantic search (fallback if fuzzy top score < 0.70)
    """
    clean = re.sub(
        r"^(add|remove|show|display|load|get|fetch|zoom\s+to|zoom)\s+",
        "",
        query.strip(),
        flags=re.I,
    ).strip()
    clean = re.sub(
        r"\s+(latest|recent|last\s+\d+\s+days?|now|\d{8}.*)$", "", clean, flags=re.I
    ).strip()
    clean = re.sub(r"\s+and\s+.*$", "", clean, flags=re.I).strip()

    q_norm = normalize(clean)
    results = []

    # ── Stage 1: Fuzzy ──
    for lid, ldef in LAYERS.items():
        best = 0.0
        best = max(best, fuzzy_score(q_norm, normalize(ldef["name"])))
        best = max(best, fuzzy_score(q_norm, normalize(lid)))
        for alias in ldef.get("aliases", []):
            best = max(best, fuzzy_score(q_norm, normalize(alias)))
        if best > 0.30:
            results.append((lid, ldef, best))

    results.sort(key=lambda x: x[2], reverse=True)

    # ── Stage 2: Vector fallback ──
    top_fuzzy_score = results[0][2] if results else 0.0
    if top_fuzzy_score < 0.70:
        try:
            from vector_store import search_layers

            vec_hits = search_layers(clean, top_k=5, threshold=0.55)
            print(f"[LayerRegistry] Vector fallback hits: {vec_hits}", flush=True)

            existing_ids = {r[0] for r in results}
            for vec_lid, vec_score in vec_hits:
                ldef = LAYERS.get(vec_lid)
                if ldef and vec_lid not in existing_ids:
                    results.append((vec_lid, ldef, vec_score))
                elif ldef and vec_lid in existing_ids:
                    for i, (r_lid, r_ldef, r_score) in enumerate(results):
                        if r_lid == vec_lid:
                            results[i] = (r_lid, r_ldef, max(r_score, vec_score))
                            break

            results.sort(key=lambda x: x[2], reverse=True)
        except Exception as e:
            print(
                f"[LayerRegistry] Vector search failed (non-critical): {e}", flush=True
            )  # ✅ FIX 4: was missing this closing )

    return results


def get_layer(lid: str) -> dict | None:
    return LAYERS.get(lid)


def list_layers() -> list[dict]:
    """Return minimal info list for all layers — for help/info responses."""
    return [
        {  # ✅ FIX 5: was missing opening {
            "id": ldef["id"],
            "name": ldef["name"],
            "description": ldef["description"],
            "dataset_id": ldef["dataset_id"],
            "composite_options": ldef["composite_options"],
        }  # ✅ FIX 5: was missing closing }
        for ldef in LAYERS.values()
    ]
