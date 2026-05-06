# vector_store.py  — replace the top section + _get_model()

import os
import json
import sqlite3
import threading
import numpy as np

VECTOR_DB_PATH = os.getenv(
    "VECTOR_DB_PATH", os.path.join(os.path.dirname(__file__), "geochat_vectors.db")
)
EMBED_MODEL_NAME = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")

_model = None
_model_lock = threading.Lock()
_model_ready = threading.Event()  # ← signals when model is warm


def _get_model():
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is None:
            # Import here — not at module level — so Flask starts instantly
            from sentence_transformers import SentenceTransformer

            print(f"[VectorStore] Loading model: {EMBED_MODEL_NAME} ...", flush=True)
            _model = SentenceTransformer(EMBED_MODEL_NAME)
            _model_ready.set()
            print("[VectorStore] Embedding model ready.", flush=True)
    return _model


def warm_model() -> None:
    """
    Call this in a background thread at app startup.
    Blocks only that thread, not Flask request workers.
    """
    try:
        _get_model()
    except Exception as e:
        print(f"[VectorStore] Model warm-up failed: {e}", flush=True)


def embed_text(text: str) -> list[float] | None:
    try:
        model = _get_model()
        vec = model.encode(text.strip(), normalize_embeddings=True)
        return vec.tolist()
    except Exception as e:
        print(f"[VectorStore] Embed error: {e}", flush=True)
        return None


# ─── rest of vector_store.py is exactly the same as before ───

# ─────────────────────────────────────────────
# SQLITE HELPERS
# ─────────────────────────────────────────────


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(VECTOR_DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Dot product of two already-normalised vectors = cosine similarity."""
    return float(np.dot(a, b))


# ─────────────────────────────────────────────
# ONE-TIME SETUP
# ─────────────────────────────────────────────


def setup_tables() -> None:
    """
    Create SQLite tables.
    Safe to call every startup — uses IF NOT EXISTS.
    """
    db = _conn()
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS geochat_layer_embeddings (
            layer_id    TEXT PRIMARY KEY,
            name        TEXT,
            description TEXT,
            content     TEXT,
            embedding   TEXT   -- JSON float array
        );

        CREATE TABLE IF NOT EXISTS geochat_place_embeddings (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            name      TEXT,
            state     TEXT,
            lat       REAL,
            lon       REAL,
            zoom      INTEGER,
            content   TEXT,
            embedding TEXT   -- JSON float array
        );
    """
    )
    db.commit()
    db.close()
    print(f"[VectorStore] SQLite ready → {VECTOR_DB_PATH}", flush=True)


# ─────────────────────────────────────────────
# LAYER INDEX
# ─────────────────────────────────────────────


def upsert_layer(
    layer_id: str, name: str, description: str, aliases: list, dataset_id: str
) -> bool:
    content = (
        f"id: {layer_id}\n"
        f"name: {name}\n"
        f"description: {description}\n"
        f"aliases: {', '.join(aliases)}\n"
        f"dataset_id: {dataset_id}"
    )
    emb = embed_text(content)
    if not emb:
        print(f"[VectorStore] Skipping layer {layer_id} — embed failed", flush=True)
        return False

    db = _conn()
    db.execute(
        """
        INSERT INTO geochat_layer_embeddings
            (layer_id, name, description, content, embedding)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(layer_id) DO UPDATE SET
            name        = excluded.name,
            description = excluded.description,
            content     = excluded.content,
            embedding   = excluded.embedding
        """,
        (layer_id, name, description, content, json.dumps(emb)),
    )
    db.commit()
    db.close()
    print(f"[VectorStore] Upserted layer: {layer_id}", flush=True)
    return True


def search_layers(
    query: str, top_k: int = 5, threshold: float = 0.50
) -> list[tuple[str, float]]:
    """
    Returns [(layer_id, cosine_score), ...] sorted by score desc.
    Loads all layer embeddings into numpy — fine for ≤ 50 layers.
    """
    q_emb = embed_text(query)
    if not q_emb:
        return []

    q_vec = np.array(q_emb, dtype=np.float32)
    db = _conn()
    rows = db.execute(
        "SELECT layer_id, embedding FROM geochat_layer_embeddings"
    ).fetchall()
    db.close()

    scores = []
    for row in rows:
        emb = np.array(json.loads(row["embedding"]), dtype=np.float32)
        score = _cosine(q_vec, emb)
        if score >= threshold:
            scores.append((row["layer_id"], score))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


# ─────────────────────────────────────────────
# PLACE INDEX
# ─────────────────────────────────────────────


def upsert_place(
    name: str,
    state: str,
    lat: float,
    lon: float,
    zoom: int,
    aliases: list | None = None,
) -> bool:
    aliases = aliases or []
    content = (
        f"place: {name}\n"
        f"state: {state}\n"
        f"country: India\n"
        f"aliases: {', '.join(aliases)}"
    )
    emb = embed_text(content)
    if not emb:
        return False

    db = _conn()
    db.execute(
        """
        INSERT INTO geochat_place_embeddings
            (name, state, lat, lon, zoom, content, embedding)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (name, state, lat, lon, zoom, content, json.dumps(emb)),
    )
    db.commit()
    db.close()
    return True


def search_place(query: str, threshold: float = 0.60) -> dict | None:
    """
    Semantic geocoding fallback.
    Returns {"name", "lat", "lon", "zoom"} or None.
    Loads all place embeddings into numpy — fine for ≤ 200 places.
    """
    q_emb = embed_text(query)
    if not q_emb:
        return None

    q_vec = np.array(q_emb, dtype=np.float32)
    db = _conn()
    rows = db.execute(
        "SELECT name, state, lat, lon, zoom, embedding FROM geochat_place_embeddings"
    ).fetchall()
    db.close()

    best_score = -1.0
    best_row = None

    for row in rows:
        emb = np.array(json.loads(row["embedding"]), dtype=np.float32)
        score = _cosine(q_vec, emb)
        if score > best_score:
            best_score = score
            best_row = row

    if best_row and best_score >= threshold:
        print(
            f"[VectorStore] Place match: {best_row['name']}, "
            f"{best_row['state']} score={best_score:.2f}",
            flush=True,
        )
        return {
            "name": best_row["name"],
            "lat": float(best_row["lat"]),
            "lon": float(best_row["lon"]),
            "zoom": int(best_row["zoom"]),
        }

    print(f"[VectorStore] No place match above {threshold} for '{query}'", flush=True)
    return None
