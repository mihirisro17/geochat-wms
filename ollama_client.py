import os
import re
import json
import requests
import urllib.parse
import psycopg2


OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://192.168.2.213:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")


# ── Database config ──
DB_CONFIG = {
    "host": os.getenv("DB_HOST", "192.168.2.149"),
    "port": int(os.getenv("DB_PORT", "5433")),
    "dbname": os.getenv("DB_NAME", "geoentity_stats"),
    "user": os.getenv("DB_USER", "postgres"),
    "password": os.getenv("DB_PASSWORD", "Vedas@123"),
}


INTENT_PROMPT = """
You are a GeoChat assistant for a satellite map dashboard of India.

LAYERS AVAILABLE:
- awifs_rgb       → AWiFS RGB
- sentinel2_ndvi  → Sentinel-2 NDVI
- modis_ndvi      → MODIS NDVI
- modis_ndwi      → MODIS NDWI

YOUR JOB: Extract ALL actions from user message. Return ONLY a JSON array.

RULES:
- Return an ARRAY always, even for single action
- action: MUST be exactly one of "add", "remove", "zoom", "info", "clear"
- "remove", "delete", "hide", "take off" → action MUST be "remove"
- "add", "show", "load", "display"       → action MUST be "add"
- layer: layer name as typed by user (for add/remove)
- place: place name as typed by user (for zoom)
- from_date / to_date: YYYYMMDD if mentioned, else null
- confidence: 0.0–1.0

EXAMPLES:
Input: "add modis ndvi and awifs rgb"
Output: [{"action":"add","layer":"modis ndvi","from_date":null,"to_date":null,"confidence":0.95},{"action":"add","layer":"awifs rgb","from_date":null,"to_date":null,"confidence":0.95}]

Input: "remove AWiFS RGB"
Output: [{"action":"remove","layer":"AWiFS RGB","from_date":null,"to_date":null,"confidence":1.0}]

Input: "delete modis ndvi"
Output: [{"action":"remove","layer":"modis ndvi","from_date":null,"to_date":null,"confidence":1.0}]

Input: "hide sentinel ndvi"
Output: [{"action":"remove","layer":"sentinel ndvi","from_date":null,"to_date":null,"confidence":1.0}]

Input: "remove modis ndwi and add awifs rgb"
Output: [{"action":"remove","layer":"modis ndwi","from_date":null,"to_date":null,"confidence":1.0},{"action":"add","layer":"awifs rgb","from_date":null,"to_date":null,"confidence":0.95}]

Input: "zoom to Ahmedabad district"
Output: [{"action":"zoom","layer":"","place":"Ahmedabad district","confidence":0.95}]

Input: "add sentinel ndvi last 7 days and zoom to Punjab"
Output: [{"action":"add","layer":"sentinel ndvi","from_date":"20260220","to_date":"20260227","confidence":0.95},{"action":"zoom","layer":"","place":"Punjab India","confidence":0.95}]

Input: "help"
Output: [{"action":"info","layer":"","confidence":1.0}]

Input: "clear all"
Output: [{"action":"clear","layer":"","confidence":1.0}]

OUTPUT: JSON array only. No explanation. No markdown.
"""


GEOCODE_PROMPT = """
You are a geocoding assistant for India.
Given a place name, return its center coordinates and zoom level as JSON only.

zoom scale:
- 5  = full country
- 6  = large state
- 7  = small state / large district
- 8  = city / district HQ
- 9  = town / taluka
- 10 = small town
- 11 = village
- 12 = neighbourhood / ward

EXAMPLES:
Input: "Gujarat"
Output: {"name":"Gujarat","lat":22.3,"lon":72.6,"zoom":6}

Input: "Ahmedabad"
Output: {"name":"Ahmedabad","lat":23.03,"lon":72.58,"zoom":9}

Input: "Wayanad Kerala"
Output: {"name":"Wayanad","lat":11.6,"lon":76.1,"zoom":9}

Input: "Leh Ladakh"
Output: {"name":"Leh","lat":34.16,"lon":77.58,"zoom":9}

Input: "Dharavi Mumbai"
Output: {"name":"Dharavi","lat":19.04,"lon":72.85,"zoom":12}

Input: "Kaziranga Assam"
Output: {"name":"Kaziranga","lat":26.58,"lon":93.17,"zoom":10}

Output JSON only. No explanation. No markdown.
"""


# ── State abbreviations ──
STATE_ABBR = {
    "mp": "Madhya Pradesh India",
    "up": "Uttar Pradesh India",
    "ap": "Andhra Pradesh India",
    "hp": "Himachal Pradesh India",
    "uk": "Uttarakhand India",
    "wb": "West Bengal India",
    "tn": "Tamil Nadu India",
    "jk": "Jammu and Kashmir India",
    "j&k": "Jammu and Kashmir India",
    "dk": "Dakshin Kannada India",
    "mh": "Maharashtra India",
    "gj": "Gujarat India",
    "rj": "Rajasthan India",
    "ka": "Karnataka India",
    "kl": "Kerala India",
    "ts": "Telangana India",
    "od": "Odisha India",
    "br": "Bihar India",
    "jh": "Jharkhand India",
    "ga": "Goa India",
    "dl": "Delhi India",
    "pb": "Punjab India",
    "hr": "Haryana India",
    "as": "Assam India",
}


# ── Noise words to strip from place queries ──
# NOTE: "circle" is intentionally NOT here — it's a valid admin unit in Assam
_STRIP_WORDS = {
    # Slang / filler
    "og",
    "tbh",
    "lol",
    "lmao",
    "ngl",
    "imo",
    "idk",
    "fyi",
    "btw",
    "rn",
    "asap",
    "pls",
    "plz",
    "bro",
    "dude",
    "yaar",
    # Articles / prepositions (only safe to remove when multi-word)
    "the",
    "a",
    "an",
    "at",
    "in",
    "on",
    "of",
    "near",
    "around",
    "towards",
    # Admin noise
    "dist",
    "taluka",
    "tehsil",
    "city",
    "town",
    "area",
    "region",
    "state",
    "india",
}


def _clean_place(place: str) -> str:
    """
    Remove noise/slang words before geocoding.
    Never strips single-word queries or leaves an empty result.
    """
    words = place.strip().split()
    if len(words) <= 1:
        return place
    cleaned = [w for w in words if w.lower() not in _STRIP_WORDS]
    result = " ".join(cleaned).strip()
    return result if result else place


def _zoom_from_span(lat_span: float, lon_span: float) -> int:
    """Calculate map zoom level from bounding box degree span."""
    span = max(lat_span, lon_span)
    if span > 8:
        return 5
    elif span > 4:
        return 6
    elif span > 2:
        return 7
    elif span > 1:
        return 8
    elif span > 0.5:
        return 9
    elif span > 0.2:
        return 10
    elif span > 0.05:
        return 11
    else:
        return 12


# ── Ollama intent parser ──
def parse_intent(text: str) -> list:
    try:
        r = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": f'{INTENT_PROMPT}\nInput: "{text}"\nOutput:',
                "stream": False,
            },
            timeout=25,
        )
        r.raise_for_status()
        raw = r.json().get("response", "").strip()
        print(f"[Ollama Intent] {raw}", flush=True)

        match = re.search(r"\[.*?\]", raw, re.DOTALL)
        if match:
            result = json.loads(match.group())
            if isinstance(result, list) and result:
                return result

        match = re.search(r"\{.*?\}", raw, re.DOTALL)
        if match:
            return [json.loads(match.group())]

    except Exception as e:
        print(f"[Ollama Intent Error] {e}", flush=True)

    print("[Ollama] Falling back to fuzzy", flush=True)
    return [
        {
            "action": "add",
            "layer": text,
            "from_date": None,
            "to_date": None,
            "confidence": 0.0,
        }
    ]


# ── Hardcoded fallback coords ──
_FALLBACK_COORDS = {
    "madhya pradesh": {"name": "Madhya Pradesh", "lat": 22.97, "lon": 78.65, "zoom": 6},
    "mp": {"name": "Madhya Pradesh", "lat": 22.97, "lon": 78.65, "zoom": 6},
    "gujarat": {"name": "Gujarat", "lat": 22.30, "lon": 72.60, "zoom": 6},
    "rajasthan": {"name": "Rajasthan", "lat": 27.02, "lon": 74.21, "zoom": 6},
    "maharashtra": {"name": "Maharashtra", "lat": 19.66, "lon": 75.30, "zoom": 6},
    "karnataka": {"name": "Karnataka", "lat": 15.31, "lon": 75.71, "zoom": 6},
    "kerala": {"name": "Kerala", "lat": 10.85, "lon": 76.27, "zoom": 7},
    "tamil nadu": {"name": "Tamil Nadu", "lat": 11.12, "lon": 78.65, "zoom": 6},
    "tn": {"name": "Tamil Nadu", "lat": 11.12, "lon": 78.65, "zoom": 6},
    "andhra pradesh": {"name": "Andhra Pradesh", "lat": 15.91, "lon": 79.73, "zoom": 6},
    "ap": {"name": "Andhra Pradesh", "lat": 15.91, "lon": 79.73, "zoom": 6},
    "telangana": {"name": "Telangana", "lat": 17.85, "lon": 79.09, "zoom": 7},
    "ts": {"name": "Telangana", "lat": 17.85, "lon": 79.09, "zoom": 7},
    "uttar pradesh": {"name": "Uttar Pradesh", "lat": 26.84, "lon": 80.94, "zoom": 6},
    "up": {"name": "Uttar Pradesh", "lat": 26.84, "lon": 80.94, "zoom": 6},
    "west bengal": {"name": "West Bengal", "lat": 22.98, "lon": 87.85, "zoom": 6},
    "wb": {"name": "West Bengal", "lat": 22.98, "lon": 87.85, "zoom": 6},
    "odisha": {"name": "Odisha", "lat": 20.40, "lon": 84.79, "zoom": 6},
    "bihar": {"name": "Bihar", "lat": 25.09, "lon": 85.31, "zoom": 7},
    "jharkhand": {"name": "Jharkhand", "lat": 23.61, "lon": 85.27, "zoom": 7},
    "assam": {"name": "Assam", "lat": 26.20, "lon": 92.93, "zoom": 7},
    "punjab": {"name": "Punjab", "lat": 31.14, "lon": 75.34, "zoom": 7},
    "pb": {"name": "Punjab", "lat": 31.14, "lon": 75.34, "zoom": 7},
    "haryana": {"name": "Haryana", "lat": 29.05, "lon": 76.08, "zoom": 7},
    "hr": {"name": "Haryana", "lat": 29.05, "lon": 76.08, "zoom": 7},
    "himachal pradesh": {
        "name": "Himachal Pradesh",
        "lat": 31.10,
        "lon": 77.17,
        "zoom": 7,
    },
    "hp": {"name": "Himachal Pradesh", "lat": 31.10, "lon": 77.17, "zoom": 7},
    "uttarakhand": {"name": "Uttarakhand", "lat": 30.06, "lon": 79.01, "zoom": 7},
    "uk": {"name": "Uttarakhand", "lat": 30.06, "lon": 79.01, "zoom": 7},
    "goa": {"name": "Goa", "lat": 15.29, "lon": 74.12, "zoom": 9},
    "delhi": {"name": "Delhi", "lat": 28.61, "lon": 77.20, "zoom": 10},
    "dl": {"name": "Delhi", "lat": 28.61, "lon": 77.20, "zoom": 10},
    "mumbai": {"name": "Mumbai", "lat": 19.07, "lon": 72.87, "zoom": 10},
    "bangalore": {"name": "Bengaluru", "lat": 12.97, "lon": 77.59, "zoom": 10},
    "bengaluru": {"name": "Bengaluru", "lat": 12.97, "lon": 77.59, "zoom": 10},
    "chennai": {"name": "Chennai", "lat": 13.08, "lon": 80.27, "zoom": 10},
    "hyderabad": {"name": "Hyderabad", "lat": 17.38, "lon": 78.48, "zoom": 10},
    "kolkata": {"name": "Kolkata", "lat": 22.57, "lon": 88.36, "zoom": 10},
    "ahmedabad": {"name": "Ahmedabad", "lat": 23.02, "lon": 72.57, "zoom": 10},
    "pune": {"name": "Pune", "lat": 18.52, "lon": 73.85, "zoom": 10},
    "india": {"name": "India", "lat": 22.00, "lon": 80.00, "zoom": 5},
    "ahmedabad": {"name": "Ahmedabad", "lat": 23.02, "lon": 72.57, "zoom": 10},
    "ahmedabad gujarat": {"name": "Ahmedabad", "lat": 23.02, "lon": 72.57, "zoom": 10},
    "mumbai maharashtra": {"name": "Mumbai", "lat": 19.07, "lon": 72.87, "zoom": 10},
    "delhi ncr": {"name": "Delhi", "lat": 28.61, "lon": 77.20, "zoom": 10},
    "bangalore karnataka": {
        "name": "Bengaluru",
        "lat": 12.97,
        "lon": 77.59,
        "zoom": 10,
    },
    "bengaluru karnataka": {
        "name": "Bengaluru",
        "lat": 12.97,
        "lon": 77.59,
        "zoom": 10,
    },
    "chennai tamil nadu": {"name": "Chennai", "lat": 13.08, "lon": 80.27, "zoom": 10},
    "hyderabad telangana": {
        "name": "Hyderabad",
        "lat": 17.38,
        "lon": 78.48,
        "zoom": 10,
    },
    "pune maharashtra": {"name": "Pune", "lat": 18.52, "lon": 73.85, "zoom": 10},
    "wayanad": {"name": "Wayanad", "lat": 11.60, "lon": 76.08, "zoom": 10},
    "wayanad kerala": {"name": "Wayanad", "lat": 11.60, "lon": 76.08, "zoom": 10},
    "dharavi": {"name": "Dharavi", "lat": 19.04, "lon": 72.85, "zoom": 13},
    "dharavi mumbai": {"name": "Dharavi", "lat": 19.04, "lon": 72.85, "zoom": 13},
}

# Matches formats:
#   23.02, 72.57
#   23.02 72.57
#   lat 23.02 lon 72.57
#   lat:23.02 lon:72.57
#   23.02°N 72.57°E
#   23.02N 72.57E
_LATLON_RE = re.compile(
    r"""
    (?:lat\s*[:\s]\s*)?          # optional "lat:" or "lat "
    (-?\d{1,3}(?:\.\d+)?)        # latitude
    \s*°?\s*[NS]?\s*             # optional degree/N/S
    [,\s]+                       # separator
    (?:lon\s*[:\s]\s*)?          # optional "lon:" or "lon "
    (-?\d{1,3}(?:\.\d+)?)        # longitude
    \s*°?\s*[EW]?                # optional degree/E/W
    """,
    re.VERBOSE | re.IGNORECASE,
)


def _parse_latlon(text: str) -> dict | None:
    """
    If text IS or CONTAINS raw coordinates, return geocode-style dict directly.
    Skips any DB/Ollama/Nominatim calls entirely.
    """
    m = _LATLON_RE.search(text.strip())
    if not m:
        return None

    lat = float(m.group(1))
    lon = float(m.group(2))

    # Basic sanity — must be valid lat/lon range
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None

    # India bounds check (soft — warn but still return)
    in_india = 6.0 <= lat <= 38.0 and 68.0 <= lon <= 98.0
    if not in_india:
        print(f"[LatLon] Coordinates {lat},{lon} outside India bounds", flush=True)

    print(f"[LatLon] Parsed directly: lat={lat} lon={lon}", flush=True)
    return {
        "name": f"{lat:.4f}, {lon:.4f}",
        "lat": lat,
        "lon": lon,
        "zoom": 12,  # default to neighbourhood zoom for pinpoint coords
    }


def _fallback_geocode(place_lower: str) -> dict | None:
    """
    Try multiple key variations:
    1. Full string:          "amadavad gujarat"
    2. Before comma:         "amadavad, gujarat" → "amadavad"  (pre-normalization)
    3. First word only:      "amadavad"
    4. Without last word:    "amadavad"  (drop "gujarat")
    """
    base = place_lower.replace(" india", "").strip()

    # Build candidate keys to try in order
    candidates = [base]

    # Split on comma if present (pre-normalization case)
    if "," in base:
        candidates.append(base.split(",")[0].strip())

    # Drop last word iteratively: "amadavad gujarat" → "amadavad"
    words = base.replace(",", " ").split()
    for i in range(len(words) - 1, 0, -1):
        candidates.append(" ".join(words[:i]).strip())

    # Try each candidate
    for key in candidates:
        result = _FALLBACK_COORDS.get(key)
        if result:
            print(f"[Geocode] Fallback matched '{key}' from '{base}'", flush=True)
            return result

    return None


# def _db_geocode(place: str) -> dict | None:
#     """
#     Query public.geoentity for the place name.
#     Tries village (source_id=21) first, then tehsil (source_id=20).
#     Extracts centroid and zoom from PostGIS geometry bbox.
#     """
#     # Strip " India" suffix — DB stores plain names
#     search_name = re.sub(r",?\s*india\s*$", "", place.strip(), flags=re.I).strip()

#     try:
#         conn = psycopg2.connect(**DB_CONFIG)
#         cur = conn.cursor()

#         for source_id in [21, 20]:  # village first, then tehsil
#             cur.execute(
#                 """
#                 SELECT
#                     name,
#                     ST_Y(ST_Centroid(geom))     AS lat,
#                     ST_X(ST_Centroid(geom))     AS lon,
#                     ST_YMin(ST_Envelope(geom))  AS min_lat,
#                     ST_YMax(ST_Envelope(geom))  AS max_lat,
#                     ST_XMin(ST_Envelope(geom))  AS min_lon,
#                     ST_XMax(ST_Envelope(geom))  AS max_lon
#                 FROM public.geoentity
#                 WHERE geoentity_source_id = %s
#                   AND name ILIKE %s
#                   AND publish_flag = TRUE
#                 ORDER BY name
#                 LIMIT 1
#             """,
#                 (source_id, f"{search_name}%"),
#             )

#             row = cur.fetchone()
#             if row:
#                 name, lat, lon, min_lat, max_lat, min_lon, max_lon = row
#                 zoom = _zoom_from_span(
#                     abs(float(max_lat) - float(min_lat)),
#                     abs(float(max_lon) - float(min_lon)),
#                 )
#                 lat = float(lat)
#                 lon = float(lon)

#                 # India bounds check
#                 if 6.0 <= lat <= 38.0 and 68.0 <= lon <= 98.0:
#                     level = "village" if source_id == 21 else "tehsil"
#                     print(
#                         f"[DB Geocode] Found ({level}): {name} "
#                         f"lat={lat:.4f} lon={lon:.4f} zoom={zoom}",
#                         flush=True,
#                     )
#                     cur.close()
#                     conn.close()
#                     return {"name": name, "lat": lat, "lon": lon, "zoom": zoom}

#         cur.close()
#         conn.close()
#         print(f"[DB Geocode] No results for '{search_name}'", flush=True)
#         return None

#     except Exception as e:
#         print(f"[DB Geocode Error] {e}", flush=True)
#         return None


def _db_geocode(place: str) -> dict | None:
    search_name = re.sub(r",?\s*india\s*$", "", place.strip(), flags=re.I).strip()

    # ── Use only first meaningful token for DB search ──
    # "amadavad gujarat" → "amadavad"  (state name adds noise to levenshtein)
    search_token = search_name.split()[0] if " " in search_name else search_name
    # But keep full name if it looks like a proper multi-word place e.g. "Madhya Pradesh"
    if len(search_name.split()) == 2 and len(search_name.split()[1]) > 4:
        search_token = search_name  # likely "West Bengal", "Uttar Pradesh" etc.

    print(f"[DB Geocode] Searching for: '{search_token}'", flush=True)

    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cur = conn.cursor()

        for source_id in [21, 20]:  # village first, then tehsil
            cur.execute(
                """
                SELECT
                    name,
                    ST_Y(ST_Centroid(geom))    AS lat,
                    ST_X(ST_Centroid(geom))    AS lon,
                    ST_YMin(ST_Envelope(geom)) AS min_lat,
                    ST_YMax(ST_Envelope(geom)) AS max_lat,
                    ST_XMin(ST_Envelope(geom)) AS min_lon,
                    ST_XMax(ST_Envelope(geom)) AS max_lon,
                    levenshtein(lower(name), lower(%s::text)) AS lev_dist
                FROM public.geoentity
                WHERE geoentity_source_id = %s
                  AND publish_flag = TRUE
                  AND (
                      name ILIKE %s::text
                      OR levenshtein(lower(name), lower(%s::text)) <= 4
                  )
                ORDER BY
                    name ILIKE %s::text DESC,
                    lev_dist ASC
                LIMIT 1
            """,
                (
                    search_name,  # levenshtein lower()
                    source_id,  # geoentity_source_id
                    f"{search_name}%",  # ILIKE prefix
                    search_name,  # levenshtein in WHERE
                    f"{search_name}%",  # ORDER BY ILIKE DESC
                ),
            )

            row = cur.fetchone()
            if row:
                name, lat, lon, min_lat, max_lat, min_lon, max_lon, lev_dist = row

                # Reject if edit distance too high
                if int(lev_dist) > 4:
                    print(
                        f"[DB Geocode] Rejected low-quality match: '{name}' lev={lev_dist}",
                        flush=True,
                    )
                    continue

                zoom = _zoom_from_span(
                    abs(float(max_lat) - float(min_lat)),
                    abs(float(max_lon) - float(min_lon)),
                )
                lat = float(lat)
                lon = float(lon)

                if 6.0 <= lat <= 38.0 and 68.0 <= lon <= 98.0:
                    level = "village" if source_id == 21 else "tehsil"
                    print(
                        f"[DB Geocode] Found ({level}): {name} "
                        f"lat={lat:.4f} lon={lon:.4f} zoom={zoom} lev={lev_dist}",
                        flush=True,
                    )
                    cur.close()
                    conn.close()
                    return {"name": name, "lat": lat, "lon": lon, "zoom": zoom}

        cur.close()
        conn.close()
        print(f"[DB Geocode] No results for '{search_name}'", flush=True)
        return None

    except Exception as e:
        print(f"[DB Geocode Error] {e}", flush=True)
        return None


def _nominatim_geocode(place: str) -> dict | None:
    """Free OSM Nominatim geocoder — handles common districts/cities."""
    try:
        query = place if "india" in place.lower() else place + ", India"
        url = "https://nominatim.openstreetmap.org/search"
        params = {
            "q": query,
            "format": "json",
            "limit": 1,
            "countrycodes": "in",
            "addressdetails": 1,
        }
        headers = {"User-Agent": "GeoChat-WMS/1.0"}
        r = requests.get(url, params=params, headers=headers, timeout=10)
        r.raise_for_status()
        results = r.json()

        if not results:
            print(f"[Nominatim] No results for '{place}'", flush=True)
            return None

        hit = results[0]
        lat = float(hit["lat"])
        lon = float(hit["lon"])
        name = hit.get("display_name", place).split(",")[0].strip()

        bbox = hit.get("boundingbox")  # [minlat, maxlat, minlon, maxlon]
        if bbox:
            zoom = _zoom_from_span(
                abs(float(bbox[1]) - float(bbox[0])),
                abs(float(bbox[3]) - float(bbox[2])),
            )
        else:
            zoom = 9

        if 6.0 <= lat <= 38.0 and 68.0 <= lon <= 98.0:
            print(
                f"[Nominatim] Found: {name} lat={lat} lon={lon} zoom={zoom}", flush=True
            )
            return {"name": name, "lat": lat, "lon": lon, "zoom": zoom}

        print(f"[Nominatim] Out of India bounds: {lat},{lon}", flush=True)
        return None

    except Exception as e:
        print(f"[Nominatim] Error: {e}", flush=True)
        return None


def geocode_place(place: str) -> dict | None:
    # ── 0. Raw lat/lon ──
    latlon = _parse_latlon(place)
    if latlon:
        return latlon

    place_lower = place.lower().strip()

    # 1. Expand state abbreviations
    if place_lower in STATE_ABBR:
        place = STATE_ABBR[place_lower]
    elif "india" not in place_lower:
        place = place + " India"

    # 2. Normalize — replace commas with spaces
    #    "ahmedabad, gujarat India" → "ahmedabad gujarat India"
    place = re.sub(r"\s*,\s*", " ", place).strip()

    # 3. Strip noise/slang words
    place = _clean_place(place)

    print(f"[Geocode] Querying for: '{place}'", flush=True)

    # 4. Ollama
    try:
        r = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": OLLAMA_MODEL,
                "prompt": f'{GEOCODE_PROMPT}\nInput: "{place}"\nOutput:',
                "stream": False,
            },
            timeout=15,
        )
        r.raise_for_status()
        raw = r.json().get("response", "").strip()
        print(f"[Ollama Geocode Raw] >>>{raw}<<<", flush=True)
        match = re.search(r"\{[^{}]+\}", raw, re.DOTALL)
        if match:
            result = json.loads(match.group())
            if all(k in result for k in ["lat", "lon", "zoom"]):
                result["lat"] = float(result["lat"])
                result["lon"] = float(result["lon"])
                result["zoom"] = int(result["zoom"])
                if 6.0 <= result["lat"] <= 38.0 and 68.0 <= result["lon"] <= 98.0:
                    print(f"[Ollama Geocode] OK: {result}", flush=True)
                    return result
                print(f"[Ollama Geocode] Out of bounds: {result}", flush=True)
    except Exception as e:
        print(f"[Ollama Geocode Error] {e}", flush=True)

    # 5. Hardcoded fallback
    result = _fallback_geocode(place.lower().replace(" india", "").strip())
    if result:
        return result

    # 6. DB lookup
    result = _db_geocode(place)
    if result:
        return result

    # 7. Nominatim
    print(f"[Geocode] Trying Nominatim for '{place}'", flush=True)
    return _nominatim_geocode(place)
