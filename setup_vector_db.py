#!/usr/bin/env python3
"""
setup_vector_db.py
──────────────────
Run ONCE to seed place embeddings into SQLite.
Re-run any time to reset (truncates and reseeds).

Usage:
    python setup_vector_db.py
"""

import sys, os

sys.path.insert(0, os.path.dirname(__file__))

from vector_store import setup_tables, upsert_place, _conn

PLACES = [
    # (name, state, lat, lon, zoom, aliases)
    ("Madhya Pradesh", "Madhya Pradesh", 22.97, 78.65, 6, ["mp", "MP", "m.p"]),
    ("Gujarat", "Gujarat", 22.30, 72.60, 6, ["gj", "GJ"]),
    ("Rajasthan", "Rajasthan", 27.02, 74.21, 6, ["rj", "RJ"]),
    ("Maharashtra", "Maharashtra", 19.66, 75.30, 6, ["mh", "MH"]),
    ("Karnataka", "Karnataka", 15.31, 75.71, 6, ["ka", "KA"]),
    ("Kerala", "Kerala", 10.85, 76.27, 7, ["kl", "KL"]),
    ("Tamil Nadu", "Tamil Nadu", 11.12, 78.65, 6, ["tn", "TN", "tamilnadu"]),
    ("Andhra Pradesh", "Andhra Pradesh", 15.91, 79.73, 6, ["ap", "AP"]),
    ("Telangana", "Telangana", 17.85, 79.09, 7, ["ts", "TS"]),
    ("Uttar Pradesh", "Uttar Pradesh", 26.84, 80.94, 6, ["up", "UP"]),
    ("West Bengal", "West Bengal", 22.98, 87.85, 6, ["wb", "WB"]),
    ("Odisha", "Odisha", 20.40, 84.79, 6, ["od", "OD", "orissa"]),
    ("Bihar", "Bihar", 25.09, 85.31, 7, ["br", "BR"]),
    ("Jharkhand", "Jharkhand", 23.61, 85.27, 7, ["jh", "JH"]),
    ("Assam", "Assam", 26.20, 92.93, 7, ["as", "AS"]),
    ("Punjab", "Punjab", 31.14, 75.34, 7, ["pb", "PB"]),
    ("Haryana", "Haryana", 29.05, 76.08, 7, ["hr", "HR"]),
    ("Himachal Pradesh", "Himachal Pradesh", 31.10, 77.17, 7, ["hp", "HP"]),
    ("Uttarakhand", "Uttarakhand", 30.06, 79.01, 7, ["uk", "UK", "uttaranchal"]),
    ("Goa", "Goa", 15.29, 74.12, 9, ["ga", "GA"]),
    ("Delhi", "Delhi", 28.61, 77.20, 10, ["dl", "DL", "NCR", "new delhi"]),
    ("Mumbai", "Maharashtra", 19.07, 72.87, 10, ["bombay", "mumbai maharashtra"]),
    ("Bengaluru", "Karnataka", 12.97, 77.59, 10, ["bangalore", "silicon valley india"]),
    ("Chennai", "Tamil Nadu", 13.08, 80.27, 10, ["madras"]),
    ("Hyderabad", "Telangana", 17.38, 78.48, 10, ["hyd", "cyberabad"]),
    ("Kolkata", "West Bengal", 22.57, 88.36, 10, ["calcutta"]),
    ("Ahmedabad", "Gujarat", 23.02, 72.57, 10, ["amdavad", "amadavad", "ahemdabad"]),
    ("Pune", "Maharashtra", 18.52, 73.85, 10, ["poona"]),
    ("Wayanad", "Kerala", 11.60, 76.08, 10, ["wayanad kerala", "wyanad"]),
    ("Dharavi", "Maharashtra", 19.04, 72.85, 13, ["dharavi mumbai", "dharavi slum"]),
    ("Leh", "Ladakh", 34.16, 77.58, 9, ["leh ladakh", "ladakh"]),
    ("Srinagar", "Jammu and Kashmir", 34.09, 74.79, 9, ["jk", "J&K", "kashmir valley"]),
    ("Kaziranga", "Assam", 26.58, 93.17, 10, ["kaziranga national park"]),
    ("Bhopal", "Madhya Pradesh", 23.26, 77.40, 10, ["bhopal mp", "city of lakes"]),
    ("Indore", "Madhya Pradesh", 22.72, 75.86, 10, ["indore mp"]),
    ("Nagpur", "Maharashtra", 21.14, 79.08, 10, ["orange city"]),
    ("Jaipur", "Rajasthan", 26.91, 75.79, 10, ["pink city", "jaipur rj"]),
    ("Lucknow", "Uttar Pradesh", 26.84, 80.94, 10, ["nawabs city"]),
    ("Patna", "Bihar", 25.59, 85.13, 10, ["pataliputra"]),
    ("Bhubaneswar", "Odisha", 20.29, 85.82, 10, ["bbsr", "temple city"]),
    ("Guwahati", "Assam", 26.18, 91.74, 10, ["gauhati"]),
    ("Chandigarh", "Punjab", 30.73, 76.77, 10, ["chd", "the city beautiful"]),
    ("Dehradun", "Uttarakhand", 30.32, 78.03, 10, ["doon valley"]),
    ("Shimla", "Himachal Pradesh", 31.10, 77.17, 10, ["simla", "queen of hills"]),
    ("Kochi", "Kerala", 9.93, 76.26, 10, ["cochin", "ernakulam"]),
    ("Thiruvananthapuram", "Kerala", 8.52, 76.93, 10, ["trivandrum", "tvm"]),
    (
        "Coimbatore",
        "Tamil Nadu",
        11.01,
        76.97,
        10,
        ["kovai", "manchester of south india"],
    ),
    ("Visakhapatnam", "Andhra Pradesh", 17.68, 83.22, 10, ["vizag", "waltair"]),
    ("Vijayawada", "Andhra Pradesh", 16.50, 80.64, 10, ["bezawada"]),
    ("Mysuru", "Karnataka", 12.29, 76.64, 10, ["mysore", "city of palaces"]),
    ("Mangaluru", "Karnataka", 12.86, 74.84, 10, ["mangalore"]),
    ("Amritsar", "Punjab", 31.63, 74.87, 10, ["golden temple city"]),
    ("Varanasi", "Uttar Pradesh", 25.32, 83.00, 10, ["banaras", "kashi", "benares"]),
    ("Agra", "Uttar Pradesh", 27.17, 78.01, 10, ["taj mahal city"]),
    ("Surat", "Gujarat", 21.17, 72.83, 10, ["diamond city"]),
    ("Vadodara", "Gujarat", 22.30, 73.19, 10, ["baroda"]),
    ("Rajkot", "Gujarat", 22.30, 70.80, 10, ["rajkot gj"]),
    ("Aurangabad", "Maharashtra", 19.87, 75.34, 10, ["chhatrapati sambhajinagar"]),
    ("Raipur", "Chhattisgarh", 21.25, 81.63, 10, ["cg capital"]),
    ("Ranchi", "Jharkhand", 23.34, 85.31, 10, ["city of waterfalls"]),
    ("Imphal", "Manipur", 24.81, 93.94, 10, ["manipur capital"]),
    ("Shillong", "Meghalaya", 25.57, 91.88, 10, ["scotland of the east"]),
    ("Aizawl", "Mizoram", 23.72, 92.72, 10, ["mizoram capital"]),
    ("Agartala", "Tripura", 23.83, 91.27, 10, ["tripura capital"]),
    ("Gangtok", "Sikkim", 27.33, 88.61, 10, ["sikkim capital"]),
    ("Itanagar", "Arunachal Pradesh", 27.08, 93.60, 10, ["ap capital"]),
    ("India", "India", 22.00, 80.00, 5, ["bharat", "hindustan", "hin"]),
]


def seed_places():
    # Truncate first
    db = _conn()
    db.execute("DELETE FROM geochat_place_embeddings")
    db.execute("DELETE FROM sqlite_sequence WHERE name='geochat_place_embeddings'")
    db.commit()
    db.close()
    print("[Seed] Cleared geochat_place_embeddings.", flush=True)

    total = success = 0
    for row in PLACES:
        total += 1
        name, state, lat, lon, zoom, aliases = row
        ok = upsert_place(name, state, lat, lon, zoom, aliases)
        success += ok
        print(
            f"[Seed] {total}/{len(PLACES)}  {name}, {state}  {'✓' if ok else '✗'}",
            flush=True,
        )

    print(f"\n[Seed] Done — {success}/{total} places embedded.", flush=True)


if __name__ == "__main__":
    print("[Seed] Setting up SQLite tables...", flush=True)
    setup_tables()
    print("[Seed] Seeding places... (first run downloads ~22MB model)\n", flush=True)
    seed_places()
    print("[Seed] ✅ Vector DB ready.", flush=True)
