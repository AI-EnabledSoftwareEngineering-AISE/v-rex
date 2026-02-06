import os
import pickle
import faiss
import numpy as np
import hashlib
import json
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# === CONFIG ===
EMBED_MODEL = "BAAI/bge-m3"
OUTPUT_DIR = "/ssd/hamed/wikipedia/"
INDEX_PATH = os.path.join(OUTPUT_DIR, "wikipedia_faiss.index")
META_PATH = os.path.join(OUTPUT_DIR, "wikipedia_sources.pkl")
TOP_K = 25
SAVE_PATH = os.path.join(OUTPUT_DIR, "retrieved_context_docs.json")

# === Related terms deduplicated ===
related_terms = [
    "walking", "footpath", "sidewalk", "footbridge", "walker", "road", "walkway", "traffic",
    "prosaic", "running", "earthbound", "footer", "prosy", "tramper", "uninteresting", "hiker",
    "passerby", "walk", "passer-by", "walkable", "shuffler", "pavement", "promenade", "crosswalks",
    "racewalking", "underpass", "congested", "vehicular", "foot", "underpasses", "arterial",
    "roundabout", "eastbound", "hike", "pedestrian crossing", "skateboards", "wheelchair", "stamper",
    "peripatetic", "wayfarer", "ambler", "passer", "marcher", "stroller", "tripper", "stalker",
    "traveller", "rambler", "traveler", "strider", "footway", "amble", "prowl", "stroll", "ambulatory",
    "saunter", "perambulation", "british english", "gait", "pedestrianize", "trudge", "flounce",
    "walkabout", "footstep", "limper", "slogger", "plodder", "swaggerer", "totterer", "hobbler",
    "staggerer", "trudger", "jaywalker", "parader", "nondriver", "stumbler", "saunterer", "trampler",
    "stomper", "reeler", "waddler", "footwalk", "stride", "wade", "spacewalk", "stonehaven", "plod",
    "waddle", "tread", "ambulation", "vagrant", "perambulate", "ambulate", "lanes", "forwalk",
    "footsore", "thoroughfare", "walkathon", "boardwalk", "raik", "quadrupedal", "pedestrians",
    "pedestrianism", "walkman", "roadway", "unpaved", "footfall", "walkways", "intersections",
    "equestrianism", "traipse", "bimble", "step", "pace", "trek", "sidewalks", "ramp", "parking",
    "ramble", "overpass", "entrances", "slink", "intersection", "ramps", "bipedalism", "freeways",
    "thoroughfares", "tunnel", "street", "passenger", "betread", "connecting", "crossings", "crowded",
    "paved", "highways", "roads", "carriageway", "hov", "southbound", "bystander", "subway", "paths",
    "skulk", "passersby", "bus", "movement", "overbridge", "bipedally", "northbound", "cobblestone",
    "winding", "roadways", "roller skates", "corridors", "tram", "treadle", "fence", "entrance",
    "accessible", "loop", "footstrike", "freeway", "fundraising", "frontage", "stairs", "escalators",
    "interchanges", "enclosed", "quadrupedally", "alleys", "rail", "alleyway", "slog", "footpaths",
    "westbound", "lane", "overpasses", "checkpoints", "crossing", "corridor", "blocks", "speeding",
    "runway", "lameness", "shopping", "busy", "commuters", "elevated", "residential", "plazas",
    "rails", "locomotion", "spaces", "junctions", "escalator", "bustling", "interchange", "highway",
    "bike", "stepwise", "bushwalk", "toddle", "hamble", "ft", "hiking", "mobility scooter", "advocacy",
    "bunion", "footprint", "palmigrade", "tiptoe", "taligrade", "trample", "demarch", "protected",
    "stomp", "shamble", "refuge", "sheltered", "pawn", "intoxicated", "landscaped", "downtown",
    "motorized", "interurban", "directional", "oncoming", "urban", "drunk", "unlighted", "egress",
    "interstate", "unobservant", "handicapped", "passable", "recreational", "scenic", "catwalk",
    "crosswalk", "at-grade", "knucklewalk", "obesity", "footly", "clubfoot", "road surface",
    "bus-only", "foothold", "traverse", "gradatory", "one-way", "bipedal", "east-west", "north-south",
    "walk frame", "baby walker", "walk around", "travel by car", "roller shoe", "zebra crossing",
    "pelican crossing", "dual carriageway", "rush hour", "bridle path", "urbanist", "transportation",
    "jaywalk", "trail", "cross street", "right-of-way", "pedestrian bridge",
    "zebra crossing", "pelican crossing", "dual carriageway", "walk frame",
    "baby walker", "mobility scooter", "walk through", "walk around",
    "shared use path", "bikeway", "greenway", "stroller", "traffic-free",
    "walkable city", "pedestrian-friendly", "walk beat", "commuter", 
    "urban sprawl", "crosswalk signal", "protected crossing", "traffic calming",
    "pedestrian zone", "street furniture", "road rage", "trailhead"
]
related_terms = list(set(related_terms))

# === Load FAISS index and metadata ===
print("📦 Loading FAISS index and metadata...")
assert os.path.exists(INDEX_PATH), f"Missing index at {INDEX_PATH}"
assert os.path.exists(META_PATH), f"Missing metadata at {META_PATH}"

index = faiss.read_index(INDEX_PATH)
with open(META_PATH, "rb") as f:
    metadata = pickle.load(f)
documents = metadata.get("docs", [])
if not documents:
    raise ValueError("⚠️ No documents found in metadata.")

# === Load embedding model
print("🧠 Loading embedding model...")
model = SentenceTransformer(EMBED_MODEL)

# === Collect documents
seen_hashes = set()
retrieved_docs = []

print("🔍 Retrieving documents for each term...")
for term in tqdm(related_terms, desc="Querying FAISS"):
    query = f"pedestrian {term}" if "pedestrian" not in term else term
    query_emb = model.encode([query], normalize_embeddings=True)
    D, I = index.search(np.array(query_emb), TOP_K)

    for idx, sim_score in zip(I[0], D[0]):
        if idx >= len(documents):
            continue
        doc_text = documents[idx].replace("\n", " ").strip()
        token_count = len(doc_text.split())
        if token_count < 100 or token_count > 1024:
            continue
        doc_hash = hashlib.md5(doc_text.encode("utf-8")).hexdigest()
        if doc_hash in seen_hashes:
            continue
        seen_hashes.add(doc_hash)
        retrieved_docs.append({
            "query_term": term,
            "composite_query": query,
            "doc_text": doc_text,
            "sim_score": float(sim_score),
            "source_index": int(idx)
        })

# === Save to JSON
with open(SAVE_PATH, "w") as f:
    json.dump(retrieved_docs, f, indent=2)

print(f"✅ Retrieved {len(retrieved_docs)} unique, filtered documents.")
