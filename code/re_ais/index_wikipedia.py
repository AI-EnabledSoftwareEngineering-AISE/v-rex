import os
import pickle
import faiss
import numpy as np
from tqdm import tqdm

# === Config Paths ===
OUTPUT_DIR = "/ssd/hamed/wikipedia/"
SHARD_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "sharded_embeddings")
OUTPUT_INDEX = os.path.join(OUTPUT_DIR, "wikipedia_faiss.index")
OUTPUT_META = os.path.join(OUTPUT_DIR, "wikipedia_sources.pkl")

# === Settings ===
CHUNK_SIZE = 16_000

# === Merge All Shard Outputs ===
print("📦 Merging shard outputs...")
all_embeddings, all_docs = [], []

for shard_file in sorted(os.listdir(SHARD_OUTPUT_DIR)):
    if shard_file.endswith(".pkl"):
        with open(os.path.join(SHARD_OUTPUT_DIR, shard_file), "rb") as f:
            docs, embs = pickle.load(f)
            all_docs.extend(docs)
            all_embeddings.append(embs)

# === Stack and cast embeddings
embeddings = np.vstack(all_embeddings).astype("float32")
print(f"✅ Combined embeddings shape: {embeddings.shape}")

# === Normalize for cosine similarity
print("🧮 Normalizing embeddings...")
faiss.normalize_L2(embeddings)

# === Build flat CPU index
dim = embeddings.shape[1]
print(f"🛠️  Creating FAISS IndexFlatIP with dim={dim}")
cpu_index = faiss.IndexFlatIP(dim)

# === Add embeddings in safe chunks
print("📥 Adding vectors to index...")
for i in tqdm(range(0, len(embeddings), CHUNK_SIZE), desc="Indexing"):
    cpu_index.add(embeddings[i : i + CHUNK_SIZE])

print(f"✅ Final CPU index has {cpu_index.ntotal} vectors")

# === Save index and metadata
print("💾 Saving FAISS index and metadata...")
faiss.write_index(cpu_index, OUTPUT_INDEX)

with open(OUTPUT_META, "wb") as f:
    pickle.dump({"docs": all_docs}, f)

print(f"🎯 Saved FAISS index to: {OUTPUT_INDEX}")
print(f"🗂️  Saved metadata to: {OUTPUT_META}")
