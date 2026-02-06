# embed_wikipedia.py
import os, glob, math, torch, pickle, gc
import numpy as np
from tqdm import tqdm
from multiprocessing import Process
from sentence_transformers import SentenceTransformer

WIKI_DIR = "/ssd/hamed/wikipedia/extracted_files/"
OUTPUT_DIR = "/ssd/hamed/wikipedia/"
SHARD_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "sharded_embeddings")
EMBED_MODEL = "BAAI/bge-m3"
BATCH_SIZE = 16
MIN_PARAGRAPH_LEN = 200
NUM_GPUS = torch.cuda.device_count()

os.makedirs(SHARD_OUTPUT_DIR, exist_ok=True)

def read_wikipedia_chunks(wiki_dir):
    print("📥 Reading and chunking Wikipedia files...")
    documents, sources = [], []
    files = glob.glob(os.path.join(wiki_dir, "**", "wiki_*"), recursive=True)
    for file in tqdm(files, desc="Reading files"):
        with open(file, "r", encoding="utf-8") as f:
            buffer = []
            for line in f:
                line = line.strip()
                if line:
                    buffer.append(line)
                else:
                    para = " ".join(buffer).strip()
                    if len(para) >= MIN_PARAGRAPH_LEN:
                        documents.append(para)
                        sources.append(file)
                    buffer = []
    return documents, sources

def embed_shard(start, end, rank, docs, output_dir):
    torch.cuda.set_device(rank)
    model = SentenceTransformer(EMBED_MODEL, device=f"cuda:{rank}")
    shard = docs[start:end]

    all_embeddings = []
    all_texts = []
    total_batches = math.ceil(len(shard) / BATCH_SIZE)

    print(f"[GPU {rank}] Embedding {len(shard)} docs...")

    for i in tqdm(range(total_batches), desc=f"GPU {rank}", position=rank):
        batch = shard[i * BATCH_SIZE : (i + 1) * BATCH_SIZE]
        try:
            embs = model.encode(batch, batch_size=BATCH_SIZE, show_progress_bar=False, normalize_embeddings=True)
            all_embeddings.extend(embs)
            all_texts.extend(batch)
        except RuntimeError:
            print(f"[GPU {rank}] ⚠️ OOM on batch {i}. Retrying smaller...")
            torch.cuda.empty_cache()
            gc.collect()
            for item in batch:
                try:
                    emb = model.encode([item], batch_size=1, show_progress_bar=False, normalize_embeddings=True)
                    all_embeddings.append(emb[0])
                    all_texts.append(item)
                except:
                    print(f"[GPU {rank}] ❌ Skipped 1 item")

    out_path = os.path.join(output_dir, f"shard_{rank}.pkl")
    with open(out_path, "wb") as f:
        pickle.dump((all_texts, np.array(all_embeddings)), f)
    print(f"[GPU {rank}] ✅ Saved {len(all_embeddings)} embeddings to {out_path}")

# Run if main
if __name__ == "__main__":
    documents, _ = read_wikipedia_chunks(WIKI_DIR)
    total_docs = len(documents)
    print(f"📄 Total chunks: {total_docs}")

    shard_size = math.ceil(total_docs / NUM_GPUS)
    processes = []

    for gpu_id in range(NUM_GPUS):
        start = gpu_id * shard_size
        end = min((gpu_id + 1) * shard_size, total_docs)
        print(f"⛏️ Spawning GPU {gpu_id}: {start} to {end}")
        p = Process(target=embed_shard, args=(start, end, gpu_id, documents, SHARD_OUTPUT_DIR))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    print("✅ All embedding processes completed.")
