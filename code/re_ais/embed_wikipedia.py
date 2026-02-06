import os, glob, math, json, gc, pickle
import numpy as np
from tqdm import tqdm
from multiprocessing import Process, Pool, cpu_count
import matplotlib.pyplot as plt
import torch
import faiss
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer
from nltk.tokenize import sent_tokenize
from datetime import datetime


# === CONFIG ===
WIKI_DIR = "/ssd/hamed/wikipedia/extracted_files/"
OUTPUT_DIR = "/ssd/hamed/wikipedia/"
EMBED_MODEL = "BAAI/bge-m3"
BATCH_SIZE = 16
MIN_PARAGRAPH_LEN = 200
OUTPUT_INDEX = os.path.join(OUTPUT_DIR, "wikipedia_faiss.index")
OUTPUT_META = os.path.join(OUTPUT_DIR, "wikipedia_sources.pkl")
SHARD_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "sharded_embeddings")
PROGRESS_FILE = os.path.join(OUTPUT_DIR, "progress.json")
MIN_TOKENS = 100
MAX_TOKENS = 512
NUM_CPUS = cpu_count()
PERCENTAGE = 25  # process only 1% of all docs

tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
NUM_GPUS = torch.cuda.device_count()
os.makedirs(SHARD_OUTPUT_DIR, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)

def clean_chunk(chunk):
    # Strip Wikipedia metadata after 'title="'
    if 'title="' in chunk:
        chunk = chunk.split('title="', 1)[-1]
        if '">' in chunk:
            chunk = chunk.split('">', 1)[-1]
    chunk = chunk.strip()
    return chunk

run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

def split_into_chunks(text, max_tokens=512):
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = []
    current_len = 0

    for sent in sentences:
        tokens = tokenizer.tokenize(sent)
        token_len = len(tokens)

        if token_len > max_tokens:
            if current_chunk:
                final_text = " ".join(current_chunk).strip()
                if len(tokenizer.tokenize(final_text)) >= MIN_TOKENS:
                    chunks.append(final_text)
                current_chunk = []
                current_len = 0
            token_splits = [tokens[i:i+max_tokens] for i in range(0, token_len, max_tokens)]
            for split in token_splits:
                text_chunk = tokenizer.convert_tokens_to_string(split).strip()
                if len(tokenizer.tokenize(text_chunk)) >= MIN_TOKENS:
                    chunks.append(text_chunk)
        elif current_len + token_len > max_tokens:
            final_text = " ".join(current_chunk).strip()
            if len(tokenizer.tokenize(final_text)) >= MIN_TOKENS:
                chunks.append(final_text)
            current_chunk = [sent]
            current_len = token_len
        else:
            current_chunk.append(sent)
            current_len += token_len

    if current_chunk:
        final_text = " ".join(current_chunk).strip()
        if len(tokenizer.tokenize(final_text)) >= MIN_TOKENS:
            chunks.append(final_text)

    return chunks

def process_file(file_path):
    documents, sources, lengths = [], [], []
    with open(file_path, "r", encoding="utf-8") as f:
        buffer = []
        for line in f:
            line = line.strip()
            if line:
                buffer.append(line)
            else:
                if buffer:
                    para = " ".join(buffer).strip()
                    chunks = split_into_chunks(para, MAX_TOKENS)
                    for chunk in chunks:
                        cleaned = clean_chunk(chunk)
                        token_count = len(tokenizer.tokenize(cleaned))
                        if token_count >= MIN_TOKENS:
                            documents.append(cleaned)
                            sources.append(file_path)
                            lengths.append(token_count)
                    buffer = []
    return documents, sources, lengths

def read_wikipedia_chunks(file_list, visualize=False):
    print(f"📥 Reading and chunking {len(file_list)} selected Wikipedia files with multiprocessing...")

    with Pool(cpu_count()) as pool:
        results = list(tqdm(pool.imap(process_file, file_list), total=len(file_list), desc="🔄 Processing"))

    documents, sources, lengths = [], [], []
    for docs, srcs, lens in results:
        documents.extend(docs)
        sources.extend(srcs)
        lengths.extend(lens)

    if visualize:
        plot_token_stats(lengths)

    return documents, sources

def plot_token_stats(lengths):
    lengths = np.array(lengths)
    print(f"📊 Paragraph Statistics (Token-Based):")
    print(f"- Total Chunks: {len(lengths)}")
    print(f"- Avg Length: {np.mean(lengths):.2f} tokens")
    print(f"- Median Length: {np.median(lengths)} tokens")
    print(f"- Min Length: {np.min(lengths)} tokens")
    print(f"- Max Length: {np.max(lengths)} tokens")

    plt.hist(lengths, bins=50, color="skyblue", edgecolor="black")
    plt.title("Distribution of Paragraph Lengths (in tokens)")
    plt.xlabel("Paragraph Length (tokens)")
    plt.ylabel("Count")
    plt.grid(True)
    plt.show()


def embed_shard(start, end, rank, docs, output_dir):
    torch.cuda.set_device(rank)
    model = SentenceTransformer(EMBED_MODEL, device=f"cuda:{rank}")
    shard = docs  # DO NOT slice again
    total_batches = math.ceil(len(shard) / BATCH_SIZE)

    print(f"[GPU {rank}] Embedding {len(shard)} docs from {start} to {end}...")

    prefix_key = f"{rank}_{start}_{run_tag}"
    tmp_prefix = os.path.join(output_dir, f"tmp_shard_{prefix_key}_batch")
    final_path = os.path.join(output_dir, f"shard_{prefix_key}.pkl")
    done_path = os.path.join(output_dir, f"shard_{prefix_key}_done.json")

    already_done = set()
    if os.path.exists(done_path):
        with open(done_path, "r") as f:
            already_done = set(json.load(f))

    for i in tqdm(range(total_batches), desc=f"GPU {rank}", position=rank):
        start_idx = i * BATCH_SIZE
        end_idx = min((i + 1) * BATCH_SIZE, len(shard))
        doc_ids = list(range(start_idx, end_idx))

        if all(str(x) in already_done for x in doc_ids):
            continue

        batch = shard[start_idx:end_idx]
        texts, embs = [], []

        try:
            embs_np = model.encode(batch, batch_size=BATCH_SIZE, show_progress_bar=False, normalize_embeddings=True)
            texts = batch
            embs = list(embs_np)
        except RuntimeError:
            print(f"[GPU {rank}] ⚠️ OOM on batch {i}. Retrying one-by-one...")
            torch.cuda.empty_cache()
            gc.collect()
            for item in batch:
                try:
                    emb = model.encode([item], batch_size=1, show_progress_bar=False, normalize_embeddings=True)
                    if emb is not None and len(emb) > 0:
                        embs.append(emb[0])
                        texts.append(item)
                except:
                    print(f"[GPU {rank}] ❌ Skipped 1 item")

        if len(embs) > 0:
            with open(f"{tmp_prefix}_{i}.pkl", "wb") as f:
                pickle.dump((texts, np.array(embs)), f)

            already_done.update([str(x) for x in doc_ids])
            with open(done_path, "w") as f:
                json.dump(list(already_done), f)

    # Merge tmp batches
    all_texts, all_embeddings = [], []
    for tmp_file in sorted(glob.glob(f"{tmp_prefix}_*.pkl")):
        with open(tmp_file, "rb") as f:
            t, e = pickle.load(f)
            all_texts.extend(t)
            all_embeddings.append(e)

    if len(all_embeddings) > 0:
        all_embeddings = np.vstack(all_embeddings)
        if os.path.exists(final_path):
            with open(final_path, "rb") as f:
                prev_texts, prev_embs = pickle.load(f)
            all_texts = prev_texts + all_texts
            all_embeddings = np.vstack([prev_embs, all_embeddings])

        with open(final_path, "wb") as f:
            pickle.dump((all_texts, all_embeddings), f)

        # Cleanup
        for tmp_file in glob.glob(f"{tmp_prefix}_*.pkl"):
            os.remove(tmp_file)
        if os.path.exists(done_path):
            os.remove(done_path)

        print(f"[GPU {rank}] ✅ Finalized {len(all_texts)} embeddings to {final_path}")
    else:
        print(f"[GPU {rank}] ⚠️ No embeddings written for shard {prefix_key}")


if __name__ == "__main__":
    all_files = sorted(glob.glob(os.path.join(WIKI_DIR, "**", "wiki_*"), recursive=True))
    total_files = len(all_files)

    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r") as f:
            last_file_index = json.load(f).get("last_file_index", 0)
    else:
        last_file_index = 0

    files_per_run = math.ceil(PERCENTAGE / 100 * total_files)
    start_index = last_file_index
    end_index = min(start_index + files_per_run, total_files)
    selected_files = all_files[start_index:end_index]

    if not selected_files:
        print("✅ All files have been processed.")
        exit()

    print(f"📂 Selected {len(selected_files)} files: index {start_index} → {end_index}")

    documents, sources = read_wikipedia_chunks(selected_files, visualize=False)

    # === Embedding across GPUs ===
    docs_per_gpu = math.ceil(len(documents) / NUM_GPUS)
    processes = []
    shard_keys = []

    for gpu_id in range(NUM_GPUS):
        shard_start = gpu_id * docs_per_gpu
        shard_end = min((gpu_id + 1) * docs_per_gpu, len(documents))
        shard = documents[shard_start:shard_end]
        if not shard:
            continue

        global_start = start_index + shard_start  # not perfect since we chunk per doc, but OK for shard name
        shard_key = f"{gpu_id}_{global_start}_{run_tag}"
        shard_keys.append(shard_key)

        print(f"⛏️ Spawning GPU {gpu_id}: docs {shard_start} → {shard_end}")
        p = Process(target=embed_shard, args=(global_start, global_start + len(shard), gpu_id, shard, SHARD_OUTPUT_DIR))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    # === Verify shard output ===
    all_success = True
    for key in shard_keys:
        shard_path = os.path.join(SHARD_OUTPUT_DIR, f"shard_{key}.pkl")
        if not os.path.exists(shard_path):
            print(f"❌ Missing shard file: {shard_path}")
            all_success = False
            continue
        with open(shard_path, "rb") as f:
            texts, embs = pickle.load(f)
            if len(texts) == 0 or len(embs) == 0:
                print(f"⚠️ Empty embedding file: {shard_path}")
                all_success = False

    # === Save progress only if all succeeded ===
    if all_success:
        # Optional: backup old progress
        if os.path.exists(PROGRESS_FILE):
            with open(PROGRESS_FILE + ".bak", "w") as f:
                json.dump({"last_file_index": start_index}, f)

        with open(PROGRESS_FILE, "w") as f:
            json.dump({"last_file_index": end_index}, f)

        print(f"✅ All GPU shards completed and progress saved: last_file_index = {end_index}")
    else:
        print("🚫 Some shards failed or were empty — progress not updated.")

