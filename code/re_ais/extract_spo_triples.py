import json
import os
from tqdm import tqdm
from langchain_core.documents import Document
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_community.chat_models import ChatOllama

# === Paths ===
OUTPUT_DIR = "/ssd/hamed/wikipedia/"
DOC_PATH = f"{OUTPUT_DIR}retrieved_context_docs.json"
TRIPLES_OUTPUT_PATH = f"{OUTPUT_DIR}raw_spo_triples.json"
PROGRESS_PATH = f"{OUTPUT_DIR}spo_processed_indices.json"

# === Load input documents ===
print("📄 Loading documents...")
with open(DOC_PATH, "r") as f:
    retrieved_docs = json.load(f)

docs = [entry["doc_text"] for entry in retrieved_docs]

# === Load previously saved SPO triples (if any) ===
if os.path.exists(TRIPLES_OUTPUT_PATH):
    with open(TRIPLES_OUTPUT_PATH, "r") as f:
        spo_triples = json.load(f)
else:
    spo_triples = []

# === Load processed indices to skip ===
if os.path.exists(PROGRESS_PATH):
    with open(PROGRESS_PATH, "r") as f:
        processed_indices = set(json.load(f))
else:
    processed_indices = set()

# === Initialize Ollama LLM + transformer ===
print("🚀 Initializing LLM and transformer...")
llm = ChatOllama(model="llama3:8b", temperature=0)
llm_transformer = LLMGraphTransformer(llm=llm)

# === Async SPO extractor ===
async def extract_graph_docs(raw_docs, start_idx=0, batch_size=10):
    for i in range(start_idx, len(raw_docs), batch_size):
        batch_indices = list(range(i, min(i + batch_size, len(raw_docs))))
        if all(idx in processed_indices for idx in batch_indices):
            continue

        print(f"🔍 Processing batch {i}–{i + batch_size}...")

        # Create LangChain Document objects just for this batch
        batch = [Document(page_content=raw_docs[idx]) for idx in batch_indices]

        try:
            graph_docs = await llm_transformer.aconvert_to_graph_documents(batch)
        except Exception as e:
            print(f"❌ Skipping batch {i} due to error: {e}")
            continue

        for doc_idx, graph_doc in zip(batch_indices, graph_docs):
            try:
                for rel in graph_doc.relationships:
                    triple = (rel.source.id, rel.type, rel.target.id)
                    spo_triples.append({
                        "doc_text": raw_docs[doc_idx],
                        "triple": triple
                    })
                processed_indices.add(doc_idx)
            except Exception as e:
                print(f"⚠️ Failed to parse graph_doc at idx {doc_idx}: {e}")
                continue

        # === Save progress ===
        with open(TRIPLES_OUTPUT_PATH, "w") as f:
            json.dump(spo_triples, f, indent=2)

        with open(PROGRESS_PATH, "w") as f:
            json.dump(sorted(list(processed_indices)), f)

    print(f"✅ Finished. Total triples: {len(spo_triples)}")


# === Run main ===
if __name__ == "__main__":
    import asyncio
    asyncio.run(extract_graph_docs(docs))
