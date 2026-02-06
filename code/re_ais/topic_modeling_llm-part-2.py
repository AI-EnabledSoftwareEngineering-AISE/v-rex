import os
import json
import random
import re
from tqdm import tqdm
import pandas as pd
from typing import List

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import BaseOutputParser
from langchain_community.chat_models import ChatOllama

# === Configuration ===
DOC_PATH = "/ssd/hamed/wikipedia/retrieved_context_docs.json"
OUTPUT_DIR = "/ssd/hamed/wikipedia/"
MODEL_NAME = "deepseek-r1:70b"  # or "llama3:8b"
BATCH_SIZE = 25                    # 25 for DeepSeek, ~12 for LLaMA3
SEED = 42

# === Load and Shuffle Documents ===
random.seed(SEED)
with open(DOC_PATH, "r") as f:
    retrieved_docs = json.load(f)

docs = [entry["doc_text"] for entry in retrieved_docs]
random.shuffle(docs)

def chunk_docs(docs: List[str], batch_size: int) -> List[List[str]]:
    return [docs[i:i + batch_size] for i in range(0, len(docs), batch_size)]

doc_batches = chunk_docs(docs, batch_size=BATCH_SIZE)

# === Custom Parser for DeepSeek output (strip <think> ... </think>) ===
class JSONThinkStripParser(BaseOutputParser):
    def parse(self, text: str):
        try:
            # Remove <think>...</think> section if present
            if "<think>" in text and "</think>" in text:
                text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1].strip()

            # Extract and parse the first valid JSON list
            json_match = re.search(r"\[.*\]", text, re.DOTALL)
            if not json_match:
                raise ValueError("No valid JSON list found")
            return json.loads(json_match.group(0))
        except Exception as e:
            raise ValueError(f"❌ JSON parsing failed: {e}\nRaw output:\n{text}")

parser = JSONThinkStripParser()

# === Initialize LLM ===
llm = ChatOllama(model=MODEL_NAME, temperature=0)

# === Prompt for Topic Discovery ===
topic_prompt = PromptTemplate.from_template("""
You are an expert in topic discovery. Analyze the following documents and extract up to 3 main topics that represent common themes.

Documents:
{docs_block}

Respond ONLY with a valid JSON list of topics. Each topic should contain:
- "label": a short name for the topic
- "keywords": a list of 3–5 representative keywords

Example:
[
  {{
    "label": "Urban Pedestrian Safety",
    "keywords": ["pedestrian", "traffic", "crosswalk", "urban", "safety"]
  }}
]
""")

# === Run Topic Modeling in Batches ===
all_topics = []

for i, batch in enumerate(tqdm(doc_batches, desc="🔍 Topic Discovery")):
    try:
        docs_block = "\n".join(f"- {doc.strip()}" for doc in batch)
        prompt_text = topic_prompt.format(docs_block=docs_block)
        raw = llm.invoke(prompt_text)
        response = raw.content  # 🛠 FIX: extract string
        parsed = parser.parse(response)
        all_topics.extend(parsed)
    except Exception as e:
        print(f"⚠️ Batch {i} failed: {e}")
        with open(f"{OUTPUT_DIR}/error_batch_{i}.txt", "w") as fout:
            fout.write(f"Prompt:\n{prompt_text}\n\nResponse:\n{str(raw)}")
        continue



# === Save Raw Topics ===
os.makedirs(OUTPUT_DIR, exist_ok=True)
with open(os.path.join(OUTPUT_DIR, "llm_raw_topics.json"), "w") as f:
    json.dump(all_topics, f, indent=2)

