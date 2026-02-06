import asyncio
import json
import os
import re
import tempfile
from tqdm import tqdm
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from asyncio import Semaphore

# === Config ===
MAX_CONCURRENCY = 3
semaphore = Semaphore(MAX_CONCURRENCY)

OUTPUT_DIR = "/ssd/hamed/wikipedia/"
RAW_TRIPLES_PATH = f"{OUTPUT_DIR}raw_spo_triples.json"
FILTERED_TRIPLES_PATH = f"{OUTPUT_DIR}final_spo_triples.json"
EVAL_PROGRESS_PATH = f"{OUTPUT_DIR}evaluated_indices.json"
MALFORMED_RESPONSES_PATH = f"{OUTPUT_DIR}llm_malformed_responses.json"

def atomic_write_json(path, data):
    with tempfile.NamedTemporaryFile("w", delete=False, dir=os.path.dirname(path)) as tmp:
        json.dump(data, tmp, indent=2)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)

# === Load Data ===
print("📄 Loading raw SPO triples...")
with open(RAW_TRIPLES_PATH, "r") as f:
    spo_triples = json.load(f)

def load_json(path, default):
    return json.load(open(path)) if os.path.exists(path) else default

scored_triples = load_json(FILTERED_TRIPLES_PATH, [])
evaluated_indices = set(load_json(EVAL_PROGRESS_PATH, []))
malformed_log = load_json(MALFORMED_RESPONSES_PATH, [])

# === Initialize 3 LLM Clients (1 per GPU)
ollama_clients = [
    ChatOllama(base_url=f"http://127.0.0.1:{port}", model="llama3:8b", temperature=0)
    for port in (11434, 11435, 11436)
]
output_parser = StrOutputParser()

# === Prompts ===
eval_prompt = ChatPromptTemplate.from_template("""
You are an expert in pedestrian safety and AI-based scene understanding.

Evaluate the following semantic triple for its coherence and usefulness:

Subject: {subject}  
Predicate: {predicate}  
Object: {object}

Instructions:
- Rate how coherent (logically valid and contextually meaningful) this triple is from 1 (bad) to 5 (excellent).
- Rate how relevant this triple is to pedestrian modeling (1–5).
- Rate how specific the triple is: does the predicate describe the relationship precisely? (1–5)

Respond only in JSON. Do NOT include any explanation or formatting:

{{
  "coherence": 4,
  "relevance": 5,
  "specificity": 3
}}
""")

rewrite_prompt = ChatPromptTemplate.from_template("""
The following triple is considered incoherent or unclear:

Subject: {subject}  
Predicate: {predicate}  
Object: {object}

Please rewrite this triple in a more semantically valid and contextually accurate way for modeling pedestrian scenarios. Output only the fixed triple in this format:

(subject, predicate, object)
""")

# === Shared state ===
rewrite_count = 0
progress_every = 10
progress_bar = tqdm(total=len(spo_triples) - len(evaluated_indices), desc="Evaluating")

# === Async triple evaluator ===
async def evaluate_one(i, item, llm):
    global rewrite_count
    async with semaphore:
        subj, pred, obj = item["triple"]
        doc_text = item["doc_text"]

        try:
            # Step 1: Evaluation
            eval_chain = eval_prompt | llm | output_parser
            response = await eval_chain.ainvoke({
                "subject": subj,
                "predicate": pred,
                "object": obj
            })

            try:
                match = re.search(r"\{.*?\}", response, re.DOTALL)
                if not match:
                    raise ValueError("No JSON object found in response.")
                parsed = json.loads(match.group(0))
                coherence = int(parsed["coherence"])
                relevance = int(parsed["relevance"])
                specificity = int(parsed["specificity"])
            except Exception as parse_err:
                malformed_log.append({
                    "index": i,
                    "input": item,
                    "raw_response": response,
                    "error": f"ParseError: {str(parse_err)}"
                })
                return

            final_subj, final_pred, final_obj = subj, pred, obj

            # Step 2: Rewrite if needed
            if coherence < 3:
                rewrite_chain = rewrite_prompt | llm | output_parser
                rewrite_resp = await rewrite_chain.ainvoke({
                    "subject": subj,
                    "predicate": pred,
                    "object": obj
                })
                match = re.search(r"\((.*?)\)", rewrite_resp)
                if match:
                    parts = [p.strip() for p in match.group(1).split(",")]
                    if len(parts) == 3:
                        final_subj, final_pred, final_obj = parts
                        rewrite_count += 1

            # Save result
            scored_triples.append({
                "doc_text": doc_text,
                "subject": final_subj,
                "predicate": final_pred,
                "object": final_obj,
                "coherence": coherence,
                "relevance": relevance,
                "specificity": specificity
            })
            evaluated_indices.add(i)

        except Exception as e:
            malformed_log.append({
                "index": i,
                "input": item,
                "error": f"OuterError: {str(e)}"
            })

        progress_bar.update(1)
        if len(evaluated_indices) % progress_every == 0:
            print(f"✅ {len(evaluated_indices)} done — rewrites: {rewrite_count}, malformed: {len(malformed_log)}")

# === Async Runner ===
async def main():
    tasks = [
        evaluate_one(i, item, ollama_clients[i % len(ollama_clients)])
        for i, item in enumerate(spo_triples)
        if i not in evaluated_indices
    ]

    for f in asyncio.as_completed(tasks):
        await f

    atomic_write_json(FILTERED_TRIPLES_PATH, scored_triples)
    atomic_write_json(EVAL_PROGRESS_PATH, sorted(list(evaluated_indices)))
    atomic_write_json(MALFORMED_RESPONSES_PATH, malformed_log)

    progress_bar.close()
    print(f"\n✅ Evaluated {len(evaluated_indices)} / {len(spo_triples)} triples.")
    print(f"🔄 Rewrote {rewrite_count} triples.")
    print(f"📄 Malformed: {len(malformed_log)}")

asyncio.run(main())
