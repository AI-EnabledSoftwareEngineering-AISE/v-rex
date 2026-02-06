import json
import os
import re
from tqdm import tqdm
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# === Paths ===
OUTPUT_DIR = "/ssd/hamed/wikipedia/"
RAW_TRIPLES_PATH = f"{OUTPUT_DIR}raw_spo_triples.json"
FILTERED_TRIPLES_PATH = f"{OUTPUT_DIR}final_spo_triples.json"
EVAL_PROGRESS_PATH = f"{OUTPUT_DIR}evaluated_indices.json"
MALFORMED_RESPONSES_PATH = f"{OUTPUT_DIR}llm_malformed_responses.json"

# === Load raw triples ===
print("📄 Loading raw SPO triples...")
with open(RAW_TRIPLES_PATH, "r") as f:
    spo_triples = json.load(f)

# === Load previous results ===
def load_json(path, default):
    return json.load(open(path)) if os.path.exists(path) else default

scored_triples = load_json(FILTERED_TRIPLES_PATH, [])
evaluated_indices = set(load_json(EVAL_PROGRESS_PATH, []))
malformed_log = load_json(MALFORMED_RESPONSES_PATH, [])

# === Set up LLM and output parser
llm = ChatOllama(model="llama3:8b", temperature=0)
output_parser = StrOutputParser()

# === Step 1: Coherence + scoring prompt ===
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

Respond only in JSON:

{{
  "coherence": 1–5,
  "relevance": 1–5,
  "specificity": 1–5
}}
""")


# === Step 2: Rewriting prompt for incoherent triples ===
rewrite_prompt = ChatPromptTemplate.from_template("""
The following triple is considered incoherent or unclear:

Subject: {subject}  
Predicate: {predicate}  
Object: {object}

Please rewrite this triple in a more semantically valid and contextually accurate way for modeling pedestrian scenarios. Output only the fixed triple in this format:

(subject, predicate, object)
""")

# === Evaluation loop ===
print("🤖 Evaluating triples...")
rewrite_count = 0
for i, item in enumerate(tqdm(spo_triples)):
    if i in evaluated_indices:
        continue

    doc_text = item["doc_text"]
    subj, pred, obj = item["triple"]

    try:
        # Step 1: Run eval prompt
        eval_chain = eval_prompt | llm | output_parser
        response = eval_chain.invoke({
            "subject": subj,
            "predicate": pred,
            "object": obj
        })

        json_match = re.search(r"\{.*?\}", response, re.DOTALL)
        if not json_match:
            raise ValueError("No JSON found in eval response")

        scores = json.loads(json_match.group(0))
        coherence = int(scores["coherence"])
        relevance = int(scores["relevance"])
        specificity = int(scores["specificity"])

        # Step 2: If coherence < 3, attempt rewrite
        final_subject = subj
        final_predicate = pred
        final_object = obj

        if coherence < 3:
            rewrite_chain = rewrite_prompt | llm | output_parser
            rewrite_response = rewrite_chain.invoke({
                "subject": subj,
                "predicate": pred,
                "object": obj
            })

            triple_match = re.search(r"\((.*?)\)", rewrite_response)
            if triple_match:
                parts = [p.strip() for p in triple_match.group(1).split(",")]
                if len(parts) == 3:
                    final_subject, final_predicate, final_object = parts
                    rewrite_count += 1

        # Save triple (original or rewritten)
        scored_triples.append({
            "doc_text": doc_text,
            "subject": final_subject,
            "predicate": final_predicate,
            "object": final_object,
            "coherence": coherence,
            "relevance": relevance,
            "specificity": specificity
        })

        evaluated_indices.add(i)

    except Exception as e:
        print(f"⚠️ Skipping triple {i} due to error: {e}")

        malformed_log.append({
            "index": i,
            "input": {
                "doc_text": doc_text,
                "subject": subj,
                "predicate": pred,
                "object": obj
            },
            "raw_response": response if 'response' in locals() else "No response",
            "error": str(e)
        })

    # Save progress
    with open(FILTERED_TRIPLES_PATH, "w") as f:
        json.dump(scored_triples, f, indent=2)

    with open(EVAL_PROGRESS_PATH, "w") as f:
        json.dump(sorted(list(evaluated_indices)), f)

    with open(MALFORMED_RESPONSES_PATH, "w") as f:
        json.dump(malformed_log, f, indent=2)

print(f"🔄 Rewrote {rewrite_count} triples")
print(f"✅ Finished. Evaluated {len(evaluated_indices)} of {len(spo_triples)} triples.")
print(f"📄 Malformed responses saved to: {MALFORMED_RESPONSES_PATH}")
