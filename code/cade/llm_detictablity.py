import pandas as pd
import ast
import json
import os
import re
from tqdm import tqdm
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import BaseOutputParser

# === JSONThinkStripParser ===
class JSONThinkStripParser(BaseOutputParser):
    def parse(self, text: str):
        try:
            # Remove <think> if present
            if "<think>" in text and "</think>" in text:
                text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1].strip()
            elif "<think>" in text:
                text = text.split("<think>")[-1].strip()
            json_match = re.search(r"\{\s*\".*?\"\s*:\s*\".*?\"\s*(,\s*\".*?\"\s*:\s*\".*?\")*\s*\}", text, re.DOTALL)
            if not json_match:
                raise ValueError("No valid JSON object found")
            return json.loads(json_match.group(0))
        except Exception as e:
            raise ValueError(f"❌ JSON parsing failed: {e}\nRaw output:\n{text}")

# === Paths ===
CSV_PATH = "/ssd/hamed/wikipedia/llm_refined_summary.csv"
OUTPUT_PATH = "/ssd/hamed/wikipedia/clip_detectability_by_term.json"

# === Load and Parse CSV ===
df = pd.read_csv(CSV_PATH)
label_to_terms = {}
for _, row in df.iterrows():
    label = row["Llama2_Label"]
    if pd.isna(label) or not row["Representation"]:
        continue
    try:
        terms = ast.literal_eval(row["Representation"])
        terms = [t.strip() for t in terms if isinstance(t, str)]
        label_to_terms.setdefault(label, []).extend(terms)
    except Exception as e:
        print(f"❌ Error parsing label {label}: {e}")

# === Deduplicate terms per label ===
for label in label_to_terms:
    label_to_terms[label] = sorted(set(label_to_terms[label]))

# === Setup LLM ===
llm = ChatOllama(model="deepseek-r1:70b", temperature=0)
parser = JSONThinkStripParser()

# === Prompt Template ===
prompt_template = ChatPromptTemplate.from_template("""
You are a vision-language model expert.

For each concept, answer: Can this concept be visually recognized in an image by a model like CLIP? Just answer "yes" or "no".

Concepts:
{terms}

Reply format:
{{
  "term1": "yes",
  "term2": "no"
}}
""")

# === Ask LLM and Save Output ===
results = {}
for label, terms in tqdm(label_to_terms.items(), desc="🔍 CLIP Detectability"):
    result = {}
    for i in range(0, len(terms), 10):  # batch size = 10
        batch = terms[i:i+10]
        prompt = prompt_template.format(terms="\n".join(batch))
        try:
            raw_response = llm.invoke(prompt).content.strip()
            parsed = parser.parse(raw_response)
            result.update(parsed)
        except Exception as e:
            print(f"⚠️ Error in label '{label}' batch {i}-{i+10}: {e}")
            print(f"🔎 Raw response:\n{raw_response}\n")
            continue
    results[label] = result

# === Save Results ===
with open(OUTPUT_PATH, "w") as f:
    json.dump(results, f, indent=2)

print(f"\n✅ Saved CLIP detectability results to: {OUTPUT_PATH}")
