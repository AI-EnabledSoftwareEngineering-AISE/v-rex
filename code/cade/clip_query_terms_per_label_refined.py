import pandas as pd
import ast
import json
import re
from tqdm import tqdm
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import BaseOutputParser

# === JSONThinkStripParser ===
class JSONThinkStripParser(BaseOutputParser):
    def parse(self, text: str):
        try:
            # Remove <think> block if present
            if "<think>" in text and "</think>" in text:
                text = re.split(r"</think>", text, flags=re.IGNORECASE)[-1].strip()
            elif "<think>" in text:
                text = text.split("<think>")[-1].strip()
            json_match = re.search(r"\[\s*{.*?}\s*]", text, re.DOTALL)
            if not json_match:
                raise ValueError("No valid JSON list found")
            return json.loads(json_match.group(0))
        except Exception as e:
            raise ValueError(f"❌ JSON parsing failed: {e}\nRaw output:\n{text}")

# === File Paths ===
CSV_PATH = "/ssd/hamed/wikipedia/llm_refined_summary.csv"
OUTPUT_PATH = "/ssd/hamed/wikipedia/clip_query_terms_per_label_refined.json"

# === Load CSV and parse terms ===
df = pd.read_csv(CSV_PATH)
label_to_terms = {}
for _, row in df.iterrows():
    label = row["Llama2_Label"]
    if pd.isna(label) or not row["Representation"]:
        continue
    try:
        terms = ast.literal_eval(row["Representation"])
        terms = [t.strip() for t in terms if isinstance(t, str)]
        label_to_terms[label] = sorted(set(terms))
    except Exception as e:
        print(f"❌ Error parsing label {label}: {e}")

# === Setup LLM ===
llm = ChatOllama(model="deepseek-r1:70b", temperature=0)
parser = JSONThinkStripParser()

# === Prompt Template ===
prompt_template = ChatPromptTemplate.from_template("""
You are a vision-language model expert and prompt formatter.

Your task is:
Given a label and a list of related terms, return only the visually plausible, reworded terms that would make sense when used in this format:

→ "a photo of a <term>"

Your output must:
- Contain only the <term> part (do not include full sentences or quotes)
- Be grammatically correct in that sentence form
- Avoid vague or overly broad words like "area", "infrastructure", "structure", etc.
- Rewrite abstract or compound terms into short, concrete visual phrases
- Prefer phrases that clearly correspond to real-world objects, scenes, or visible configurations
- Use clarifying structure where needed (e.g., "roundabout's central island", "tram near a roundabout")
- Avoid redundant or plural variations (choose the most visually plausible singular or plural form)
- Output only final terms that would work well in CLIP-style image prompts

Output format (strictly use this JSON structure):
[
  {{
    "label": "<label_name>",
    "query_terms": ["<term1>", "<term2>", ...]
  }}
]

### EXAMPLES:

Label: "Roundabouts"
Query Terms: ["central island", "roundabout", "tram"]

Output:
[
  {{
    "label": "Roundabouts",
    "query_terms": [
      "roundabout",
      "roundabout's central island",
      "tram near a roundabout"
    ]
  }}
]

Label: "New York City Boardwalks"
Query Terms: ["beach", "boardwalk", "park", "rockaway", "concrete"]

Output:
[
  {{
    "label": "New York City Boardwalks",
    "query_terms": [
      "beach boardwalk",
      "people walking on a boardwalk",
      "Rockaway Beach park"
    ]
  }}
]

Label: "Mobility Assist Devices"
Query Terms: ["mobility scooters", "scooter", "wheelchair"]

Output:
[
  {{
    "label": "Mobility Assist Devices",
    "query_terms": [
      "mobility scooter",
      "person in a wheelchair",
      "disability scooter"
    ]
  }}
]

### Now for your input:

Label: "{label}"
Query Terms: {terms}

Output:
""")


# === Run Inference ===
results = []
for label, terms in tqdm(label_to_terms.items(), desc="🎯 Generating CLIP query terms"):
    try:
        formatted_prompt = prompt_template.format(label=label, terms=", ".join(terms))
        raw_response = llm.invoke(formatted_prompt).content.strip()
        parsed = parser.parse(raw_response)
        if isinstance(parsed, list) and parsed:
            results.append(parsed[0])
    except Exception as e:
        print(f"⚠️ Error on label '{label}': {e}")
        print(f"🔎 Raw response:\n{raw_response}\n")
        continue

# === Save output ===
with open(OUTPUT_PATH, "w") as f:
    json.dump(results, f, indent=2)

print(f"\n✅ Saved refined CLIP query terms to: {OUTPUT_PATH}")