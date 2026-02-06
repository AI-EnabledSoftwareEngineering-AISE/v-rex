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
OUTPUT_PATH = "/ssd/hamed/wikipedia/clip_query_terms_per_label.json"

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
You are a vision-language model expert.

Your task is:  
For each category and its list of terms, return a small set of short, visually detectable terms that:
- Are clearly recognizable in real-world images (e.g., as objects, scenes, or parts)
- Are contextually appropriate for the category
- Can appear individually in an image (not abstract concepts)
- Should avoid redundant forms like singular/plural duplicates (e.g., "foot" or "feet", not both)
- Avoid vague terms like "area", "species", "motion", etc.
- Compound terms (e.g., "ocean parkway") can be split — if both parts are visually detectable (e.g., "ocean" and "parkway")

You will be helping construct CLIP-style prompts like "a photo of pedestrian related term" — choose terms accordingly.
                                                   
Return only the *most visually plausible* terms in the context of the label.

Format:
[
  {{ "label": "<label_name>", "query_terms": ["term1", "term2", ...] }},
  ...
]

### EXAMPLES:

Label: "South Trail & Park Area"
Terms: ["area", "creek", "mountain", "park", "path", "road", "south", "summit", "track", "trail"]

Output:
[
  {{ "label": "South Trail & Park Area", "query_terms": ["creek", "mountain", "park", "path", "road", "summit", "trail", "track"] }}
]

Label: "Locomotion and Prey Acquisition in Animals"
Terms: ["animals", "bipedal", "body", "knuckle", "legs", "locomotion", "predators", "prey", "species", "walking"]

Output:
[
  {{ "label": "Locomotion and Prey Acquisition in Animals", "query_terms": ["animals", "body", "knuckle", "legs", "walking"] }}
]

Label: "Gait and Foot Dynamics"
Terms: ["foot", "gait", "ground", "leg", "motion", "running", "shoes", "speed", "toe"]

Output:
[
  {{ "label": "Gait and Foot Dynamics", "query_terms": ["foot", "ground", "leg", "running", "shoes", "toe"] }}
]

### Now for your input:

Label: "{label}"
Terms: {terms}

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
