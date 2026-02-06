from collections import defaultdict
import json
import os
import re
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import BaseOutputParser

# === LLM Setup ===
MODEL_NAME = "deepseek-r1:70b"  # or "llama3:8b"
llm = ChatOllama(model=MODEL_NAME, temperature=0)

# === Parser ===
class JSONThinkStripParser(BaseOutputParser):
    def parse(self, text: str):
        try:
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

# === File paths ===
OUTPUT_DIR = "/ssd/hamed/wikipedia/"
input_file = os.path.join(OUTPUT_DIR, "llm_raw_topics.json")

# === Load raw topics ===
with open(input_file, "r") as f:
    raw_topics = json.load(f)

# === Embed and cluster ===
topic_texts = [" ".join(t["keywords"]) for t in raw_topics]
model = SentenceTransformer("all-MiniLM-L6-v2")
topic_embeddings = model.encode(topic_texts, show_progress_bar=True)

n_clusters = 50
clustering = AgglomerativeClustering(n_clusters=n_clusters, metric="cosine", linkage="average")
labels = clustering.fit_predict(topic_embeddings)

grouped_topics = defaultdict(list)
for topic, label in zip(raw_topics, labels):
    grouped_topics[label].append(topic)

# === Aggregation prompt ===
aggregation_prompt = ChatPromptTemplate.from_template("""
You are an expert in topic aggregation and deduplication.

You are given a group of topics, each with:
- a label
- a list of keywords

Your task:
- Merge semantically similar or overlapping topics into a smaller number of representative topics (1 to 3 per group).
- Combine the keywords of all merged topics into a de-duplicated list.
- DO NOT invent new keywords.
- DO NOT return more topics than you received.
- DO NOT return one topic per input — only return 1 to 3 merged, meaningful groupings.

⚠️ OUTPUT RULES:
- Your entire response MUST be a valid JSON list of objects.
- Start your response with `[` and end with `]`.
- NO bullet points.
- NO Markdown.
- NO commentary.
- NO headings.
- NO explanation.
- NO natural language.
- DO NOT prefix with "Here is the JSON" or any similar sentence.

Input topics:
{topics_block}

Output format (strictly required):

[
  {{
    "label": "Cluster Label Here",
    "keywords": ["keyword1", "keyword2", ..., "keywordN"]
  }},
  ...
]
""")

# === Aggregate per cluster ===
parser = JSONThinkStripParser()
aggregated_all = []

for cluster_id, topics in tqdm(grouped_topics.items(), desc="🔄 Aggregating topic clusters"):
    try:
        topics_block = "\n".join([
            f"- Label: {t['label']}\n  Keywords: {', '.join(t['keywords'])}"
            for t in topics
        ])

        prompt_text = aggregation_prompt.format(topics_block=topics_block)
        raw = llm.invoke(prompt_text)
        response = raw.content.strip()

        parsed = parser.parse(response)

        # Optional: skip if no reduction
        if len(parsed) > len(topics):
            print(f"⚠️ Cluster {cluster_id} failed to reduce: {len(parsed)} ≥ {len(topics)} — Alert.")
            # continue

        aggregated_all.extend(parsed)

    except Exception as e:
        print(f"\n❌ Error in cluster {cluster_id}: {e}")
        print("⚠️ Raw LLM response:\n", response)
        with open(f"{OUTPUT_DIR}/error_cluster_{cluster_id}.txt", "w") as fout:
            fout.write(f"Prompt:\n{prompt_text}\n\nRaw Response:\n{response}")
        continue

# === Save output ===
output_path = os.path.join(OUTPUT_DIR, "aggregated_topics_llm.json")
with open(output_path, "w") as f:
    json.dump(aggregated_all, f, indent=2)

print(f"\n✅ Aggregated {len(grouped_topics)} clusters into {len(aggregated_all)} topics.")
