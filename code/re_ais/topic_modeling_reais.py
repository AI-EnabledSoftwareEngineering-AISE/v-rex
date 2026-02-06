# === Required Libraries ===
from bertopic import BERTopic
from collections import defaultdict
import statistics
import pandas as pd
from bertopic.representation import KeyBERTInspired, MaximalMarginalRelevance, TextGeneration
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction import text as sklearn_text
from nltk.corpus import stopwords
import nltk
nltk.download("stopwords")
from umap import UMAP
from hdbscan import HDBSCAN
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sklearn.cluster import KMeans
from collections import defaultdict, Counter
from tqdm import tqdm
import json, random, os
import re
from sklearn.metrics.pairwise import cosine_similarity
import hashlib
import numpy as np
from sklearn.metrics.pairwise import cosine_distances


# === Paths ===
OUTPUT_DIR = "/ssd/hamed/wikipedia/"
DOC_PATH = f"{OUTPUT_DIR}retrieved_context_docs.json"

# === Stopwords ===
stop_words = list(set(stopwords.words("english")).union(sklearn_text.ENGLISH_STOP_WORDS))
vectorizer_model = CountVectorizer(
    stop_words=stop_words,
    ngram_range=(1, 2),
    max_df=0.95,
    min_df=2
)

def mmr_sample(docs, embeddings, k=5, lambda_param=0.5):
    """
    Select k documents using Maximal Marginal Relevance (MMR):
    Balances relevance to the topic and diversity among selected docs.

    Args:
        docs: list of document texts
        embeddings: list of embedding vectors (same order as docs)
        k: number of samples to select
        lambda_param: float, controls trade-off (0 = max diversity, 1 = max relevance)

    Returns:
        List of k selected documents
    """
    if k >= len(docs):
        return docs

    # Compute centroid (query vector) of all docs
    query_vec = np.mean(embeddings, axis=0, keepdims=True)
    
    similarities = cosine_similarity(embeddings, query_vec).flatten()
    selected = [int(np.argmax(similarities))]
    candidates = list(range(1, len(docs)))

    for _ in range(1, k):
        scores = []
        for i in candidates:
            relevance = cosine_similarity([embeddings[i]], query_vec)[0][0]
            redundancy = max(cosine_similarity([embeddings[i]], [embeddings[j]])[0][0] for j in selected)
            score = lambda_param * relevance - (1 - lambda_param) * redundancy
            scores.append(score)
        next_idx = candidates[scores.index(max(scores))]
        selected.append(next_idx)
        candidates.remove(next_idx)

    return [docs[i] for i in selected]

def compute_topic_diversity(topic_docs_map, embedding_model, output_path=None):
    """
    Compute average pairwise cosine distance (diversity) for documents within each topic.

    Args:
        topic_docs_map: dict of topic_id -> list of documents
        embedding_model: SentenceTransformer or compatible model
        output_path: if provided, save the diversity scores as CSV

    Returns:
        pandas.DataFrame of topic_id, num_docs, diversity_score
    """
    diversity_stats = []
    for topic_id, docs_in_topic in tqdm(topic_docs_map.items(), desc="📐 Computing Topic Diversity"):
        if len(docs_in_topic) < 2:
            continue  # Skip topics with only one doc

        try:
            topic_embeddings = embedding_model.encode(docs_in_topic, show_progress_bar=False)
            pairwise_dist = cosine_distances(topic_embeddings)
            upper_vals = pairwise_dist[np.triu_indices(len(docs_in_topic), k=1)]
            diversity_score = np.mean(upper_vals)

            diversity_stats.append({
                "topic_id": topic_id,
                "num_docs": len(docs_in_topic),
                "diversity_score": round(diversity_score, 4)
            })
        except Exception as e:
            diversity_stats.append({
                "topic_id": topic_id,
                "num_docs": len(docs_in_topic),
                "diversity_score": None,
                "error": str(e)
            })

    df_diversity = pd.DataFrame(diversity_stats)

    if output_path:
        df_diversity.to_csv(output_path, index=False)

    return df_diversity

# === Load Docs ===
with open(DOC_PATH, "r") as f:
    retrieved_docs = json.load(f)
docs = list(set([entry["doc_text"] for entry in retrieved_docs]))
random.shuffle(docs)

# === Embeddings ===
embedding_model = SentenceTransformer("BAAI/bge-small-en")
embeddings = embedding_model.encode(docs, show_progress_bar=True)
# === Load LLaMA2 ===
model_id = "meta-llama/Llama-2-7b-chat-hf"
bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype="bfloat16")
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb_config, device_map="auto")
model.eval()
generator = pipeline("text-generation", model=model, tokenizer=tokenizer,
                     temperature=0.1, max_new_tokens=500, repetition_penalty=1.1)

# === Optional: LLM-Based Affinity Clustering ===
def affinity_prompt(d1, d2):
    return f"""
<s>[INST] <<SYS>>
You are an expert in semantics and clustering for safety-critical pedestrian systems.
Assess whether these texts belong to the same topic.
<</SYS>>

Text 1: {d1}
Text 2: {d2}

Reply with one word: "yes" or "no"
[/INST]
"""
def build_llm_affinity_matrix(documents, sample_size=200):
    affinity = defaultdict(dict)
    indices = list(range(len(documents)))
    random.shuffle(indices)
    for i in tqdm(indices[:sample_size], desc="🔗 Affinity Matrix"):
        for j in random.sample(indices, 10):
            if i == j or j in affinity[i]:
                continue
            prompt = affinity_prompt(documents[i], documents[j])
            try:
                resp = generator(prompt)[0]["generated_text"]
                answer = resp.split("[/INST]")[-1].strip().lower()
                score = 1.0 if "yes" in answer else 0.0
            except:
                score = 0.0
            affinity[i][j] = score
            affinity[j][i] = score
    return affinity

def affinity_clustering(affinity_matrix, threshold=0.7):
    clusters, visited = [], set()
    for doc_id, neighbors in affinity_matrix.items():
        if doc_id in visited:
            continue
        cluster = {doc_id}
        for nid, score in neighbors.items():
            if score >= threshold:
                cluster.add(nid)
        visited.update(cluster)
        clusters.append(cluster)
    return clusters

# === Optional: Build Affinity Matrix Instead of HDBSCAN ===
aff_matrix = build_llm_affinity_matrix(docs, sample_size=50)
aff_clusters = affinity_clustering(aff_matrix, threshold=0.7)

# Generate topic hints based on affinity clusters
topic_hints = [None] * len(docs)
for cluster_id, cluster in enumerate(aff_clusters):
    for doc_idx in cluster:
        topic_hints[doc_idx] = cluster_id

# === Fix: Fill missing topic_hints (unclustered docs) with a default id
if any(h is None for h in topic_hints):
    print("⚠️ Filling in unassigned topic hints...")
    max_id = max([h for h in topic_hints if h is not None], default=0)
    topic_hints = [h if h is not None else max_id + 1 for h in topic_hints]

# === Final check
assert all(h is not None for h in topic_hints), "❌ Still has None values in topic_hints"
assert not any(pd.isnull(h) for h in topic_hints), "❌ Found NaN in topic_hints"
assert len(topic_hints) == len(docs), "❌ topic_hints and docs must have the same length"

# === UMAP + HDBSCAN ===
# umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine', random_state=42)
# hdbscan_model = HDBSCAN(min_cluster_size=25, metric='euclidean', cluster_selection_method='eom', prediction_data=True)

# === LLM Prompt Setup ===
system_prompt = """
<s>[INST] <<SYS>>
You are a helpful, respectful and honest assistant for labeling topics.
<</SYS>>
"""
example_prompt = """
I have a topic that contains the following documents:
- Pedestrians often face danger at unmarked intersections during heavy traffic hours.
- Elderly individuals using walkers have difficulty crossing wide streets at night.
- Urban planners emphasize protected crosswalks for mobility-impaired pedestrians.

The topic is described by the following keywords: 'pedestrian, crosswalk, traffic, elderly, walker, urban, safety'.

Based on the information about the topic above, please create a short label of this topic. Make sure you to only return the label and nothing more.

[/INST] Vulnerable Pedestrians in Urban Traffic
"""
main_prompt = """
[INST]
I have a topic that contains the following documents:
[DOCUMENTS]

The topic is described by the following keywords: '[KEYWORDS]'.

Based on the information about the topic above, please create a short label of this topic. Make sure you to only return the label and nothing more.
[/INST]
"""
llm_prompt_template = system_prompt + example_prompt + main_prompt



# === Topic Representation ===
representation_model = {
    "KeyBERT": KeyBERTInspired(),
    "Llama2": TextGeneration(generator, prompt=llm_prompt_template),
    "MMR": MaximalMarginalRelevance(diversity=0.3),
}

# === Fit BERTopic ===
topic_model = BERTopic(
    embedding_model=embedding_model,
    # umap_model=umap_model,
    # hdbscan_model=hdbscan_model,
    representation_model=representation_model,
    vectorizer_model=vectorizer_model,
    top_n_words=10,
    verbose=True
)
topics, probs = topic_model.fit_transform(docs, embeddings, y=topic_hints)


# === Collect topic keywords and docs ===
topic_info = topic_model.get_topic_info()
topic_keywords = topic_model.get_topics(full=True)["Llama2"]
topic_docs_map = defaultdict(list)
for idx, topic_id in enumerate(topics):
    topic_docs_map[topic_id].append(docs[idx])



# === LLM Evaluation Prompt ===
def build_eval_prompt(keywords, examples):
    return f"""
<s>[INST] <<SYS>>
You are an expert in topic modeling and safety engineering.

Your task:
1. Evaluate the semantic coherence and domain relevance of this topic.
2. Choose an action: "keep", "split", or "merge".
3. Return only a valid JSON object — nothing else. Do not explain, do not write prose, do not wrap in Markdown.

<</SYS>>

Topic keywords: {', '.join(keywords)}
Examples:
- {examples[0]}
- {examples[1]}
- {examples[2]}

Only return:
{{
  "coherence_score": 1-5,
  "relevance_score": 1-5,
  "action": "keep" | "split" | "merge",
  "comment": "short explanation"
}}
[/INST]
""".strip()

# === Run Evaluation ===
llm_evaluations = {}
for topic_id, keywords in tqdm(topic_keywords.items(), desc="🔍 Running LLM Evaluation"):
    if len(keywords) < 3:
        continue

    terms = [kw for kw, _ in keywords[:7]]
    docs_in_topic = topic_docs_map[topic_id]
    doc_embeds = embedding_model.encode(docs_in_topic)

    n_docs = min(max(3, len(docs_in_topic) // 10), 10)
    sampled_docs = mmr_sample(docs_in_topic, doc_embeds, k=n_docs, lambda_param=0.5)

    prompt = build_eval_prompt(terms, sampled_docs)

    try:
        response = generator(prompt)[0]["generated_text"]
        output = response.split("[/INST]")[-1].replace("<s>", "").replace("</s>", "").strip()

        # === Robust JSON Parsing or Fallback ===
        try:
            # Try to extract valid JSON block
            json_match = re.search(r"\{.*\}", output, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group(0))
            else:
                raise ValueError("No JSON found")

        except Exception:
            # Fallback: extract from verbose prose using regex
            coherence_match = re.search(r"coherence score[:\s]*(\d)", output, re.IGNORECASE)
            relevance_match = re.search(r"relevance score[:\s]*(\d)", output, re.IGNORECASE)
            action_match = re.search(r"action[:\s]*(keep|split|merge)", output, re.IGNORECASE)
            comment_match = re.search(r"comment[:\s]*(.*)", output, re.IGNORECASE)

            if coherence_match and relevance_match and action_match:
                parsed = {
                    "coherence_score": int(coherence_match.group(1)),
                    "relevance_score": int(relevance_match.group(1)),
                    "action": action_match.group(1).lower(),
                    "comment": comment_match.group(1).strip() if comment_match else ""
                }
            else:
                parsed = {"error": "Unable to parse evaluation response."}

        # Save parsed output
        llm_evaluations[topic_id] = {
            "keywords": terms,
            "llm_eval": parsed
        }

    except Exception as e:
        llm_evaluations[topic_id] = {
            "keywords": terms,
            "llm_eval": {"error": str(e)}
        }

def run_internal_eval(llm_evaluations, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    scores = []
    num_valid = 0
    with open(os.path.join(save_dir, "llm_eval_log.jsonl"), "w") as f_out:
        for topic_id, content in llm_evaluations.items():
            eval_result = content.get("llm_eval", {})
            record = {
                "topic_id": topic_id,
                "keywords": content.get("keywords", []),
                "eval": eval_result
            }
            f_out.write(json.dumps(record) + "\n")

            if (
                isinstance(eval_result, dict)
                and isinstance(eval_result.get("coherence_score"), (int, float))
                and isinstance(eval_result.get("relevance_score"), (int, float))
            ):
                scores.append({
                    "topic": topic_id,
                    "coherence": float(eval_result["coherence_score"]),
                    "relevance": float(eval_result["relevance_score"]),
                    "action": eval_result.get("action", "unknown"),
                    "comment": eval_result.get("comment", "")
                })
                num_valid += 1

    if scores:
        df_scores = pd.DataFrame(scores)
        df_scores.to_csv(os.path.join(save_dir, "llm_cluster_scores.csv"), index=False)

        summary = {
            "mean_coherence": round(statistics.mean(df_scores["coherence"]), 2),
            "mean_relevance": round(statistics.mean(df_scores["relevance"]), 2),
            "std_coherence": round(statistics.stdev(df_scores["coherence"]), 2),
            "std_relevance": round(statistics.stdev(df_scores["relevance"]), 2),
            "num_topics": len(df_scores),
            "num_keep": (df_scores["action"] == "keep").sum(),
            "num_split": (df_scores["action"] == "split").sum(),
            "num_merge": (df_scores["action"] == "merge").sum()
        }
    else:
        summary = {"error": "no valid topic evaluations"}

    with open(os.path.join(save_dir, "llm_eval_summary.txt"), "w") as f:
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")

    print(f"📊 Internal evaluation complete. Valid topics: {num_valid}. Summary:", summary)


# === Run Internal Evaluation ===
run_internal_eval(llm_evaluations, save_dir=f"{OUTPUT_DIR}/eval_internal")

# === Apply Refinement Safely with Topic Hints ===
topic_hints = [None] * len(docs)
doc_to_index = {doc: i for i, doc in enumerate(docs)}

hint_counter = 0
hint_mapping = {}

for topic_id, result in llm_evaluations.items():
    action = result["llm_eval"].get("action", "keep")
    docs_in_topic = topic_docs_map[topic_id]

    if action == "keep":
        if topic_id not in hint_mapping:
            hint_mapping[topic_id] = hint_counter
            hint_counter += 1
        for doc in docs_in_topic:
            idx = doc_to_index.get(doc)
            if idx is not None:
                topic_hints[idx] = hint_mapping[topic_id]

    elif action == "split":
        sub_embeds = embedding_model.encode(docs_in_topic)
        km = KMeans(n_clusters=2, random_state=42).fit(sub_embeds)
        for i, doc in enumerate(docs_in_topic):
            cluster_label = f"{topic_id}_s{km.labels_[i]}"
            if cluster_label not in hint_mapping:
                hint_mapping[cluster_label] = hint_counter
                hint_counter += 1
            idx = doc_to_index.get(doc)
            if idx is not None:
                topic_hints[idx] = hint_mapping[cluster_label]

    elif action == "merge":
        import hashlib
        # Step 1: Create a stable hash from sorted keywords to group similar merge clusters
        keywords = result.get("keywords", [])
        merge_key = ",".join(sorted(keywords)) if keywords else str(topic_id)

        # Step 2: Hash the key and take the first 8 hex digits
        merge_hash = hashlib.md5(merge_key.encode("utf-8")).hexdigest()[:8]
        merged_label = f"merge_{merge_hash}"

        # Step 3: Map to a unique numeric ID
        if merged_label not in hint_mapping:
            hint_mapping[merged_label] = hint_counter
            hint_counter += 1

        # Step 4: Assign numeric topic hint to all docs in the merged group
        for doc in docs_in_topic:
            idx = doc_to_index.get(doc)
            if idx is not None:
                topic_hints[idx] = hint_mapping[merged_label]





# === Check for missing assignments
num_missing = topic_hints.count(None)
if num_missing > 0:
    print(f"⚠️ WARNING: {num_missing} documents have no assigned topic hint!")
else:
    print("✅ All documents have valid topic hints.")


# Replace None with an int
if any(h is None for h in topic_hints):
    print("⚠️ Replacing None in topic_hints...")
    max_id = max([h for h in topic_hints if h is not None])
    topic_hints = [h if h is not None else max_id + 1 for h in topic_hints]

# Replace any np.nan with int
topic_hints = [int(h) if not pd.isnull(h) else max(topic_hints) + 1 for h in topic_hints]

# Confirm length matches docs
assert len(topic_hints) == len(docs), "Length of topic_hints must match docs"
assert all(isinstance(h, int) for h in topic_hints), "All topic_hints must be int"

# === Final TopicModel using labels ===
llm_prompt = "<s>[INST] Return a short label for the topic described below. Only return the label. [/INST]"
representation_model_1 = None
topic_model = BERTopic(
    embedding_model=embedding_model,
    vectorizer_model=vectorizer_model,
    representation_model=representation_model_1,
    top_n_words=10,
    verbose=True
)
topics, probs = topic_model.fit_transform(docs, embeddings, y=topic_hints)

# Collect topics and their representative docs
topic_docs_map = defaultdict(list)
for idx, topic_id in enumerate(topics):
    topic_docs_map[topic_id].append(docs[idx])

diversity_df = compute_topic_diversity(
    topic_docs_map,
    embedding_model=embedding_model,
    output_path=os.path.join(OUTPUT_DIR, "topic_diversity_scores.csv")
)

# Optional: Print summary
if not diversity_df["diversity_score"].isnull().all():
    print("📊 Topic Diversity Summary:")
    print("Mean:", round(diversity_df["diversity_score"].mean(), 4))
    print("Std:", round(diversity_df["diversity_score"].std(), 4))
else:
    print("⚠️ No valid diversity scores computed.")

topics_dict = topic_model.get_topics()

def build_llm_label_prompt(keywords, docs):
    top_k = ", ".join(keywords[:7])
    doc_sample = "\n".join([f"- {d}" for d in docs[:3]])
    return f"""
<s>[INST] <<SYS>>
You are a helpful assistant that summarizes topics.
<</SYS>>
I have a topic with the following documents:
{doc_sample}

The topic is described by the keywords: '{top_k}'.

Please generate a short, descriptive label for this topic.
Only return the label — nothing else.
[/INST]
""".strip()

llm_labels = {}
for topic_id, keywords in tqdm(topics_dict.items(), desc="🔍 Generating LLM Labels"):
    if len(keywords) < 3:
        continue
    terms = [kw for kw, _ in keywords[:7]]
    sample_docs = topic_docs_map[topic_id][:3]
    prompt = build_llm_label_prompt(terms, sample_docs)
    try:
        response = generator(prompt)[0]["generated_text"]
        label = response.split("[/INST]")[-1].replace("<s>", "").replace("</s>", "").strip()
        llm_labels[topic_id] = label
    except Exception as e:
        llm_labels[topic_id] = f"LLM_Error_{topic_id}: {str(e)}"

# Inject labels into topic_info
topic_info = topic_model.get_topic_info()
topic_info["Llama2_Label"] = topic_info["Topic"].apply(lambda t: llm_labels.get(t, "N/A"))


topic_model.embedding_model = None
topic_model.representation_model = None
# === Save Everything ===
topic_model.save(f"{OUTPUT_DIR}bertopic_llm_refined", save_embedding_model=False)
# topic_model.get_topic_info().to_csv(f"{OUTPUT_DIR}llm_refined_summary.csv", index=False)
topic_info.to_csv(f"{OUTPUT_DIR}llm_refined_summary.csv", index=False)
print("✅ All topic modeling steps complete.")

doc_topic_df = pd.DataFrame({
    "doc_text": docs,
    "topic_id": topics,
    "topic_label": [llm_labels.get(tid, "N/A") for tid in topics]
})

# Save to CSV (optional)
doc_topic_df.to_csv(f"{OUTPUT_DIR}document_topic_assignments.csv", index=False)