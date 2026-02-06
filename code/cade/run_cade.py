import os
import json
import torch
import clip
import pandas as pd
from tqdm import tqdm
from PIL import Image

# --------------------------
# Step 0: Load SPO & Hierarchy
# --------------------------
def load_spo_and_hierarchy(spo_path, hierarchy_path):
    with open(spo_path, 'r') as f:
        spo_data = json.load(f)
    with open(hierarchy_path, 'r') as f:
        hierarchy_data = json.load(f)
    return spo_data, hierarchy_data

def extract_concepts_from_spo(spo_data):
    subjects = [triple['subject'] for triple in spo_data]
    objects = [triple['object'] for triple in spo_data]
    concepts = sorted(set(subjects + objects))
    return [c.lower().replace(' ', '_') for c in concepts]

# --------------------------
# Step 1: Human Annotation Distribution
# --------------------------
def compute_annotation_distribution(annotation_csv, concept_labels):
    df = pd.read_csv(annotation_csv)
    distribution = {}
    for label in concept_labels:
        if label in df.columns:
            positive = int((df[label] == 1).sum())
            total = len(df)
            freq = float(positive) / total
            distribution[label] = {'count': positive, 'total': total, 'freq': freq}
    return distribution

# --------------------------
# Step 2: CLIP Oracle Evaluation
# --------------------------
def run_clip_inference(image_dir, concept_labels, model, preprocess, device):
    results = {label: [] for label in concept_labels}
    image_files = [f for f in os.listdir(image_dir) if f.endswith('.jpg') or f.endswith('.png')]

    with torch.no_grad():
        for img_file in tqdm(image_files, desc="CLIP inference"):
            try:
                img_path = os.path.join(image_dir, img_file)
                image = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
                for label in concept_labels:
                    prompt = f"a person with {label.replace('_', ' ')}"
                    text = clip.tokenize([prompt]).to(device)
                    img_feat = model.encode_image(image)
                    txt_feat = model.encode_text(text)
                    sim = torch.cosine_similarity(img_feat, txt_feat).item()
                    results[label].append((img_file, sim))
            except Exception as e:
                print(f"Error: {img_file}: {e}")
    return results

# --------------------------
# Step 3: Compute σ_D(c)
# --------------------------
def compute_sigma_scores(annotation_dist, clip_scores, threshold=0.3):
    sigma = {}
    for concept, data in annotation_dist.items():
        matches = sum(1 for _, score in clip_scores.get(concept, []) if score > threshold)
        total = matches + (data['total'] - data['count'])
        sigma[concept] = matches / total if total > 0 else 0.0
    return sigma

# --------------------------
# Step 4: Compute Σ_D
# --------------------------
def compute_dataset_score(sigma_scores, weights=None):
    if weights is None:
        weights = {c: 1.0 for c in sigma_scores}
    total_score = sum(weights[c] * sigma_scores[c] for c in sigma_scores)
    norm = sum(weights[c] for c in sigma_scores)
    return total_score / norm if norm > 0 else 0.0

# --------------------------
# Main Run Function
# --------------------------
def run_cade(spo_path, hierarchy_path, annotation_csv, image_dir):
    # Load semantic references
    spo, hierarchy = load_spo_and_hierarchy(spo_path, hierarchy_path)
    concepts = extract_concepts_from_spo(spo)

    # Human annotation stats
    annotation_dist = compute_annotation_distribution(annotation_csv, concepts)

    # Load CLIP
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)

    # CLIP inference
    clip_scores = run_clip_inference(image_dir, concepts, model, preprocess, device)

    # Semantic coverage
    sigma_scores = compute_sigma_scores(annotation_dist, clip_scores)
    dataset_score = compute_dataset_score(sigma_scores)

    # Report
    print("\nPer-Concept Coverage (σ_D):")
    for c, s in sorted(sigma_scores.items(), key=lambda x: -x[1]):
        print(f"{c:25s}: {s:.3f}")

    print(f"\nOverall Dataset Adequacy Score (Σ_D): {dataset_score:.3f}")
    return sigma_scores, dataset_score

# Example usage:
# run_cade("reais_spo.json", "reais_hierarchy.json", "msp60k_annotations.csv", "msp60k_images/")
