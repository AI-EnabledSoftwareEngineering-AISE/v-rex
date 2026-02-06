import json
import pickle
import numpy as np
from collections import defaultdict, Counter
import re
from tqdm import tqdm
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns

def load_clip_query_terms(json_path):
    """Load CLIP query terms from JSON file"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Extract all query terms and their labels
    clip_data = {}
    all_terms = []
    
    for item in data:
        label = item['label']
        terms = item['query_terms']
        clip_data[label] = terms
        all_terms.extend(terms)
    
    return clip_data, all_terms

def load_msp60k_data(base_path):
    """Load MSP60K dataset information"""
    # Load the dataset pickle files
    dataset_files = [
        f"{base_path}/dataset_random.pkl",
        f"{base_path}/dataset_ms_split_1.pkl", 
        f"{base_path}/dataset_ms_split_2.pkl"
    ]
    
    datasets = {}
    for file_path in dataset_files:
        try:
            with open(file_path, 'rb') as f:
                dataset = pickle.load(f)
                datasets[file_path.split('/')[-1]] = dataset
        except Exception as e:
            print(f"Could not load {file_path}: {e}")
    
    return datasets

def analyze_msp60k_attributes(datasets):
    """Analyze the attributes available in MSP60K"""
    if not datasets:
        return {}
    
    # Get attributes from the first available dataset
    first_dataset = list(datasets.values())[0]
    attributes = first_dataset.attributes
    
    # Analyze attribute coverage
    attr_analysis = {}
    for dataset_name, dataset in datasets.items():
        if hasattr(dataset, 'label') and hasattr(dataset, 'partition'):
            # Calculate positive samples for each attribute
            train_labels = dataset.label[dataset.partition.trainval] if hasattr(dataset.partition, 'trainval') else dataset.label[dataset.partition.train]
            positive_counts = np.sum(train_labels, axis=0)
            total_samples = len(train_labels)
            
            attr_analysis[dataset_name] = {
                'attributes': attributes,
                'positive_counts': positive_counts,
                'total_samples': total_samples,
                'coverage_percentage': (positive_counts / total_samples) * 100
            }
    
    return attr_analysis

def semantic_similarity_analysis(clip_terms, msp_attributes):
    """Analyze semantic similarity between CLIP terms and MSP attributes"""
    
    # Create a combined vocabulary
    all_texts = clip_terms + msp_attributes
    
    # Create TF-IDF vectors
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words='english',
        ngram_range=(1, 2),
        max_features=1000
    )
    
    tfidf_matrix = vectorizer.fit_transform(all_texts)
    
    # Split back into CLIP and MSP vectors
    clip_vectors = tfidf_matrix[:len(clip_terms)]
    msp_vectors = tfidf_matrix[len(clip_terms):]
    
    # Calculate similarity matrix
    similarity_matrix = cosine_similarity(clip_vectors, msp_vectors)
    
    # Find best matches for each CLIP term
    matches = []
    for i, clip_term in enumerate(clip_terms):
        similarities = similarity_matrix[i]
        best_match_idx = np.argmax(similarities)
        best_match_score = similarities[best_match_idx]
        best_match_attr = msp_attributes[best_match_idx]
        
        matches.append({
            'clip_term': clip_term,
            'best_match_attr': best_match_attr,
            'similarity_score': best_match_score
        })
    
    return matches

def keyword_matching_analysis(clip_terms, msp_attributes):
    """Simple keyword matching analysis"""
    matches = []
    
    for clip_term in clip_terms:
        # Normalize terms for comparison
        clip_normalized = re.sub(r'[^\w\s]', '', clip_term.lower())
        clip_words = set(clip_normalized.split())
        
        best_match = None
        best_score = 0
        
        for attr in msp_attributes:
            attr_normalized = re.sub(r'[^\w\s]', '', attr.lower())
            attr_words = set(attr_normalized.split())
            
            # Calculate word overlap
            intersection = clip_words.intersection(attr_words)
            union = clip_words.union(attr_words)
            
            if union:
                jaccard_similarity = len(intersection) / len(union)
                if jaccard_similarity > best_score:
                    best_score = jaccard_similarity
                    best_match = attr
        
        matches.append({
            'clip_term': clip_term,
            'best_match_attr': best_match,
            'jaccard_score': best_score,
            'matching_words': list(clip_words.intersection(set(best_match.lower().split()))) if best_match else []
        })
    
    return matches

def generate_comprehensive_report(clip_data, msp_datasets, output_path="clip_msp60k_comparison_report.txt"):
    """Generate a comprehensive comparison report"""
    
    # Load CLIP data
    clip_labels, all_clip_terms = load_clip_query_terms("data/wikipedia/wikipedia/clip_query_terms_per_label_refined.json")
    
    # Load MSP60K data
    msp_datasets = load_msp60k_data("data/dataset/MSP60k")
    
    # Analyze MSP60K attributes
    attr_analysis = analyze_msp60k_attributes(msp_datasets)
    
    # Get MSP attributes
    msp_attributes = []
    if attr_analysis:
        msp_attributes = list(attr_analysis.values())[0]['attributes']
    
    # Perform similarity analysis
    semantic_matches = semantic_similarity_analysis(all_clip_terms, msp_attributes)
    keyword_matches = keyword_matching_analysis(all_clip_terms, msp_attributes)
    
    # Generate report
    with open(output_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("CLIP QUERY TERMS vs MSP60K DATASET COMPARISON REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        # Summary statistics
        f.write("SUMMARY STATISTICS:\n")
        f.write("-" * 40 + "\n")
        f.write(f"Total CLIP labels: {len(clip_labels)}\n")
        f.write(f"Total CLIP query terms: {len(all_clip_terms)}\n")
        f.write(f"Total MSP60K attributes: {len(msp_attributes)}\n")
        f.write(f"Available MSP60K datasets: {len(msp_datasets)}\n\n")
        
        # CLIP labels overview
        f.write("CLIP LABELS OVERVIEW:\n")
        f.write("-" * 40 + "\n")
        for label, terms in clip_labels.items():
            f.write(f"{label}: {len(terms)} terms\n")
        f.write("\n")
        
        # MSP60K attributes overview
        f.write("MSP60K ATTRIBUTES:\n")
        f.write("-" * 40 + "\n")
        for i, attr in enumerate(msp_attributes):
            f.write(f"{i+1:2d}. {attr}\n")
        f.write("\n")
        
        # Coverage analysis
        f.write("COVERAGE ANALYSIS:\n")
        f.write("-" * 40 + "\n")
        
        # High similarity matches (semantic)
        high_semantic_matches = [m for m in semantic_matches if m['similarity_score'] > 0.3]
        f.write(f"High semantic similarity matches (>0.3): {len(high_semantic_matches)}\n")
        
        # High similarity matches (keyword)
        high_keyword_matches = [m for m in keyword_matches if m['jaccard_score'] > 0.3]
        f.write(f"High keyword similarity matches (>0.3): {len(high_keyword_matches)}\n")
        
        # Combined high-quality matches
        high_quality_matches = []
        for sem_match, key_match in zip(semantic_matches, keyword_matches):
            if sem_match['similarity_score'] > 0.3 or key_match['jaccard_score'] > 0.3:
                high_quality_matches.append({
                    'clip_term': sem_match['clip_term'],
                    'semantic_match': sem_match['best_match_attr'],
                    'semantic_score': sem_match['similarity_score'],
                    'keyword_match': key_match['best_match_attr'],
                    'keyword_score': key_match['jaccard_score']
                })
        
        f.write(f"Total high-quality matches: {len(high_quality_matches)}\n")
        f.write(f"Coverage percentage: {(len(high_quality_matches)/len(all_clip_terms)*100):.1f}%\n\n")
        
        # Detailed matches
        f.write("DETAILED HIGH-QUALITY MATCHES:\n")
        f.write("-" * 40 + "\n")
        for match in sorted(high_quality_matches, key=lambda x: max(x['semantic_score'], x['keyword_score']), reverse=True):
            f.write(f"CLIP Term: {match['clip_term']}\n")
            f.write(f"  Semantic Match: {match['semantic_match']} (score: {match['semantic_score']:.3f})\n")
            f.write(f"  Keyword Match: {match['keyword_match']} (score: {match['keyword_score']:.3f})\n")
            f.write("\n")
        
        # Topic coverage by CLIP label
        f.write("TOPIC COVERAGE BY CLIP LABEL:\n")
        f.write("-" * 40 + "\n")
        for label, terms in clip_labels.items():
            label_matches = [m for m in high_quality_matches if m['clip_term'] in terms]
            coverage_pct = (len(label_matches) / len(terms)) * 100 if terms else 0
            f.write(f"{label}: {len(label_matches)}/{len(terms)} terms covered ({coverage_pct:.1f}%)\n")
        
        # MSP60K dataset statistics
        f.write("\nMSP60K DATASET STATISTICS:\n")
        f.write("-" * 40 + "\n")
        for dataset_name, analysis in attr_analysis.items():
            f.write(f"\n{dataset_name}:\n")
            f.write(f"  Total samples: {analysis['total_samples']}\n")
            f.write(f"  Attributes with >1% coverage: {np.sum(analysis['coverage_percentage'] > 1)}\n")
            f.write(f"  Average coverage: {np.mean(analysis['coverage_percentage']):.2f}%\n")
    
    print(f"Report generated: {output_path}")
    return high_quality_matches, attr_analysis

def create_visualization_report(clip_data, msp_datasets, output_dir="comparison_plots"):
    """Create visualizations for the comparison"""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    clip_labels, all_clip_terms = load_clip_query_terms("data/wikipedia/wikipedia/clip_query_terms_per_label_refined.json")
    msp_datasets = load_msp60k_data("data/dataset/MSP60k")
    attr_analysis = analyze_msp60k_attributes(msp_datasets)
    
    if not attr_analysis:
        print("No MSP60K data available for visualization")
        return
    
    # Get MSP attributes
    msp_attributes = list(attr_analysis.values())[0]['attributes']
    
    # Perform analysis
    semantic_matches = semantic_similarity_analysis(all_clip_terms, msp_attributes)
    keyword_matches = keyword_matching_analysis(all_clip_terms, msp_attributes)
    
    # Create visualizations
    plt.figure(figsize=(15, 10))
    
    # 1. Similarity score distribution
    plt.subplot(2, 3, 1)
    semantic_scores = [m['similarity_score'] for m in semantic_matches]
    plt.hist(semantic_scores, bins=20, alpha=0.7, label='Semantic')
    keyword_scores = [m['jaccard_score'] for m in keyword_matches]
    plt.hist(keyword_scores, bins=20, alpha=0.7, label='Keyword')
    plt.xlabel('Similarity Score')
    plt.ylabel('Frequency')
    plt.title('Similarity Score Distribution')
    plt.legend()
    
    # 2. Coverage by CLIP label
    plt.subplot(2, 3, 2)
    label_coverage = []
    label_names = []
    for label, terms in clip_labels.items():
        label_matches = [m for m in semantic_matches if m['clip_term'] in terms and m['similarity_score'] > 0.3]
        coverage = len(label_matches) / len(terms) * 100 if terms else 0
        label_coverage.append(coverage)
        label_names.append(label[:20] + '...' if len(label) > 20 else label)
    
    plt.barh(range(len(label_coverage)), label_coverage)
    plt.yticks(range(len(label_names)), label_names)
    plt.xlabel('Coverage (%)')
    plt.title('Coverage by CLIP Label')
    
    # 3. MSP60K attribute coverage
    plt.subplot(2, 3, 3)
    if attr_analysis:
        first_dataset = list(attr_analysis.values())[0]
        coverage = first_dataset['coverage_percentage']
        plt.bar(range(len(coverage)), coverage)
        plt.xlabel('Attribute Index')
        plt.ylabel('Coverage (%)')
        plt.title('MSP60K Attribute Coverage')
    
    # 4. Top matching terms
    plt.subplot(2, 3, 4)
    top_matches = sorted(semantic_matches, key=lambda x: x['similarity_score'], reverse=True)[:10]
    terms = [m['clip_term'][:15] + '...' if len(m['clip_term']) > 15 else m['clip_term'] for m in top_matches]
    scores = [m['similarity_score'] for m in top_matches]
    plt.barh(range(len(scores)), scores)
    plt.yticks(range(len(terms)), terms)
    plt.xlabel('Semantic Similarity Score')
    plt.title('Top 10 Semantic Matches')
    
    # 5. Dataset comparison
    plt.subplot(2, 3, 5)
    if len(attr_analysis) > 1:
        dataset_names = list(attr_analysis.keys())
        avg_coverage = [np.mean(analysis['coverage_percentage']) for analysis in attr_analysis.values()]
        plt.bar(range(len(avg_coverage)), avg_coverage)
        plt.xticks(range(len(dataset_names)), [name.split('_')[-1].split('.')[0] for name in dataset_names])
        plt.ylabel('Average Coverage (%)')
        plt.title('Average Coverage by Dataset')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/comparison_analysis.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Visualizations saved to: {output_dir}")

if __name__ == "__main__":
    # Generate comprehensive report
    high_quality_matches, attr_analysis = generate_comprehensive_report(
        "data/wikipedia/wikipedia/clip_query_terms_per_label_refined.json",
        "data/dataset/MSP60k"
    )
    
    # Create visualizations
    create_visualization_report(
        "data/wikipedia/wikipedia/clip_query_terms_per_label_refined.json",
        "data/dataset/MSP60k"
    )
    
    print("Analysis complete!") 