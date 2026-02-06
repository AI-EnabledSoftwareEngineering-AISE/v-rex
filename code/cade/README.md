# CADE: Conceptual Alignment and Dataset Evaluation

CADE evaluates whether datasets adequately reflect semantic expectations defined by RE-AIS.

## Core Functions

1. **Define(c) → F_c**: Compiles semantic profile for each concept
2. **Interpret(D) → F_d**: Extracts dataset-side signals
3. **Evaluate(F_d, F_c) → R**: Computes coverage metrics and alignment gaps

## Metrics

- **σ_D(c)**: Per-concept semantic coverage ratio
- **Σ_D**: Dataset adequacy score (weighted aggregation)

## Files

- `run_cade.py`: Main CADE pipeline implementation
- `clip_query_terms_per_label.py`: CLIP-based query term generation
- `clip_query_terms_per_label_refined.py`: Refined CLIP query terms
- `llm_detictablity.py`: LLM-based detectability analysis
- `compare_clip_msp60k.py`: CLIP comparison utilities

## Usage

```python
from cade.run_cade import run_cade

sigma_scores, dataset_score = run_cade(
    spo_path="reais_spo.json",
    hierarchy_path="reais_hierarchy.json",
    annotation_csv="annotations.csv",
    image_dir="images/"
)
```
