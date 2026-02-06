# W-AIS: White-box AI Specification Evaluation

W-AIS evaluates whether internal attention patterns align with domain-specific semantic requirements from RE-AIS.

## Pipeline

1. **Input Construction**: Curates test samples using RE-AIS variant descriptors
2. **Model Probing**: Captures internal attention signals (transformer attention, Grad-CAM, saliency)
3. **Semantic Alignment**: Compares activation maps to expected focus regions
4. **Attention Scoring**: Computes AttentionOverlap metrics
5. **Output Synthesis**: Produces structured alignment reports with explanations

## Metrics

- **AttentionOverlap(v)**: Attention overlap for variant v
- **AO_global**: Weighted global attention alignment index

## Status

Component under development. Directory structure ready for implementation.
