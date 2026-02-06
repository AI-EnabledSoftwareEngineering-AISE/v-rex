# B-AIS: Black-box AI Specification Evaluation

B-AIS assesses whether trained AI perception models exhibit behavior consistent with partial, concept-level expectations from RE-AIS.

## Evaluation Process

1. **Execution**: Passes test samples through the model
2. **Semantic Matching**: Compares outputs to expected results using task-specific criteria
3. **Scoring**: Aggregates variant-level metrics (hit rate, semantic distance, failure distribution)

## Metrics

- **Acc(v)**: Variant-level accuracy
- **Acc_global**: Weighted global accuracy across variants

## Status

Component under development. Directory structure ready for implementation.
