# RE-AIS: Requirements Engineering for AI Systems

RE-AIS generates partial semantic specifications from domain concepts through a four-stage pipeline.

## Pipeline Stages

1. **Concept Expansion and Document Retrieval**: Expands seed terms using distributional semantics and retrieves relevant documents from large-scale corpora (e.g., Wikipedia).

2. **Context Discovery via Topic Modeling**: Clusters retrieved documents using BERTopic to uncover semantic themes and contexts.

3. **Semantic Structuring**: Extracts Subject-Predicate-Object (SPO) triples from documents and refines them using LLM-assisted scoring.

4. **Ontology Export and Lifecycle Hooking**: Exports validated artifacts as OWL/RDF files for downstream components.

## Files

- `extract_spo_triples.py`: SPO triple extraction using LLM graph transformers
- `evaluate_spo_triples.py`: Evaluation and scoring of SPO triples
- `evaluate_spo_async.py`: Async version of SPO evaluation
- `retrieve_contextual_docs.py`: Document retrieval from corpora
- `topic_modeling_reais.py`: BERTopic-based topic modeling with LLM refinement
- `topic_modeling_llm-part-1.py`: LLM-assisted topic modeling (part 1)
- `topic_modeling_llm-part-2.py`: LLM-assisted topic modeling (part 2)
- `embed_wikipedia.py`: Wikipedia embedding generation
- `embed_wikipedia_old.py`: Legacy embedding code
- `index_wikipedia.py`: Wikipedia indexing utilities

## Usage

See individual script docstrings for usage examples.
