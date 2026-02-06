# V-REX Codebase

This directory contains the implementation of the V-REX (Semantics-Driven Requirements Engineering Framework for AI-Enabled Perception Systems) components.

## Project Structure

```
code/
├── re_ais/          # RE-AIS: Requirements Engineering for AI Systems
│                   # Semantic specification engine (concept expansion, topic modeling, SPO triples)
├── cade/            # CADE: Conceptual Alignment and Dataset Evaluation
│                   # Dataset auditing and coverage evaluation
├── sage/            # SAGE: Semantic-Aware Guidance for Enrichment
│                   # Specification-guided data augmentation
├── b_ais/           # B-AIS: Black-box AI Specification Evaluation
│                   # Black-box model evaluation
├── w_ais/           # W-AIS: White-box AI Specification Evaluation
│                   # White-box attention and explanation analysis
├── viscade/         # VisCADE: Visual Evaluation of Conceptual Coverage
│                   # Interactive visualization dashboard
├── common/          # Shared utilities and common functionality
├── tests/           # Unit and integration tests
└── docs/            # Additional documentation

```

## Components

### RE-AIS (Requirements Engineering for AI Systems)
Generates partial semantic specifications from domain concepts:
- Concept expansion and document retrieval
- Topic modeling with BERTopic
- SPO (Subject-Predicate-Object) triple extraction
- Ontology export (OWL/RDF)

### CADE (Conceptual Alignment and Dataset Evaluation)
Evaluates dataset alignment with semantic specifications:
- Label extraction and annotation analysis
- CLIP-based open-vocabulary evaluation
- Coverage metrics (σ_D, Σ_D)
- Gap detection and reporting

### SAGE (Semantic-Aware Guidance for Enrichment)
Performs specification-guided data augmentation:
- Gap-to-query transformation
- Sample retrieval and synthesis
- Semantic filtering and validation

### B-AIS (Black-box AI Specification Evaluation)
Evaluates model outputs without accessing internals:
- Semantic benchmark construction
- Output matching and scoring
- Variant-level accuracy metrics

### W-AIS (White-box AI Specification Evaluation)
Analyzes internal model attention and explanations:
- Attention map extraction (Grad-CAM, transformer attention)
- Attention overlap metrics
- Semantic alignment analysis

### VisCADE (Visual Evaluation of Conceptual Coverage)
Interactive dashboard for expert review:
- Concept hierarchy visualization
- Dataset sample galleries
- Coverage heatmaps and diagnostics
- Expert flagging and routing

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Each component can be used independently or as part of the V-REX pipeline. See component-specific README files for detailed usage instructions.

## Development

This codebase is designed for agentic AI development and tool integration. Components follow a modular architecture with clear interfaces and semantic contracts.
