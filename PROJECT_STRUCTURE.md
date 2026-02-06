# V-REX Project Structure

## Overview

The project has been restructured into three main directories:
- `data/` - Dataset files (untouched)
- `paper/` - LaTeX paper source and compiled PDF (untouched)
- `code/` - All V-REX component implementations

## Code Directory Structure

```
code/
├── re_ais/          # RE-AIS: Requirements Engineering for AI Systems
│                   # 11 Python files - semantic specification engine
├── cade/            # CADE: Conceptual Alignment and Dataset Evaluation
│                   # 6 Python files - dataset auditing
├── sage/            # SAGE: Semantic-Aware Guidance for Enrichment
│                   # Ready for implementation
├── b_ais/           # B-AIS: Black-box AI Specification Evaluation
│                   # Ready for implementation
├── w_ais/           # W-AIS: White-box AI Specification Evaluation
│                   # Ready for implementation
├── viscade/         # VisCADE: Visual Evaluation of Conceptual Coverage
│                   # Ready for implementation
├── common/          # Shared utilities
├── tests/           # Test suite
└── docs/            # Additional documentation
```

## Component Status

- ✅ **RE-AIS**: Fully implemented (concept expansion, topic modeling, SPO extraction)
- ✅ **CADE**: Fully implemented (dataset evaluation, CLIP integration)
- 📝 **SAGE**: Directory created, ready for development
- 📝 **B-AIS**: Directory created, ready for development
- 📝 **W-AIS**: Directory created, ready for development
- 📝 **VisCADE**: Directory created, ready for development

## Best Practices Implemented

- Modular component architecture
- Clear separation of concerns
- Proper Python package structure (__init__.py files)
- Comprehensive documentation (README files per component)
- Dependency management (requirements.txt, pyproject.toml, setup.py)
- Testing infrastructure ready
- Git ignore patterns configured
- Agentic AI-friendly structure (clear interfaces, semantic contracts)

## Next Steps

1. Implement remaining components (SAGE, B-AIS, W-AIS, VisCADE)
2. Add shared utilities to `common/`
3. Write unit tests in `tests/`
4. Set up CI/CD pipeline
5. Add configuration management system
