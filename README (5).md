# TABULA RASA — ANIA
Adaptive Neural Imprint Architecture: an expandable neural substrate for research into persistent cross-model knowledge inheritance.

This independent research scaffold builds on [Plato’s Imprint](https://github.com/divergentlabsxyz/platos-imprint). It is not a trained model or a reproduction of the upstream experiments.

## Quick start
Python 3.10+ and PyTorch 2.x are required.
```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```
See [architecture](docs/ARCHITECTURE.md), [experimental protocol](docs/EXPERIMENTS.md), and [implementation instructions](AGENTS.md).

## Repository status
Implemented: function-preserving SwiGLU widening, ridge-regularized imprint solver, basic checkpoint lineage and a heuristic growth controller. Proposed only: donor model adapters, whitened trajectory alignment, full transformer growth, production inference, multimodal and expert routing. No pretrained weights are included.

## Upstream attribution
Nick Vernij / Divergent Labs, Plato’s Imprint (2026). Upstream repository is MIT-licensed. No upstream source code or model weights are redistributed here. This scaffold uses MIT licensing; donor model licenses must be checked independently.
