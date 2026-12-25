# TABULA RASA
### Adaptive Neural Imprint Architecture (ANIA)

> A neural substrate designed to acquire knowledge from other models, expand its own parameter capacity, and preserve its identity across successive generations.

> ![TABULA RASA: THE ULTIMATE VISION](https://github.com/cybernationstate/TABULARASA/blob/main/TRMedia/1.png)

![Status](https://img.shields.io/badge/status-research%20prototype-orange) ![License](https://img.shields.io/badge/license-MIT-blue) ![Framework](https://img.shields.io/badge/framework-PyTorch-red)

## The vision

What if an artificial intelligence did not have to remain confined to the architecture with which it was born? Instead of repeatedly training larger models from scratch, imagine a persistent neural system that begins with a minimal foundation, inherits knowledge from existing models, and grows new computational capacity as its knowledge accumulates.

TABULA RASA proposes such a system: an **Adaptive Neural Imprint Architecture (ANIA)**, inspired by [Plato’s Imprint](https://github.com/divergentlabsxyz/platos-imprint), that combines cross-model knowledge transfer, artificial neurogenesis, controlled plasticity and versioned weight lineage. Its ambition is to make model growth a continuous process rather than a succession of disconnected training runs.
![TABULA RASA: HYBRID TRANSFORMER–JEPA ARCHITECTURE](https://github.com/cybernationstate/TABULARASA/blob/main/TRMedia/3.png)

This is an independent research prototype, not a trained foundation model, a demonstrated AGI system, or a reproduction of the upstream experiments.
![TABULA RASA: ADAPTIVE NEURAL IMPRINT ARCHITECTURE "ANIA"](https://github.com/cybernationstate/TABULARASA/blob/main/TRMedia/2.png)
## 1. A functional blank slate
![TABULA RASA: NEUROPROGENESIS](https://github.com/cybernationstate/TABULARASA/blob/main/TRMedia/5.png)
A literal blank slate would contain randomly initialized weights and no learned semantic structure. However, aligning such a network with a pretrained donor is not known to yield meaningful knowledge transfer. ANIA therefore distinguishes two experimental starting points:

- **Absolute tabula rasa:** randomly initialized recipient, used as a scientific control.
- **Functional tabula rasa:** a minimally pretrained recipient with linguistic and representational infrastructure sufficient to support shared semantic anchors, but without deliberately acquired target-domain knowledge.

The Genesis Core supplies the initial tokenizer, embeddings, attention, residual pathways, feed-forward layers and output head. Minimal pretraining is not proof of factual ignorance; baseline knowledge must be measured before each imprint.

## 2. System architecture
![TABULA RASA: ANIA FRAMEWORK](https://github.com/cybernationstate/TABULARASA/blob/main/TRMedia/4.png)

| Subsystem | Responsibility |
|---|---|
| Genesis Core | Persistent neural substrate and foundational representations |
| Imprint Engine | Align donor and recipient representations and calculate weight updates |
| Neurogenesis Engine | Expand width, depth or modular capacity |
| Plasticity Controller | Limit interference and regulate growth |
| Consolidation Engine | Integrate candidate updates into persistent weights |
| Knowledge Genome | Record checkpoint ancestry, provenance, deltas and validation |
| Cognitive Evaluator | Measure acquisition, retention, generalization and resource use |
| Inference Engine | Execute the accepted recipient independently of donors |

```mermaid
flowchart TD
    D[Authorized donor models] --> A[Shared-anchor trajectory alignment]
    A --> I[Imprint Engine]
    G[Genesis Core / current checkpoint] --> C[Capacity and interference assessment]
    C -->|Capacity insufficient| N[Neurogenesis Engine]
    C -->|Capacity sufficient| I
    N --> I
    I --> P[Plasticity and consolidation]
    P --> E[Cognitive Evaluator]
    E -->|Accept| K[Knowledge Genome / new checkpoint]
    E -->|Reject| R[Rollback and revise]
    R --> G
    K --> G
    K --> F[Independent inference: donor disconnected]
```



## 3. Knowledge inheritance: Plato’s Imprint

The upstream method investigates transferring factual knowledge between pretrained language models without recipient gradient descent during imprinting. Its reported approach includes attention-sink decoupling, shared-anchor hidden-state collection, whitened Procrustes alignment, and sequential regularized updates to SwiGLU MLP down-projections using the Woodbury identity. The donor is not needed for inference after permanent consolidation.

ANIA proposes extending this mechanism into a repeatable acquisition lifecycle. A candidate update is computed from aligned donor residuals while protecting unrelated and historically important recipient activations.

$$
\min_{\Delta W}\; \|\Delta W K-R\|_F^2+\lambda\|\Delta W B\|_F^2+\mu\|\Delta W\|_F^2+\eta\|\Delta W P\|_F^2
$$

Here, $K$ contains target activation keys, $R$ the desired residual changes, $B$ unrelated background keys, and $P$ historical protection keys. The nonnegative regularization coefficients control preservation and update magnitude; positive ridge regularization improves conditioning. The historical term is an ANIA proposal, not an upstream demonstrated result. Protection is limited to sampled representations and does not guarantee absence of forgetting.

### What the upstream evidence supports

The upstream paper reports permanent consolidation of 100 facts for Mistral-7B → Qwen2.5-7B with 39% top-1 transfer, 20% transfer in its strictly-absent operational category, 95% preservation and 90.6% neighborhood preservation. Paraphrase accuracy was 21% versus 19.5% untouched. The reverse direction reported 26% top-1 transfer and 97% preservation. These are benchmark-specific results, not general knowledge acquisition rates. The strictly-absent category uses an answer-rank criterion, not proof that a model lacks knowledge.

Its scale study reports online activation-swap accuracy rising from 49.2% at 0.5B recipient parameters to 86% at 32B. This is evidence about alignment and recipient scale under that experimental setup, **not evidence of permanent consolidation at those scales or of an individual model growing its architecture**. ANIA aims to test that missing connection.

## 4. Artificial neurogenesis: growing model weights
![TABULA RASA: INDEPENDENT GROWTH MECHANISMS](https://github.com/cybernationstate/TABULARASA/blob/main/TRMedia/6.png)
The central hypothesis is that additional capacity can be allocated when measured interference or acquisition failure makes further imprinting into existing weights undesirable.

### Width expansion — first implementation priority

For a SwiGLU feed-forward block, let

$$
f(x)=W_d\big(\operatorname{SiLU}(W_gx)\odot W_ux\big).
$$

Append new rows to the gate and up projections, and append zero-initialized columns to the down projection. At the instant of expansion, the new neurons contribute zero to the output, preserving the original mathematical function. Subsequent imprint updates can attempt to recruit the added capacity. Finite-precision differences and post-imprint interference still require measurement.

### Depth expansion — proposed

Insert residual blocks initialized to act as identity mappings, then activate their capacity through controlled updates. Full-model compatibility, normalization, positional encoding and alignment must be tested.

### Modular expansion — proposed

Introduce domain-specific experts and routing mechanisms when dense expansion becomes inefficient. Routing changes must be evaluated for interference, latency and load balance.

### Illustrative growth generations

| Generation | Parameters |
|---|---:|
| Genesis | 125M |
| G1 | 0.5B |
| G2 | 1.5B |
| G3 | 3B |
| G4 | 7B |
| G5 | 14B |
| G6 | 32B |
| G7 | 70B |
| G8 | 140B |

These are illustrative milestones, not implemented checkpoints or promised outcomes. Growth should be driven by measured need and hardware budgets, not a fixed schedule. Weight memory scales approximately with parameter count times bytes per parameter; activations, optimizer state (if used), caches and alignment workspaces add overhead.

## 5. Plasticity and the acquisition lifecycle

1. Select an authorized donor and record its license and provenance.
2. Measure recipient baseline knowledge and protected capabilities.
3. Collect shared anchors, handle attention sinks and align trajectories.
4. Estimate acquisition error, interference and capacity pressure.
5. Expand the recipient if justified; verify pre-imprint output preservation.
6. Solve and apply candidate imprint updates, protecting background and historical keys.
7. Evaluate acquisition, paraphrases, unrelated knowledge, neighborhood effects and resource cost.
8. Accept and commit a new checkpoint only if validation passes; otherwise roll back.
9. Disconnect the donor and verify independent inference.

An illustrative controller might trigger investigation at 85% estimated utilization or 5% measured interference and propose 20% capacity growth. These are tunable research heuristics, not established biological or neural thresholds. Utilization itself needs an operational definition and calibration.

## 6. Knowledge Genome: continuity across generations

Every accepted generation should have a reproducible lineage recording parent checkpoint hashes, architecture dimensions, donor identity and license, anchor and alignment configuration, weight deltas, evaluation results, random seeds and rollback information. The goal is to preserve a continuous identity and auditable history as the model changes. Hashing verifies artifact identity, not semantic continuity; retention must be measured separately.

## 7. Beyond factual knowledge

Long-term research directions include procedural skills, code, mathematical reasoning, multilingual representations, multimodal encoders and a possible JEPA-inspired predictive world-model component. These are hypotheses. Factual activation alignment does not establish that complex reasoning, motor skills or multimodal capabilities can be transferred by the same method.

## 8. Experimental roadmap

| Phase | Research milestone |
|---|---|
| 1 | Reproduce upstream permanent consolidation and online swap baselines |
| 2 | Compare random and minimally pretrained Genesis recipients |
| 3 | Validate function-preserving widening on complete transformer checkpoints |
| 4 | Compare imprinting into new capacity versus existing weights |
| 5 | Evaluate sequential acquisition across multiple authorized donors |
| 6 | Compare growing models with fixed-size models under matched parameter and compute budgets |
| 7 | Investigate depth growth, modular experts and multimodal extensions |

Use untouched recipients, shuffled alignments, fixed-size recipients, and expansion-only controls. Separate anchor, acquisition and evaluation sets; report tokenization restrictions and multi-token generalization separately. Track transfer accuracy, paraphrases, retention, neighborhood interference, latency, memory and compute. Aspirational acceptance targets include near-numerical-precision expansion drift, at least 99% retention per accepted cycle, donor-independent inference, reproducible rollback, and a 100-cycle sequential acquisition study. These are proposed targets, not achieved results.

## 9. Repository and implementation

```text
tabula-rasa/
├── core/          # Widening and growth controller
├── imprint/       # Regularized imprint solver
├── genome/        # Checkpoint lineage
├── evaluation/    # Evaluation roadmap
├── configs/       # Research configuration
├── experiments/   # Experiment workspace
├── tests/         # Reference primitive tests
├── docs/          # Architecture and research protocol
├── .github/       # CI configuration
├── AGENTS.md      # Codex development instructions
└── README.md
```

| Component | Current status |
|---|---|
| SwiGLU widening | Reference primitive implemented |
| Regularized imprint solver | Reference primitive implemented |
| Growth controller | Heuristic implemented |
| Checkpoint lineage | Initial implementation |
| Genesis model and donor adapters | Proposed |
| Cross-model trajectory alignment | Proposed |
| End-to-end autonomous growth | Proposed |
| C++20/CUDA runtime, expert routing, multimodal transfer | Proposed |

The research stack starts with Python/PyTorch. Future work may use safetensors, SQLite lineage storage, C++20, CMake, CUDA/cuBLAS and LAPACK, with GGUF exports only where architecture compatibility permits. No pretrained weights are included.

### Quick start

Python 3.10+ and PyTorch 2.x are required.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

See [architecture](docs/ARCHITECTURE.md), [experimental protocol](docs/EXPERIMENTS.md), and [Codex implementation instructions](AGENTS.md). Contributions should prioritize reproducible experiments, explicit baselines, licensed donor models and measurable preservation over claims of autonomous intelligence.

## Attribution and license

This independent MIT-licensed research scaffold builds on [Plato’s Imprint](https://github.com/divergentlabsxyz/platos-imprint) by Nick Vernij / Divergent Labs (2026). See the [upstream technical paper source](https://github.com/divergentlabsxyz/platos-imprint/blob/main/paper/platos-imprint.tex). No upstream source code or model weights are redistributed here. Donor licenses must be checked independently. See [LICENSE](LICENSE).

---

**Plato’s Imprint is the proposed mechanism of knowledge inheritance. Artificial neurogenesis is the mechanism of growth. The Knowledge Genome is the mechanism of continuity.**
