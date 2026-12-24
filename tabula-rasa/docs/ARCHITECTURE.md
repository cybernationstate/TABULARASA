# Architecture

## Thesis
A functional tabula rasa begins with minimal shared representational infrastructure rather than a completely random network. A random initialization is an experimental control, not an assumed viable recipient. The system grows capacity while retaining previously acquired behavior.

## Components
- Genesis Core: tokenizer, embeddings, transformer and minimally pretrained semantic geometry.
- Imprint Engine: sink decoupling, subject-last-token trajectories, shared-anchor whitened Procrustes alignment, residual targets and sequential MLP down-projection updates.
- Neurogenesis Engine: widen SwiGLU first; later investigate identity-initialized residual depth and modular experts.
- Plasticity Controller: measure interference, effective rank and held-out performance before deciding whether to grow.
- Knowledge Genome: immutable checkpoint lineage, donor identifiers/licenses, alignment parameters, deltas, validation and rollback.
- Consolidation Engine: accept only validated edits; donor is disconnected for inference.
- Cognitive Evaluator: fact retrieval, paraphrases, neighborhood preservation, reasoning and generalization.
- Inference Engine: standard recipient-only inference; eventual C++20/CUDA runtime.

## Mathematical contract
For down-projection W and target keys K, residual targets R, background keys B and historical keys P, minimize:

    ||ΔW K − R||²_F + λ||ΔW B||²_F + η||ΔW P||²_F + μ||ΔW||²_F

The reference solver uses augmented keys A=[K,sqrt(λ)B,sqrt(η)P], targets T=[R,0,0], and ΔW=T(AᵀA+μI)⁻¹Aᵀ (dual form). This is a ridge objective, not a guarantee of retention. Use the smaller primal or dual system in production. Historical keys are an extension, not an upstream result.

For SwiGLU, append rows to gate and up projections and append zero columns to down projection. This preserves the original mathematical function at expansion; finite precision can introduce rounding drift. New columns may subsequently receive edits, but selective imprint effectiveness is unproven.

## Growth
Illustrative generations: 125M → 0.5B → 1.5B → 3B → 7B → 14B → 32B → 70B → 140B. These are not mandatory checkpoints. Trigger growth from measured capacity and interference, not a calendar. Width growth is first priority; depth and MoE remain research hypotheses. Growth does not itself create knowledge.

## Transaction lifecycle
Authorize donor → establish baseline → align shared anchors → assess capacity → expand if necessary → solve and apply candidate delta → validate held-out metrics → commit lineage or rollback → disconnect donor. Preserve tokenizer compatibility, tied weights, optimizer state and architecture metadata when extending to full models.

## Future research
Procedural skills, code, reasoning, multimodal representations and JEPA-style predictive latent modules are hypotheses beyond demonstrated factual transfer. Python/PyTorch first; safetensors checkpoints, SQLite lineage, C++20/CUDA and CMake later. GGUF export only for compatible architectures.
