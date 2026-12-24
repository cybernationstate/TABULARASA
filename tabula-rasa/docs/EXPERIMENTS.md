# Experimental protocol

Upstream reports permanent transfer of 100 facts: Mistral7B→Qwen2.5-7B 39% top-1, 95% preservation; reverse 26%, 97% preservation. Its 0.5B–32B scale study measures online activation swaps, not permanent consolidation or actual architecture growth. Strictly absent means answer rank >10, not proof of absent knowledge. Single-token answers under both tokenizers limit scope. Consult the upstream paper for methodology.

1. Reproduce upstream BOS, consolidation and scale experiments with pinned upstream commit, model revisions and seeds.
2. Compare random Genesis, minimally pretrained Genesis and pretrained controls; measure anchor alignment on disjoint held-out anchors.
3. Verify width expansion before edits; compare logits with numerical tolerances.
4. Compare fixed recipient, expanded recipient and shuffled alignment; match parameter and compute budgets where appropriate.
5. Sequential donors: measure acquisition, paraphrases, neighborhood effects, historical retention and interference after every cycle.
6. Run 100-cycle stress tests and rollback/replay tests; report confidence intervals, failures, memory and compute.
7. Investigate depth, expert routing and multimodal transfer only after baseline evidence.

Aspirational gates: ≥99% historical retention per accepted cycle, near numerical precision expansion drift, donor-independent inference, complete lineage, improved held-out generalization versus untouched and shuffled controls. These are proposed targets, not measured results.

Upstream starting points: run_h58.py, run_h59.py, run_h60.py (--mode bos|consolidate|scale64), verify_results.py, fetch_models.py, models_h60.json. Check current upstream documentation before executing. GPU experiments may require substantial VRAM; CPU verification of committed statistics is not replication.
