# Innate vs. Learned Litmus Test

Prevent hand-coded classical-CV, symbolic, or heuristic crutches from masking missing learned capabilities in `neuroaxis`.

## 1. Innate Substrate vs. Learned Capability
- **Belongs in innate substrate:**
  - Minimal domain-general sensory/motor micro-atoms and execution mechanics
  - Associative memory structure, MDL compression, and Wake/Sleep plumbing
  - Causally isolated affect homeostasis and safety/NMI interrupts
- **Must be learned** (via self-supervised persistent object-file slots, `JEPA-2`, and Wake/Sleep Dream/Play):
  - Cross-frame object correspondence and tracking (never hard-code bipartite/Hungarian matchers)
  - Motion, copy, occlusion, and spatial-transformation inference
  - Inverse solvers and task-family rewrite rules
  - Multi-step search steering and value/cost heuristics

## 2. Pre-Proposal Litmus Check
Before proposing or implementing any new witness, matcher, heuristic, or solver op to close a benchmark gap, verify:
1. Does this encode a domain-general primitive/constraint, or an algorithm that a mature learned cortex (`JEPA-2` + object slots + Dream/Play) should induce on its own?
2. Would adding it inflate benchmark numbers without improving the system's actual learning loop?
3. If the gap is caused by a weak or absent learned representation, **do not** patch it with a classical-CV or symbolic crutch — either upgrade the learning loop (representation, slot binding, self-supervised dream volume) or stop and record an **Honest Partial**.

State the result of this check explicitly in the plan whenever proposing a new solver op, witness, or heuristic.

## 3. Disconnected-Benchmark Stop Rule
When a benchmark's ceiling is caused by running disconnected from the learned perceptual or world-model plane:
1. Cap symbolic/search-only tuning at **one pass**.
2. Record an **Honest Partial** with exact metrics in `docs/JOURNAL.md` and the milestone plan.
3. Route closure to the actual learning milestone (e.g., `M136` 3D visual cortex / persistent object files or `M126` serial realizer) instead of iterating on solver-side crutches.
