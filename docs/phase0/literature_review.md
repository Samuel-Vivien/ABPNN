# Literature review: first pass

**Status:** first pass, 2026-12-02. Before any novelty claim is made publicly, the items under [Still to check](#still-to-check) must be covered and the findings folded into spec §14.

**Purpose:** Phase 0 asks what has already been tested and what remains novel (spec §10, §14). This pass looks for the closest prior work to:

- each ABPNN mechanism on its own
- the combination of mechanisms that §14 lists as possibly novel

**How it was done:** targeted web searches. Each claim below comes from the paper's abstract or published summary, not from a full reading. Read the papers before relying on specific numbers.

## Summary

- **Each mechanism on its own has prior work with positive results.** This holds for every mechanism ABPNN combines, at least at small scale.
- **No combination was found.** The searches found no single model that combines all three mechanisms §14 lists as possibly novel:
  1. neuron-level connectivity in any direction and span
  2. inference-time Hebbian plasticity, including fast-only temporary edges
  3. permanence-governed structural plasticity with consolidation

  No such model was found evaluated as a sequence or language model against compute-matched baselines either.
- **Pairs of these ideas have been tested.** Mechanism 2 with gradient training has been tested (differentiable plasticity), and so have budgeted rewiring for continual learning (NISPA, SpaceNet) and rewiring in recurrent networks (DEEP R, Selfish-RNN).
- **Conclusion for now:** the §14 novelty statement survives this pass, provisionally.

## Closest prior work by mechanism

| ABPNN mechanism | Closest prior work found | What it showed | Relevance |
| --- | --- | --- | --- |
| Fast Hebbian traces with learned plasticity coefficients (§5.2) | Miconi et al. 2018, differentiable plasticity | Each connection's effective weight is a fixed weight plus a Hebbian trace scaled by a learned coefficient. Trained by gradient descent in recurrent networks with millions of parameters. Tested on pattern memorization, Omniglot, and maze exploration, but not language. | This is ABPNN's s_ij = w_ij + c_ij·h_ij. ABPNN's addition is fast-only potential edges. |
| Neuromodulated plasticity (§5.2 variant) | Miconi et al. 2019, Backpropamine | Neuromodulated plastic LSTMs outperformed standard LSTMs on a language-modeling benchmark at matched parameter counts. | The strongest existing evidence for H4 and H8. A plastic LSTM is a natural extra baseline. |
| Hebbian plus gradient plasticity in Transformers | arXiv 2510.21908 (2025) | Hebbian and gradient-based plasticity added to Transformers for in-context memory and rapid adaptation. | A competitor for H4 and H8 that also uses plasticity. |
| Rewiring under a fixed connection budget (§5.4) | Bellec et al. 2018, DEEP R | Trains sparse networks from the start, rewiring under a fixed cap on connections. Covers feedforward, convolutional, and LSTM networks. | Prior art for budgeted prune-and-grow, including in recurrent networks |
| Dynamic sparse training for recurrent language models | Liu et al. 2021, Selfish-RNN | Sparse-to-sparse training of RNNs on Penn Treebank and WikiText-2 that beat dense-to-sparse methods. | Rewiring works for recurrent language models. A sparse-RNN baseline belongs in Phase 3 and later. |
| Consolidation under a fixed budget (§5.5) | Gurbuz & Dovrolis 2022, NISPA | A fixed-density sparse network keeps old knowledge in stable paths and builds new plastic paths by rewiring. Large gains over continual-learning baselines with up to 10× fewer parameters. | The closest analogue to permanence plus consolidation (H6). The code is public, so it is a candidate Phase 5 baseline. |
| Sparse continual learning | Sokar et al. 2021, SpaceNet | Dynamic sparse training compacts each task into a few neurons and then reserves them. Tested class-incrementally. | Another Phase 5 comparator |
| Context-gated subnetworks | Iyer et al. 2022, active dendrites | Active dendrites plus sparsity form task-specific subnetworks, tested on permuted MNIST and Meta-World. | Related to the modulatory feedback mode (§7.2) and to H6 |
| Lateral and top-down recurrence for occlusion (H1) | Spoerer et al. 2017; Ernst et al. 2019; Ernst et al. 2021 | Recurrent convolutional networks with bottom-up, lateral, and top-down connections (BLT) beat feedforward ones on occluded digits. In Ernst et al. 2021, BLT was best, BL second, and BT worst, so lateral connections mattered more than top-down. Recurrence moved occluded representations toward the unoccluded ones. | **A prediction for H1:** lateral edges may contribute more than backward edges. The Phase 1 ablations should report them separately, as planned. |
| Small, sparse, hand-wired recurrent networks | Lechner et al. 2020, neural circuit policies | Sparse recurrent networks inspired by the C. elegans nervous system. A 19-neuron controller handled lane keeping and was robust and interpretable. | Precedent for neuron-level sparse recurrent wiring; its wiring is fixed by design, not learned. |
| Hebbian learning with pruning | arXiv 2304.01086 (2023) | A model that combines Hebbian learning and pruning to imitate synaptogenesis | Not yet read; a possible precedent for the combination. **To check.** |

## Implications for the plan

1. **H1:** keep the separate lateral and backward ablations in Phase 1. Ernst et al. (2021) is a published prior that lateral edges matter more; record it next to the H1 result.
2. **H4 and H8:** add a Backpropamine-style plastic LSTM as a baseline when the sequence tasks start (Phase 3–4). It tests whether ABPNN's plasticity adds anything over plasticity in a standard recurrent cell.
3. **H5:** add a sparse recurrent baseline (DEEP R or Selfish-RNN style rewiring on a GRU) in Phase 3 and later, alongside RigL on the MLP.
4. **H6:** consider NISPA as a Phase 5 comparator. It is the most direct test of whether permanence-based consolidation beats existing budgeted rewiring methods.

None of these changes the Phase 0 baselines. They are additions for later phases. Each needs a decision-log entry when it is adopted.

## Still to check

- Recurrent networks with arbitrary neuron-level topology trained by BPTT: randomly wired or graph-structured RNNs.
- Gradient-trained synapse lifecycles in deep learning: permanence or HTM-style states learned or used alongside backpropagation.
- arXiv 2304.01086 (Hebbian learning plus pruning) and arXiv 2510.21908 (Hebbian plasticity in Transformers): full reads.
- Short-term plasticity neurons (arXiv 2206.14048) and other learned short-term plasticity models.
- Test-time learning language models published since Titans (2025–2026).
- Continual learning in recurrent and sequence models, for H10.
- Research tracks: asynchronous or event-driven training (R1), local learning rules (R2), spiking (R3).

## Sources

- Miconi et al. 2018, Differentiable plasticity: <https://arxiv.org/abs/1804.02464>
- Miconi et al. 2019, Backpropamine: <https://pdf.arxiv.org/pdf/2002.10585>
- Hebbian and gradient-based plasticity in Transformers (2025): <https://arxiv.org/pdf/2510.21908>
- Bellec et al. 2018, Deep Rewiring: <https://arxiv.org/pdf/1711.05136>
- Liu et al. 2021, Selfish Sparse RNN Training: <https://proceedings.mlr.press/v139/liu21p.html>
- Gurbuz & Dovrolis 2022, NISPA: <https://proceedings.mlr.press/v162/gurbuz22a.html>
- Sokar et al. 2021, SpaceNet: <https://arxiv.org/pdf/2007.07617>
- Iyer et al. 2022, Active dendrites: <https://www.frontiersin.org/articles/10.3389/fnbot.2022.846219/full>
- Spoerer et al. 2017: <https://www.frontiersin.org/articles/10.3389/fpsyg.2017.01551/pdf>
- Ernst et al. 2019: <https://arxiv.org/pdf/1907.08831>
- Ernst et al. 2021 (Journal of Vision): <https://pmc.ncbi.nlm.nih.gov/articles/PMC8684313>
- Lechner et al. 2020, Neural circuit policies: <https://www.csail.mit.edu/news/new-deep-learning-models-require-fewer-neurons>
- Hebbian learning and pruning (2023): <https://doi.org/10.48550/arXiv.2304.01086>
- Short-term plasticity neurons (2022): <https://arxiv.org/pdf/2206.14048>
