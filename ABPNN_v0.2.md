# Adaptive Bidirectional Plastic Neural Network (ABPNN)

**Project status:** Conceptual architecture / research proposal

**Version:** 0.2 (draft)

**Date:** 2026-12-01

**Last updated:** 2026-12-03 (Phase 0 decisions D19–D22; Phase 1 decisions D23–D27; Phase 2 decisions D28–D30; hypothesis verdicts for H1–H3; see §15)

**Previous version:** 0.1

**Primary programming language:** C++ (see §12.1)

**Long-term goal:** A general-purpose model that can be used the way LLM-based assistants are used today: conversation, question answering, reasoning, writing, and coding.

**Purpose:** Define an experimental neural network architecture inspired by biological neural communication, adaptive connectivity, and distributed information processing, together with a staged, testable research plan for finding out whether it can become the basis of a general-purpose, LLM-like system.

## Changes from v0.1

- Added the long-term goal of an LLM-like, general-purpose system, with realistic expectations and a path to language modeling (§1, §8).
- Defined the computational model: a time-stepped recurrent network with an explicit state update, input and output, stopping rule, and timescales (§4).
- Replaced the separate notions of permanent, temporary, persistent, and long-term connections with one permanence-based connection lifecycle (§5).
- Defined connection usefulness, the parameters owned by each of the three learning systems, and a reference training method (§5, §6).
- Added stability safeguards (§7), an evaluation plan with baselines and testable hypotheses (§9), and a roadmap with exit criteria for every phase (§10).
- Replaced feature flags in the prototype table with parameter values (§11).
- Added a glossary, implementation notes, an engineering-risk table, a decision log, and references.
- Resolved v0.1 inconsistencies:
  - Backward communication appeared in both Phase 1 and Phase 4.
  - Phase 1 used fixed strengths, while the "initial" prototype enabled plasticity. Phase 1 now trains its weights; the fixed-strength setup survives as an optional reservoir baseline.
  - Benchmarking came only at the end.
  - "Permanent" connections conflicted with connection removal.

## 1. Vision and Goals

### 1.1 Vision

Develop a neural network in which neurons can communicate directly with other neurons throughout the network, regardless of their layer or position.

Unlike conventional feedforward networks, the architecture supports:

- Forward communication.
- Backward communication during inference.
- Lateral communication between neurons at the same depth.
- Direct long-distance neuron-to-neuron communication.
- Dynamic creation of temporary connections.
- Adaptive connection strengths.
- Structural plasticity and network reorganization.
- Preservation of useful learned connections while developing new ones.

Backward communication lets deeper neurons provide context, feedback, predictions, and corrections to earlier neurons. It is part of inference and separate from backpropagation (§6.5).

The research goal is to find out whether letting neurons dynamically reorganize their communication pathways improves learning, reasoning, adaptability, and information processing.

### 1.2 Long-term goal: an LLM-like general-purpose system

The long-term goal is a model that can be used like a large language model (LLM). It reads text, keeps context over a conversation, and produces useful text, and it supports reasoning, writing, and coding.

"General intelligence" is the aspiration, not a measurable target. Progress is measured by the benchmarks and hypotheses in §9, and scale-up is gated by evidence (§10).

### 1.3 Hypothesized advantages over current LLMs

Current LLMs are mostly Transformers whose weights are frozen after training. ABPNN's mechanisms suggest four possible advantages. Each is a hypothesis to test, not a claim.

1. **Learning after deployment.** Fast connection plasticity (§5.2) and consolidation (§5.5) could let the model keep learning from use without full retraining and without forgetting.
2. **Adaptive thinking time.** Iterative inference (§4.6–4.7) lets the network spend more internal steps on harder inputs without producing extra tokens.
3. **Constant memory per token.** Like other recurrent models, ABPNN carries a fixed-size state instead of a context cache that grows with every token.
4. **Growable, sparse capacity.** Structural plasticity (§5.4) adds connections where they are needed instead of computing with every parameter for every input.

Other research lines already pursue each of these individually (§14). The open question is whether ABPNN's combination does better at matched compute.

### 1.4 Realistic expectations

- **Training cost of LLMs.** Useful general-purpose LLMs have been trained with roughly 10²³ floating-point operations (FLOPs) or more, and frontier models with 10²⁵ or more. Training compute is approximately 6 × parameters × training tokens, and compute-optimal training uses roughly 20 tokens per parameter (Kaplan et al. 2020; Hoffmann et al. 2022).
- **How a new architecture earns a scale-up.** It must match or beat a Transformer's loss-versus-compute curve at small scale, or show an ability Transformers lack. Recent alternatives such as Mamba, RWKV, and xLSTM were evaluated this way.
- **What the prototype tests.** The 256-neuron prototype tests mechanisms, not intelligence. On simple text, fluent language appears at around 1–30 million parameters (Eldan & Li 2023). Broad general-purpose ability has so far required billions.
- **Negative results.** Many mechanisms will show mixed or negative results. Those results are informative and must be recorded.

### 1.5 Non-goals for this version

- Building or deploying a chatbot product.
- Competing with frontier LLMs on general benchmarks before the scaling gates in §10 are passed.
- Biological fidelity for its own sake. Biology is a source of ideas; ideas are kept or dropped on evidence.

## 2. Research Questions

Each question maps to a testable hypothesis in §9.5.

| # | Question | Tested by |
| --- | --- | --- |
| Q1 | Does bidirectional communication during inference improve performance? | H1, H3 |
| Q2 | Does direct long-range communication improve information processing? | H2 |
| Q3 | Can dynamic connectivity reduce the number of connections required? | H5 |
| Q4 | Does adaptive connection strength improve learning? | H4 |
| Q5 | Can structural plasticity improve adaptation to unfamiliar tasks? | H7 |
| Q6 | Can the network preserve old knowledge while restructuring itself? | H6, H10 |
| Q7 | How should conflicting signals from different neurons be resolved? | Feedback-mode comparison, Phase 2 (§7.2) |
| Q8 | How can the network prevent feedback oscillations and unstable activation? | §7; stability metrics in every phase |
| Q9 | Can asynchronous neuron processing improve computational efficiency? | Research track R1 (§10) |
| Q10 | Does this architecture outperform conventional neural networks under comparable computational budgets? | H1, H8, H9 |
| Q11 | Can ABPNN be trained efficiently enough at scale to compete with Transformers per unit of compute? | H9 |
| Q12 | Can inference-time plasticity provide in-context memory comparable to attention? | H4, H8 |
| Q13 | Can the network keep learning after deployment without forgetting or corruption? | H10 |
| Q14 | Do additional internal steps per input improve performance on harder problems? | H3 |
| Q15 | At scale, should the unit of connectivity be the individual neuron or a group of neurons? | Phase 8 decision (O2) |

## 3. Glossary

| Term | Definition |
| --- | --- |
| Neuron | A scalar unit i with activation x_i and per-neuron parameters (§6.2). |
| Layer | An integer coordinate ℓ(i) from 1 to L. Layer 1 receives input and layer L is read out. Layers place inputs and outputs, shape the initial topology, and classify connections. They do not restrict which neurons can connect. |
| Row | A neuron's index r(i) within its layer. It has no meaning unless topographic initialization is used (§4.1). |
| Edge (connection) | A directed link j → i from source neuron j to target neuron i. |
| Bidirectional connection | The pair of edges j → i and i → j. Each has its own parameters and lifecycle. |
| Topology class | An edge's direction (forward, backward, lateral) and span (adjacent, long-range); see §4.2. |
| Local connection | An adjacent-span edge. With topographic initialization, also within row radius r_local. |
| Slow weight w_ij | The part of an edge's strength that is learned by gradient descent during training. |
| Fast trace h_ij | The part of an edge's strength that changes during inference through a Hebbian rule. It resets at the start of each session. |
| Plasticity coefficient c_ij | A learned parameter that scales the fast trace's contribution. |
| Effective strength s_ij(t) | The strength actually used at inner step t (§4.4). |
| Permanence p_ij | A value in [0, 1] that sets an edge's lifecycle state (§5.1). |
| Potential edge | A present edge without a slow weight. It transmits only through its fast trace and implements a temporary connection. |
| Active edge | A present edge with a slow weight. |
| Consolidated edge | An active edge whose high permanence protects it from change and removal. |
| Initial edge | An edge in the network's starting topology (the v0.1 "permanent connections"). |
| Usefulness u_ij | An estimate of how much the loss would rise if the edge were removed (§5.3). |
| Edge budgets | E_max is the maximum number of edges with slow weights. E_pot is the maximum number of potential edges. |
| Inner step | One synchronous update of every neuron. |
| Token step | K inner steps on one input token. |
| Session | One continuous input stream, such as an example, a document, or a conversation. Fast traces reset at its start. |
| Training step | One optimizer update. |
| Structural update | A permanence and edge-state update, run every T_s training steps (§5.4). |
| Novelty signal ν | A measure of how unfamiliar the current input is (§5.6). |

## 4. Computational Model

Backward and lateral edges create cycles, so ABPNN has no single forward pass. It is a recurrent network that runs in discrete inner steps.

### 4.1 Neurons and layers

- The network has N neurons in L layers. Neuron i has layer ℓ(i) and row r(i).
- Layers do not restrict connectivity. They determine:
  - where input enters (layer 1)
  - where output is read (layer L)
  - how the initial topology is sampled
  - each edge's topology class
- By default, rows are arbitrary labels.
- **Variant: topographic initialization.** Each layer's neurons are arranged on a grid (8 × 8 at Tier 1), and the probability of an initial connection falls with grid distance. This gives "local" a spatial meaning.

### 4.2 Connections and topology classes

Any neuron may connect to any other, but only a budgeted subset of edges exists at any time (§5.4). This gives flexible global connectivity at a controlled cost.

For an edge j → i, let Δℓ = ℓ(i) − ℓ(j). Each edge has a direction and a span:

| Direction | Adjacent span (Δℓ within ±1) | Long-range span (2 or more layers apart) |
| --- | --- | --- |
| Forward (Δℓ > 0) | Forward-adjacent | Forward long-range |
| Backward (Δℓ < 0) | Backward-adjacent | Backward long-range |
| Lateral (Δℓ = 0) | Lateral | (not applicable) |

Example: an edge from (layer 1, row 1) to (layer 4, row 4) is forward long-range. The edge from (layer 4, row 4) back to (layer 1, row 1) is backward long-range. The two are independent edges with their own strengths, as v0.1 §2.5 required.

To ablate a mechanism, remove all edges of its class while keeping the total edge budget fixed.

Defaults:

- **No self-connections (i → i).** The leak term in §4.4 already gives each neuron a memory of its own state.
- **Signed weights.** Variant: separate excitatory and inhibitory populations (§7.2).

### 4.3 Mechanism taxonomy

v0.1 listed six mechanisms. They fall on independent axes, with neuron learning as a fourth:

| Axis | Mechanisms | Defined in |
| --- | --- | --- |
| Topology | Forward, backward, lateral, long-range (direction × span) | §4.2 |
| Connection plasticity | Fast (inference-time) and slow (training-time) strength changes | §5.2, §6.3 |
| Structural plasticity | Creating, promoting, consolidating, and removing edges | §5.1, §5.4 |
| Neuron learning | Per-neuron parameters | §6.2 |

Each mechanism can be switched off independently for ablation.

### 4.4 State update

All neurons update synchronously at each inner step t:

```
z_i(t)    = Σ_j s_ij(t) · x_j(t) + b_i + I_i(t)                            pre-activation
x_i(t+1)  = (1 − α) · x_i(t) + α · f(z_i(t))                               leaky update
s_ij(t)   = m_ij · w_ij + c_ij · h_ij(t)                                   effective strength
h_ij(t+1) = clip((1 − λ_h) · h_ij(t) + η_h · x_i(t+1) · x_j(t), ±h_max)    fast trace (Phase 4+)
```

- The sum runs over present edges into neuron i.
- m_ij is 1 for active and consolidated edges and 0 for potential edges. Potential edges therefore transmit only through their fast traces.
- I_i(t) is the external input. It is non-zero only for layer-1 neurons.
- f is the activation function (default tanh), α ∈ (0, 1] is the leak rate, and b_i is the bias.
- Before Phase 4, fast traces are off (h = 0) and there are no potential edges, so s_ij = w_ij.

In matrix form, x(t+1) = (1 − α)·x(t) + α·f(S(t)·x(t) + b + I(t)). Each inner step costs one sparse matrix-vector product.

### 4.5 Input and output

- **Input, default (drive).** Input enters as the additive term I(t) on layer-1 neurons. These neurons also integrate any feedback and lateral input they receive, so feedback can reshape the input representation.
- **Input, variant (clamp).** Layer-1 activations are fixed to the input. Edges into layer 1 then have no effect, so none are allocated in this mode.
- **Output.** A learned linear readout o = R·x_L + b_out maps the activations of layer L to class or token logits, followed by a softmax.

### 4.6 Inference on static inputs

For a static input such as an image:

1. Reset x and h to 0.
2. Apply the input for K inner steps.
3. Read the output after step K.

**Default:** fixed K, confirmed in Phase 2 (D29). **Variant:** adaptive halting, in the style of ACT and PonderNet (Graves 2016; Banino et al. 2021). Processing stops when ‖x(t+1) − x(t)‖ < ε or when a learned halting unit fires.

### 4.7 Inference on sequences

For a sequence of tokens (text):

1. Reset x and h to 0 at the start of a session.
2. For each token τ: set I from the token's embedding, run K inner steps, and read the logits for token τ + 1.
3. Carry x and h over to the next token; do not reset them between tokens.

With K = 1, ABPNN is a sparse, structured recurrent network. With K > 1, each token gets extra internal computation ("thinking steps").

A signal needs one inner step per edge it crosses. Within one token's K steps, the output therefore depends on that token only through paths of at most K edges. Long-range edges (layer 1 → layer L) are what make a small K workable. This is a concrete, testable role for the central design principle (H2).

### 4.8 Timescales

| Timescale | What changes | Mechanism |
| --- | --- | --- |
| Inner step | Activations x, fast traces h | §4.4 |
| Token step | External input I; readout | §4.7 |
| Session | Fast traces reset at the start | §4.7 |
| Training step | All learned parameters (§6) | Gradient descent |
| Structural update (every T_s training steps) | Permanence, edge states, edge set | §5.4 |
| Offline consolidation (LLM tier) | Slow weights and permanence, from replayed sessions | §8.4 |

### 4.9 Correctness invariants

These hold by construction and must be covered by automated tests (§12.4).

1. **MLP equivalence.** Take clamped input, only forward-adjacent edges, α = 1, and fast traces off. After L − 1 inner steps, layer L must equal the output of an MLP with the same weights, biases, and activation, to floating-point tolerance.
2. **Acyclic settling.** With only forward edges (adjacent and long-range), the state stops changing after L − 1 inner steps.
3. **Masking.** Absent edges carry no signal and receive no gradient. Potential edges have no slow weight.
4. **Budgets.** After every structural update, the number of edges with slow weights is at most E_max, and the number of potential edges is at most E_pot.
5. **Determinism.** The same configuration and seed reproduce the same results on the same hardware.

## 5. Connectivity and Plasticity

The network must balance adaptability with long-term knowledge retention.

### 5.1 Connection lifecycle

Every present edge has a permanence p ∈ [0, 1], and its state follows from p:

| State | Permanence | Transmits through | Notes |
| --- | --- | --- | --- |
| Absent | p < θ_remove | Nothing | No storage |
| Potential (temporary) | θ_remove ≤ p < θ_active | Fast trace only | Created by growth (§5.4) |
| Active | θ_active ≤ p < θ_cons | Slow weight and fast trace | Gains a slow weight, initialized to 0, on promotion |
| Consolidated | p ≥ θ_cons | Slow weight and fast trace | Protected (§5.5) |

This one variable covers every v0.1 connection type:

- A **temporary connection** is a potential edge. It becomes effective during processing as its fast trace builds up.
- It is **strengthened through repeated usefulness** as its permanence rises.
- It **becomes long-term** when it is promoted to active and then consolidated.
- It **weakens and is removed** when its permanence decays.
- **Initial edges** start active at p = p_init. They are not exempt from removal, but they must stay unhelpful for a sustained period before they are demoted. Variant: pin initial edges so they can never be removed.

Defaults: θ_remove = 0.1, θ_active = 0.5, θ_cons = 0.8, and p_init = 0.6. Edges created by growth start at p_new = 0.3.

Potential edges are created at structural updates and switch on during inference through their fast traces. **Variant:** create brand-new edges within a single inference, for example between the most co-active unconnected neurons. This costs a search over all neuron pairs at every step.

### 5.2 Fast plasticity (inference time)

Fast traces (§4.4) implement connection changes during processing:

- **Temporary strengthening.** When two neurons are active together, the edge between them strengthens within the session. The trace decays at rate λ_h, so the change is temporary.
- **Learned plasticity.** The plasticity coefficient c_ij and the Hebbian rate η_h are learned by gradient descent through the fast-trace dynamics, as in differentiable plasticity (Miconi et al. 2018). Training therefore learns which edges should be plastic, and how much.
- **Session memory.** Fast traces are per-session state, like activations, not parameters. They are the model's within-session memory.
- **Variant: neuromodulation.** A learned modulatory signal m(t) scales η_h, so plasticity rises when it is useful (Miconi et al. 2019).
- **At scale.** Fast traces cost memory for every edge in every sequence. At scale they may be limited to designated edges or neuron groups (§8.3).

### 5.3 Usefulness

**Default:** usefulness is a first-order estimate of how much the loss would rise if the edge were removed, smoothed across training steps:

```
u_ij ← EMA( | Σ_t s_ij(t) · ∂L/∂s_ij(t) | )
```

The sum runs over the inner steps of a training batch. The exponential moving average (EMA) uses decay 0.9 across training steps.

Variants to compare:

- |w_ij|
- |∂L/∂w_ij|
- Hebbian co-activation
- Fisher information

Absent edges are scored as growth candidates. The score is the gradient the edge would receive if it existed with strength 0, as in RigL (Evci et al. 2020): `g_ij = |Σ_t ∂L/∂z_i(t) · x_j(t)|`.

### 5.4 Structural updates (prune and grow)

Every T_s training steps:

1. **Update permanence.** Compare each present edge with the median usefulness of its group. There are two groups: potential edges, and edges with slow weights.
   - **Useful** (u ≥ median): p ← min(1, p + η_up).
   - **Not useful** (u < ε_u × median): p ← p − η_down · (1 − κ·p). The higher p already is, the more slowly it falls.
   - **Otherwise:** p is unchanged.
2. **Apply state changes.**
   - Edges crossing θ_active upward gain a slow weight, initialized to 0.
   - Edges falling below θ_active lose their slow weight.
   - Edges falling below θ_remove are removed.
3. **Enforce budgets.**
   - If edges with slow weights exceed E_max, demote the lowest-permanence non-consolidated ones to potential.
   - If potential edges exceed E_pot, remove the lowest-permanence ones.
4. **Grow.** Fill free potential slots with the absent edges that have the highest g_ij, adding at most ζ · E_max per update.
   - New edges start at p_new with c_ij = 0, so growth does not change the network's output until training adjusts them.
   - New edges are exempt from decay at their first permanence update.

At Tier 1, g_ij is computed for every absent edge. At scale, it is computed on a random sample of candidates.

**Variant:** grow edges in pairs (j → i and i → j together), so a new temporary connection is usable in both directions from the start.

Defaults: T_s = 100, η_up = 0.02, η_down = 0.05, ε_u = 0.1, κ = 0.9, and ζ = 0.05.

### 5.5 Memory preservation

Structural reorganization must account for catastrophic forgetting. Default mechanisms:

- **Protected learning rate.** A consolidated edge's slow-weight learning rate is scaled by (1 − κ_lr · φ), where φ = (p − θ_cons) / (1 − θ_cons). φ rises from 0 to 1 across the consolidated range. Default: κ_lr = 0.9.
- **Slow decay.** Permanence of high-p edges decays slowly (§5.4), which limits how quickly established pathways can weaken.
- **New pathways first.** New edges start as potential edges and must prove useful before they gain slow weights. New pathways can therefore develop without immediately overwriting old ones.

Variants:

- An EWC penalty anchored at consolidation time (Kirkpatrick et al. 2017).
- **Structural-change validation.** After each structural update in continual-learning runs, evaluate a small replay set from earlier tasks. Revert the update if retention drops by more than δ. This implements v0.1's requirement to test previously learned tasks after structural changes.

### 5.6 Reorganization on unfamiliar input

Reorganizing when the network meets unfamiliar information requires a novelty signal ν. Candidates:

- per-example loss relative to its running average (during training)
- output entropy (during inference)
- prediction error at layer 1 (in the predictive feedback mode, §7.2)

When ν exceeds a threshold, the growth cap ζ and the fast-plasticity rate are raised temporarily. This is off by default and is tested in Phase 5 (H7).

## 6. Learning Systems

The three learning systems own separate sets of parameters and can be enabled independently.

### 6.1 Objectives

- **Classification tasks:** cross-entropy on the readout.
- **Language and sequence tasks:** next-token cross-entropy (self-supervised).
- **LLM-style post-training** (instruction following, preference tuning) uses standard methods. It is out of scope until the gates in §10 are passed.

### 6.2 System A: neuron learning

Per-neuron parameters:

- the bias b_i
- variant: a per-neuron leak α_i
- variant: a feedback gain γ_i (§7.2)

The input embedding and the readout R are trained alongside. A neuron's incoming strengths belong to System B, not System A.

### 6.3 System B: connection learning

Per-edge parameters and state:

- slow weights w_ij, learned by gradient descent during training
- plasticity coefficients c_ij and the Hebbian rate η_h, learned by gradient descent
- fast traces h_ij, changed by the Hebbian rule during inference (§5.2)

System B therefore works on two timescales: training (slow weights) and inference (fast traces).

### 6.4 System C: structural learning

System C manages the per-edge permanence p_ij, the edge set, and the budgets, using the rule in §5.4. It uses the usefulness estimates produced by training but changes no strengths itself.

### 6.5 Training procedure (reference)

- **Gradient method.** Backpropagation through time (BPTT) through the computation:
  - static inputs: through the K inner steps
  - sequences: through a truncated window of tokens × K inner steps

  BPTT handles any edge set and is the reference that other learning rules are compared against.
- **Optimizer.** AdamW with gradient-norm clipping.
- **Feedback is not backpropagation.** Backward edges are part of the forward computation over time. Backpropagation is a training-time computation through that process. The two are separate, as v0.1 required.
- **Enabling order.** Systems are enabled in roadmap order:
  - System A and slow System B in Phases 1–3
  - fast System B in Phase 4
  - System C in Phase 5

### 6.6 Alternative learning rules (research track R2)

Local, biologically motivated rules are compared against the BPTT reference:

- predictive coding (Rao & Ballard 1999; Whittington & Bogacz 2017)
- equilibrium propagation (Scellier & Bengio 2017). Its standard form assumes symmetric weights, which conflicts with D3.

These rules are not on the critical path to the LLM goal. Gradient-based training is currently the only method that has been demonstrated at LLM scale.

## 7. Stability

### 7.1 Default safeguards

- Bounded activation (tanh) and leak α < 1.
- Signed weights, so inhibition is available. An all-excitatory recurrent network with Hebbian strengthening grows without bound.
- At initialization, rescale backward and lateral weights until the spectral radius of the effective strength matrix is at most 0.9.
- Fast traces decay and are clipped to ±h_max.
- Gradient-norm clipping and truncated BPTT.

Independent strengths for each direction (D3) give up the convergence guarantee that symmetric weights provide (Hopfield 1982). Stability must therefore be monitored, not assumed.

### 7.2 Feedback modes and other variants

How feedback and lateral signals combine with feedforward input is the main open design choice (Q7). Phase 2 compares three modes:

| Mode | Combination rule | Rationale |
| --- | --- | --- |
| Driving | All inputs are summed in z_i (§4.4). | Simplest. The default through Phase 1. |
| Modulatory (default from Phase 2, D28) | f(z_i) is replaced by f(z_i^drive) · (1 + γ_i · tanh(z_i^mod)), with γ_i in [0, 1). z^drive sums forward and input edges; z^mod sums backward and lateral edges. | Feedback adds context without overriding input, as top-down input does at cortical dendrites (Larkum 2013). |
| Predictive | Backward edges carry predictions, and neurons pass prediction errors forward (Rao & Ballard 1999). | Supplies v0.1's "predictions and corrections," and a novelty signal (§5.6). |

Other variants:

- Separate excitatory and inhibitory populations (Dale's principle).
- Per-neuron input normalization (homeostatic synaptic scaling; Turrigiano et al. 1998).
- Spectral-radius constraints during training.

### 7.3 Monitoring

Every run logs:

- activation norms
- the fixed-point residual ‖x(t+1) − x(t)‖ at each inner step
- oscillation (sign flips of the residual)
- the largest fast-trace magnitude
- the fraction of runs that diverged

A configuration that diverges in more than 1 of 5 seeds counts as unstable, whatever its accuracy.

## 8. Path to LLM-like Use

### 8.1 Target usage

The model takes text in and produces text out:

- It processes a conversation token by token and keeps the context in its state and fast traces.
- It generates replies by sampling one token at a time.
- Optionally, it keeps learning across sessions (§8.4).

Any architecture used this way also needs:

- large-scale self-supervised pretraining
- post-training for instruction following and safe behavior
- efficient batched inference
- broad evaluation

These needs are largely architecture-independent and can reuse standard methods. ABPNN's own risks are training efficiency, memory, and scaling (§8.3).

### 8.2 Language-model configuration

- **Tokenizer.** Byte-level (vocabulary of 256) at Tier 2: simple and free of external dependencies. Byte sequences are about 4× longer than subword sequences, so this trades simplicity for more sequential steps. Subword tokenization (BPE) is an open decision for Tier 3 and above (O11).
- **Input.** A learned token embedding drives layer 1 during the token's K inner steps (§4.7).
- **Output.** The readout produces next-token logits after the token's last inner step.
- **Memory.** Activations and fast traces carry across tokens within a session.
- **Inner steps.** Default K = 1 for pretraining efficiency. K = 2 and K = 4 are tested as thinking steps (H3) and compared with recurrent-depth models (Geiping et al. 2025).
- **Generation.** Sample the next token and feed it back as the next input.

### 8.3 Scaling challenges

#### Training parallelism (the central scaling risk)

Transformers train on all positions of a sequence in parallel, which is a main reason they replaced recurrent networks for language. ABPNN's nonlinear recurrence is sequential over tokens × inner steps. There are two candidate paths (decision O1, Phase 6):

- **Path S (sequential).** Keep full recurrence and parallelize across sequences only. This is simple and faithful to the design, but slow. LSTM language models with over a billion parameters were trained this way (Jozefowicz et al. 2016).
- **Path P (parallelizable).** Carry information between tokens only through state that is updated linearly, and compute each token's update without reading that same state in the same token. This is how Mamba-, RWKV-, and DeltaNet-style models train in parallel. It restricts where feedback can feed memory, which is a direct trade-off against the central design principle.

#### Other challenges

| Challenge | Why it matters | Candidate solutions |
| --- | --- | --- |
| Sparse computation on GPUs | GPUs are fast on dense blocks and slow on scattered individual connections. | Make neuron groups (for example, 64–128 neurons) the unit of connectivity and structural plasticity at scale, with dense computation inside each group (O2). |
| Fast-trace memory | Fast traces are per-sequence state: batch × edges × stored steps for BPTT. | Restrict fast traces to designated edges or groups. Store fast state as a small matrix updated by outer products, as in fast weight programmers (Schlag et al. 2021). |
| Recall from a fixed-size state | Efficient recurrent models trail attention on associative recall (Arora et al. 2023). | A larger fast-trace memory, or a hybrid with attention layers as a fallback (O9). |
| Inner-step cost | K inner steps multiply the compute per token. | Long-range edges, adaptive halting, and K = 1 for pretraining. |
| Per-edge overhead | Each edge stores several values (w, c, p, u), plus h for each sequence. Standard networks store one weight per connection. | Group-level permanence and usefulness at scale. |

### 8.4 Learning after deployment, and safety

Default design:

- **Within a session,** only fast traces change. They act as the model's context and reset when the session ends.
- **The shared model never learns live.**
  - With users' consent, logged sessions are filtered and consolidated offline ("sleep").
  - Consolidation updates slow weights and permanence through replay, similar to complementary learning systems (McClelland et al. 1995).
  - Each consolidation run must pass retention and safety evaluations before it is released as a versioned snapshot of weights and structure, with rollback.
- **Optional personal memory.** A user's fast state can be saved and restored at their next session. It is never merged into the shared model except through consolidation.

Rationale for this design:

- One user's session must not change the model's behavior for others.
- It limits data poisoning.
- It keeps every release reproducible and auditable.

Safety:

- Before any public use, apply standard post-training for helpful and harmless behavior, then red-team and evaluate the model.
- Self-modifying structure makes behavior harder to audit, so every structural change is logged (§12.3).

## 9. Evaluation Plan

### 9.1 Principles

- Compare both at a matched learned-parameter count and at matched compute (§9.3), and report both.
- Give baselines the same hyperparameter-tuning budget as ABPNN.
- Run at least 5 seeds at Tier 1 and 3 seeds at Tier 2 and above. Report mean ± standard deviation.
- Before running each hypothesis's experiment, pre-register its success margin in Phase 0.
- Ablate one mechanism at a time at a fixed edge budget.
- Record negative results in the decision log.

### 9.2 Baselines

| Baseline | Tiers | What it isolates |
| --- | --- | --- |
| MLP, with and without skip connections | 1 | The value of recurrence and feedback |
| Dense RNN or GRU, matched on parameters and compute | 1–2 | Whether ABPNN's structure beats generic recurrence |
| ABPNN with plasticity disabled | 1–3 | The value of fast and structural plasticity |
| Static random sparse network with the same edge count | 1 | The value of learned structure |
| SET or RigL dynamic sparse training | 1 | Structural plasticity vs. established methods |
| EWC; replay | 1–2 | Consolidation vs. established continual learning |
| Optional: fixed random strengths with a trained readout (reservoir) | 1 | A lower bound; v0.1's fixed-strength Phase 1 |
| Small Transformer | 1 (sequence tasks), 2–3 | The architecture behind current LLMs |
| Modern recurrent language model (Mamba- or DeltaNet-style) | 2–3 | The strongest recurrent alternative |
| Transformer fine-tuned on one domain after another | 2–3 | The current approach to continual learning in LLMs |

### 9.3 Compute accounting

- Count multiply-accumulate operations (MACs) per input or token. Include every inner step, every fast-trace update, and an amortized share of structural updates.
- Report wall-clock time and throughput (tokens per second) separately, since they depend on hardware and implementation.
- Example: at Tier 1 with K = 10, ABPNN uses about 10× the MACs of the parameter-matched MLP. The compute-matched comparison therefore needs a larger or iterated baseline.

### 9.4 Benchmark tiers

| Tier | Scale | Tasks | Primary metrics |
| --- | --- | --- | --- |
| 1 | 256 neurons | 8×8 digits (UCI / scikit-learn); occluded digits; split digits (5 tasks × 2 classes); associative recall; copy; parity | Accuracy; average accuracy and backward transfer (Lopez-Paz & Ranzato 2017); recall vs. sequence length |
| 2 | About 1–30M parameters | Byte-level TinyStories; text8 / enwik8; language modeling on one domain after another | Loss and bits per byte; sample quality; retention |
| 3 | About 10M–1B parameters | The same corpora at 3 or more model sizes; long-context recall; continual language learning | Loss-vs-compute curves; throughput |
| 4 | Billions | Standard LLM evaluation suites; instruction following; safety evaluations | Runs only after the scaling gates (§10) pass |

The Tier 1 tasks fit the prototype: an 8×8 digit has exactly 64 pixels, one per layer-1 neuron.

### 9.5 Hypotheses

Each hypothesis is tested against the baselines in §9.2 at matched parameters and compute, with margins fixed in Phase 0.

| ID | Hypothesis | Phase |
| --- | --- | --- |
| H1 | At a fixed edge budget, adding lateral and backward edges improves occluded-digit accuracy over forward-only ABPNN, the MLP, and the dense RNN. Prior evidence: Spoerer et al. 2017. | 1–2 |
| H2 | At a fixed edge budget, long-range edges improve accuracy, or reduce the inner steps needed to reach a given accuracy. | 1 |
| H3 | Accuracy rises with the number of inner steps K on harder inputs. Adaptive halting lowers the average K without losing accuracy. | 2, 6 |
| H4 | At matched parameters, fast traces improve associative recall over the same network without them. | 4 |
| H5 | Prune-and-grow under a fixed budget matches or beats a static sparse network and RigL at the same budget. | 5 |
| H6 | Permanence-based consolidation reduces forgetting on split digits compared with no protection, and is competitive with EWC. | 5 |
| H7 | Novelty-triggered growth speeds adaptation to a new task without increasing forgetting. | 5 |
| H8 | On byte-level TinyStories, at 30M parameters or fewer, ABPNN reaches validation loss within the pre-registered margin of a compute-matched Transformer. | 6 |
| H9 | Across 3 or more model sizes, ABPNN's loss-vs-compute curve is at least as steep as the Transformer's, so the gap does not widen with scale. | 8 |
| H10 | After training on domain A and then domain B, ABPNN retains more of A than a Transformer fine-tuned the same way at matched compute, while reaching comparable loss on B. | 7 |

## 10. Development Roadmap

Every phase ends with results recorded against its exit criteria. If a criterion fails, record a decision (revise, drop, or continue with a stated justification) rather than continuing silently.

### Phase 0: Foundations

- Review the literature to establish what has been tested and what remains novel (§14). Record the findings.
- Build the evaluation harness: Tier 1 datasets, metrics, seeds, and logging (§12.3).
- Implement the baselines: MLP, dense RNN/GRU, static sparse network, RigL, EWC, and a small Transformer.
- Pre-register the success margins for H1–H10.
- Resolve O3 (how gradients are implemented) and O4 (whether to prototype in Python).

**Exit:** the baselines reach their expected accuracy, and the harness produces comparable reports.

### Phase 1: Core recurrent engine

- Implement §4 with a fixed topology, without fast traces or structural plasticity, trained with BPTT.
- Pass all invariants in §4.9.
- Run topology ablations at a fixed budget: forward-adjacent only, then adding long-range, lateral, and backward edges, then all together.
- Optional: run the reservoir baseline (fixed random strengths, trained readout).

**Exit:** the invariants pass, and first-pass results for H1 and H2 are recorded.

### Phase 2: Feedback and iterative inference

- Add the stability safeguards and monitoring (§7).
- Compare the three feedback modes (§7.2).
- Sweep K, and add adaptive halting.

**Exit:**

- Training is stable in at least 4 of 5 seeds.
- Results for H1 and H3 are recorded.
- The default feedback mode and halting rule are chosen (O7, O8).

### Phase 3: Sequences and memory

- Implement the token × inner-step loop with carried state (§4.7) and truncated BPTT.
- Run copy, associative recall, and parity tasks, compared with the dense RNN/GRU and a small Transformer.

**Exit:** recall-vs-length curves are recorded, and ABPNN solves the tasks at every length the RNN baseline solves.

### Phase 4: Adaptive connections

- Add fast traces, plasticity coefficients, and potential edges (§5.1–5.2).

**Exit:** the H4 result is recorded, and the scope of fast traces is decided.

### Phase 5: Structural plasticity and consolidation

Implement (§5.3–5.6):

- permanence dynamics
- prune and grow under budgets
- consolidation
- the novelty trigger
- structural-change validation

**Exit:** results for H5–H7 are recorded. Edge counts stay within budget, and the rate of structural change falls over training.

### Phase 6: Small language models (scaling gate 1)

- Build the byte-level language model (§8.2), and ablate each mechanism individually.
- Compare against a Transformer and a modern recurrent language model at matched compute.
- Measure training throughput, and choose Path S or Path P (O1).

**Exit:** the H8 result is recorded. Proceed to Phase 7 only if H8 holds or a specific, recorded reason justifies continuing.

### Phase 7: Continual learning in language

- Train on one domain after another; test session memory and the offline consolidation loop (§8.4).

**Exit:** the H10 result is recorded.

### Phase 8: Scaling study (scaling gate 2)

- Implement on GPUs, using neuron groups if needed (O2).
- Train at least three model sizes and plot loss-vs-compute curves.

**Exit:** the H9 result is recorded, along with one decision: scale up, pivot to a hybrid (O9), or refine.

### Phase 9: Toward LLM-like use (conditional)

Only if gates 1 and 2 pass:

- larger-scale pretraining
- instruction and preference tuning
- safety evaluation
- serving with per-session state

### Research tracks (parallel, off the critical path)

- **R1. Asynchronous, event-driven processing (Q9).** Define the cost model first: synaptic events or wall-clock time. On CPUs and GPUs, asynchronous updates are unlikely to beat batched synchronous ones unless very few neurons are active at a time. Seed the update order so results reproduce.
- **R2. Local learning rules** (§6.6), compared against BPTT.
- **R3. Spiking (discrete-message) neurons**, compared against rate-based neurons.

## 11. Prototype Configuration (Tier 1)

These are starting values, not established optimal parameters. Sweep ranges are given where a value is a known sensitivity.

| Parameter | Default | Notes / sweep |
| --- | --- | --- |
| Layers L | 4 | |
| Neurons per layer | 64 | |
| Total neurons N | 256 | |
| Input | 8×8 digit, one pixel per layer-1 neuron, drive mode | Clamp variant |
| Output | Linear readout from layer 4 to 10 classes | |
| Activation f | tanh | |
| Leak α | 0.5 | {0.25, 0.5, 1.0}; 1.0 for the MLP-equivalence test |
| Feedback mode | Modulatory (D28) | Driving, predictive; spectral-radius constraint during training (§7.2) |
| Inner steps K | 10 | {3, 5, 10, 20}; fixed K, not adaptive halting (D29) |
| Slow-weight edge budget E_max | 12,288 (average fan-in 48) | Equals the weight count of a 64-64-64-64 MLP |
| Initial allocation | 50% forward-adjacent, 20% long-range (forward and backward), 15% lateral, 15% backward-adjacent | Ablations reallocate within the same budget |
| Potential-edge budget E_pot | 1,536 | Phase 4+ |
| Self-connections | None | |
| Weight sign | Signed | E/I variant (§7.2) |
| Initialization | Glorot uniform; backward and lateral weights rescaled until spectral radius ≤ 0.9 | |
| Fast traces | Off in Phases 1–3. From Phase 4: λ_h = 0.1, η_h learned (initial value 0.1), h_max = 1 | |
| Permanence | θ_remove = 0.1, θ_active = 0.5, θ_cons = 0.8, p_init = 0.6, p_new = 0.3 | Phase 5 |
| Structural update | T_s = 100, η_up = 0.02, η_down = 0.05, ε_u = 0.1, κ = 0.9, ζ = 0.05 | Phase 5 |
| Consolidation | κ_lr = 0.9 | Phase 5 |
| Optimizer | AdamW; learning rate 1e-3; weight decay 1e-4; gradient-norm clip 1.0; batch size 64 | |
| Seeds | At least 5 per configuration | |

## 12. Implementation

### 12.1 Language and libraries

- **C++** is the primary language, carried over from v0.1. Its rationale is still to be recorded (D18). The code is C++20, because LibTorch 2.12 requires it (D19).
- **Gradients (D19, resolves O3).** LibTorch, the PyTorch C++ API. It provides automatic differentiation, optimizers, and GPU support in one codebase. Hand-written BPTT was rejected: it is feasible at Tier 1 but becomes a liability once fast traces and language models are added.
- **Prototyping language (D20, resolves O4).** There is no separate Python prototype. Model, training, and evaluation code is C++; Python may be used for analysis and plots.
- **GPUs.** Tier 2 and above require GPUs (CUDA).

### 12.2 Data layout

- **Tier 1:**
  - Dense 256 × 256 arrays for w, c, p, u, and the edge-state mask. Each float array is 256 KB.
  - Per-sequence storage for h.
  - One matrix-vector product per inner step.
  - Avoid per-neuron objects with pointer-based connection lists. Layers are index ranges, and topology-class masks are precomputed.
- **Tier 2 and above.** Sparse (CSR) or block-sparse storage. The unit of connectivity at scale is decided in Phase 8 (O2).

### 12.3 Reproducibility and logging

- **Runs.** Every run is defined by a configuration file and a seed. It is logged with the code version (git commit), the metrics, and the stability metrics (§7.3).
- **Structural changes** are logged at every update: the edge, its old and new state, and its usefulness.
- **Checkpoints** include the edge structure and permanence, not just the weights.

### 12.4 Required tests

- All invariants in §4.9.
- A gradient check of BPTT against finite differences on a small network (N ≈ 8).
- A stability smoke test: activation norms stay bounded over 10,000 inner steps at initialization.

## 13. Engineering Risks

| Risk (v0.1 list, plus additions) | Default mitigation | Section |
| --- | --- | --- |
| Feedback instability; activation oscillations | Bounded activations, leak, spectral-radius initialization, monitoring | §7 |
| Training instability | Gradient clipping, truncated BPTT | §6.5, §7.1 |
| Conflicting signals | Signed, learned weights; comparison of feedback modes | §7.2 |
| Computational overhead | Long-range edges, adaptive halting, K = 1 for pretraining | §4.7, §8.2 |
| Connection proliferation | Fixed budgets and a growth cap | §5.4 |
| Memory consumption | Dense layout at Tier 1; restricted fast traces and group-level state at scale | §8.3, §12.2 |
| Catastrophic forgetting | Permanence protection, protected learning rate, structural-change validation, offline consolidation | §5.5, §8.4 |
| Scheduling of communication | Synchronous updates by default; asynchronous processing in research track R1 | §4.4, §10 |
| Sequential training (new) | Path S vs. Path P decision | §8.3 |
| GPU inefficiency of sparse connectivity (new) | Neuron groups as the unit of connectivity | §8.3 |
| Drift or poisoning after deployment (new) | No live learning on the shared model; validated offline consolidation | §8.4 |

## 14. Relationship to Existing Research

ABPNN combines and extends existing ideas. It does not claim that its individual components are unprecedented.

| Area | Relevance to ABPNN | Starting references |
| --- | --- | --- |
| Transformers and attention | The LLM baseline. Attention acts as input-dependent temporary connections. | Vaswani 2017; Schlag 2021; Ramsauer 2021 |
| Scaling laws | How architectures are compared at scale | Kaplan 2020; Hoffmann 2022 |
| Recurrent and state-space language models | Evidence that recurrence scales when training can be parallelized; known limits on recall | Peng 2023; Gu & Dao 2023; Beck 2024; De 2024; Yang 2024; Arora 2023; Jozefowicz 2016 |
| Fast weights and differentiable plasticity | Inference-time connection plasticity (§5.2) | Ba 2016; Miconi 2018, 2019 |
| Test-time learning and neural memory | Learning during inference; the closest work to learning after deployment | Sun 2024; Behrouz 2025 |
| Adaptive computation and recurrent depth | Inner steps per input or token | Graves 2016; Dehghani 2019; Banino 2021; Geiping 2025 |
| Conditional computation | Sparse activation; routing as dynamic connectivity | Shazeer 2017; Fedus 2022 |
| Continual learning | Memory preservation (§5.5) | Kirkpatrick 2017; Zenke 2017; Rusu 2016; Lopez-Paz & Ranzato 2017; McClelland 1995 |
| Dynamic sparse training and structural plasticity | Prune and grow (§5.4) | Mocanu 2018; Evci 2020; Bellec 2018; Frankle & Carbin 2019; Stanley & Miikkulainen 2002 |
| Synaptic permanence | The connection lifecycle (§5.1) | Hawkins & Ahmad 2016 |
| Predictive coding and iterative inference | Backward communication; settling | Rao & Ballard 1999; Whittington & Bogacz 2017; Scellier & Bengio 2017; Bai 2019; Spoerer 2017 |
| Adaptive Resonance Theory | Top-down feedback, and new categories for unfamiliar input; the stability–plasticity dilemma | Carpenter & Grossberg 1987 |
| Hopfield networks and reservoir computing | Recurrent dynamics, convergence, fixed random recurrence | Hopfield 1982; Jaeger 2001 |
| Network wiring studies | How topology affects performance, including long-range edges | Xie 2019; You 2020 |
| Residual and skip connections; recurrent networks | Forward long-range edges; recurrence | He 2016; Hochreiter & Schmidhuber 1997 |
| Synaptic plasticity and homeostasis | Hebbian rules and their stabilization | Oja 1982; Turrigiano 1998 |
| Biologically inspired dendritic computation | The modulatory feedback mode (§7.2) | Poirazi 2003; Larkum 2013 |
| Spiking and neuromorphic networks | Asynchronous processing and discrete messages (R1, R3) | Maass 1997 |
| Graph neural networks | Message passing as an implementation pattern | Gilmer 2017 |
| Neural architecture search | Searching for a topology at design time, as opposed to ABPNN's plasticity during the network's life | Zoph & Le 2017 |

**What may be novel (to verify in Phase 0):** the combination of:

1. neuron-level connectivity in any direction and span
2. inference-time Hebbian plasticity, including fast-only temporary edges
3. permanence-governed structural plasticity with consolidation

evaluated together as a general sequence and language model against compute-matched Transformers and modern recurrent models.

**Phase 0 first pass (2026-12-02):** no prior model combining all three was found. Close prior work exists for each pair: differentiable plasticity (Miconi 2018, 2019), budgeted rewiring for continual learning (NISPA, Gurbuz & Dovrolis 2022), and rewiring in recurrent networks (Bellec 2018; Liu 2021). Details, follow-up items, and consequences for H1, H4, H5, and H6 are in `docs/phase0/literature_review.md`.

## 15. Decision Log

Status meanings:

- **Adopted:** binding until changed through this log.
- **Default:** implemented first and tested against the listed variants.
- **Open:** must be decided and recorded at the stated point.

| ID | Decision | Status | Rationale | Recorded |
| --- | --- | --- | --- | --- |
| D1 | Time-stepped recurrent dynamics (§4) | Adopted | Required by backward and lateral edges | 2026-12-01 |
| D2 | Layers are coordinates, not restrictions | Adopted | Follows from v0.1 §2.4 | 2026-12-01 |
| D3 | A bidirectional connection is two directed edges with independent parameters and lifecycles | Default | v0.1 §2.5; the simplest general form | 2026-12-01 |
| D4 | Synchronous updates | Default | Reproducible and efficient on standard hardware; asynchronous processing in R1 | 2026-12-01 |
| D5 | Continuous (rate-based) signals | Default | Trainable with BPTT; spiking in R3 | 2026-12-01 |
| D6 | Signed weights | Default | Inhibition is needed for stability; E/I variant | 2026-12-01 |
| D7 | No self-connections | Default | The leak already gives each neuron a memory of its own state | 2026-12-01 |
| D8 | Permanence-based connection lifecycle (§5.1) | Default | One mechanism for all v0.1 connection types | 2026-12-01 |
| D9 | Initial edges start active and can be removed | Default | Resolves the v0.1 conflict; pinned variant | 2026-12-01 |
| D10 | BPTT as the reference training method | Default | Works for any topology; local rules in R2 | 2026-12-01 |
| D11 | Usefulness is a first-order estimate of loss change | Default | Established pruning criterion | 2026-12-01 |
| D12 | Prune and grow under fixed budgets | Default | Controls cost; matches dynamic sparse training practice | 2026-12-01 |
| D13 | Fast Hebbian traces implement inference-time plasticity and temporary edges | Default | Differentiable plasticity is trainable end to end | 2026-12-01 |
| D14 | Long-term goal: an LLM-like general-purpose system | Adopted | Set by the project owner | 2026-12-01 |
| D15 | Next-token prediction for language | Default | Standard self-supervised objective | 2026-12-01 |
| D16 | Byte-level tokenizer at Tier 2 | Default | Simple and dependency-free | 2026-12-01 |
| D17 | No live learning on the shared model; offline consolidation | Default | Isolation between users, safety, reproducibility (§8.4) | 2026-12-01 |
| D18 | C++ as the primary language | Adopted | Carried over from v0.1; rationale to be recorded | v0.1 |
| D19 | Gradients via LibTorch (PyTorch C++ API) 2.12 or later; the code is C++20, which LibTorch requires | Adopted | Automatic differentiation for any recurrent or plastic computation, built-in optimizers, and a CUDA path for Tier 2+, all in C++ (D18). Hand-written BPTT would have to be re-derived for every new mechanism. | 2026-12-02 |
| D20 | No separate Python prototype; model, training, and evaluation code is C++, and Python is used only for analysis | Adopted | D18 makes C++ binding. LibTorch mirrors the PyTorch API, so a prototype would save little time, and one codebase avoids divergence. Cost: no `torch.compile` and a smaller ecosystem. | 2026-12-02 |
| D21 | Tier 1 digits: full UCI optdigits (3,823 training and 1,797 test images by different writers), with a 15% class-stratified validation split from the training file | Default | scikit-learn's 1,797-image copy is the UCI test file alone, which would leave no independent test set | 2026-12-02 |
| D22 | Split digits are evaluated task-incrementally (primary); class-incremental is secondary | Default | The standard primary setting (van de Ven & Tolias 2019). Class-incremental, where unprotected networks forget almost everything, is reported alongside. | 2026-12-02 |
| D23 | The success margins and decision rules for H1–H10 in `docs/phase0/preregistration.md` are confirmed unchanged | Adopted | Confirmed by the project owner before any hypothesis experiment ran | 2026-12-03 |
| D24 | Topology ablations remove edge classes and rescale the remaining classes' §11 weights proportionally, at the same E_max. A class that would exceed its possible edges is filled, and the excess goes to the other enabled classes. | Default | Keeps every ablation at the same budget without a hand-picked allocation. Exception: H2's pre-registered comparator moves the long-range share to forward-adjacent edges only. | 2026-12-03 |
| D25 | H1's MLP comparator is run both parameter-matched (64-64-64-64) and compute-matched (64-230-230-230, 122,820 MACs per image vs. ABPNN's 123,520) | Default | Required by pre-registration rule 4, because the parameter-matched MLP uses about 10× less compute than ABPNN at K = 10 | 2026-12-03 |
| D26 | Tuning budget (rule 3) is implemented as a `tune` sweep over learning rates {3e-4, 1e-3, 3e-3}. For each model, the rate with the best mean validation accuracy is selected, and only that variant's test results enter a comparison. The grid is extended to 1e-2 from Phase 3 on by D30. | Default | The same budget for every model in a comparison, with selection that never looks at test data | 2026-12-03 |
| D27 | After Phase 1's negative H1 result, continue to Phase 2 as planned, retesting H1 there with the same margins. Report it as a second test and keep both results. | Default | In Phase 1, training drove the spectral radius from 0.9 to about 2.8, so the feedback network had not settled at readout (residual 0.135, 11% of neurons oscillating). Phase 2's planned safeguards and feedback modes address exactly that. Dropping feedback now would test only its unstable form. | 2026-12-03 |
| D28 | Resolves O7: modulatory feedback (§7.2) is the default for new configurations. The spectral constraint during training stays available but off by default. The code's default for `model.feedback` stays `driving`, so earlier configurations keep their meaning; new configurations set the mode explicitly. | Default | Selected by Phase 2's pre-committed rule 1 on validation data: 95.94% validation accuracy, 0.87 points ahead of the next of five designs, with no run diverging. The constraint made driving and predictive feedback settle (residual about 0.02) without changing their accuracy. | 2026-12-03 |
| D29 | Resolves O8: fixed K stays the default. Residual-threshold halting stays available at evaluation. | Default | Pre-committed rule 5: H3(b) is not supported. At the selected threshold, halting saved 1% of inner steps. The residual rises for the first few steps, so the rule needs a minimum step count before it is retested (Phase 6). | 2026-12-03 |
| D30 | From Phase 3 on, the learning-rate grid of the tuning budget (pre-registration rule 3, D26) is {3e-4, 1e-3, 3e-3, 1e-2}. It is the same for every model in a comparison and fixed before the runs: a selection of 1e-2 is reported as an edge selection, and the grid is not extended during a comparison. A variant that diverges or fails in more than 1 of 5 seeds is never selected (rule 6). Phase 1–2 verdicts stand as recorded. | Adopted | 19 of 22 tuned configurations in Phases 1–2 selected 3e-3, the top of the old grid. 1e-2 continues its half-decade spacing, so the optimum is bracketed. 3e-4 stays because the compute-matched MLP selected it. Higher rates also push free feedback toward instability (Phase 2), so selection must exclude unstable variants. Before this entry, selection averaged only the finished runs; no Phase 0–2 run diverged, so no recorded selection changes. | 2026-12-03 |

### Hypothesis verdicts

Each verdict uses the confirmed rules (D23). The exact commands and outputs are in `docs/phase1/verdicts.txt` and `docs/phase2/verdicts.txt`. Details are in each phase's `README.md`.

| Date | Hypothesis | Test | Result |
| --- | --- | --- | --- |
| 2026-12-03 | H1, first test (Phase 1) | Full ABPNN on occluded digits, 90.82 ± 1.03%, against forward-only ABPNN, MLP, compute-matched MLP, RNN, and GRU; superiority with a +1.0-point margin against each | **Not supported.** Differences: −0.31, −1.06, −1.91, +0.03, and −1.38 points. |
| 2026-12-03 | H2, primary | Full vs. no-long-range topology at K = 3, clean digits; superiority with a +2.0-point margin | **Supported** (+86.05 points), but by construction. Without long-range edges, drive-mode input cannot reach layer 4 in 3 steps, so the comparator is at chance. This was noted before the runs. |
| 2026-12-03 | H2, secondary | The same comparison at K = 10; +0.5-point margin | **Not supported** (−0.21 points) |
| 2026-12-03 | H1, second test (Phase 2, D27) | The design selected by Phase 2 rule 1 (modulatory feedback), 91.78 ± 0.59%, against the same five Phase 1 comparator runs; superiority with a +1.0-point margin against each | **Not supported.** Differences: +0.65 (p = 0.034), −0.10, −0.96, +0.99 (p = 0.025), and −0.42 points. |
| 2026-12-03 | H3(a) | Modulatory ABPNN trained at K = 20 vs. K = 5 on occluded digits (+1.0-point margin), and the interaction with clean digits (one-sided p < 0.05) | **Not supported.** K = 20 minus K = 5: −0.86 points on occluded digits. Interaction: −1.39 points. |
| 2026-12-03 | H3(b) | Residual-threshold halting at ε\* = 0.01 (chosen on validation) vs. fixed K = 20 on occluded digits: non-inferior accuracy (0.5-point margin) and at least 25% fewer inner steps | **Not supported.** Accuracy is non-inferior (+0.01 points), but mean steps fell only 1.0%, to 19.80. |

### Open decisions

| ID | Question | Decide by |
| --- | --- | --- |
| O1 | Training-parallelism path: S (sequential) or P (parallelizable) | Phase 6 |
| O2 | Unit of connectivity at scale: neuron or neuron group | Phase 8 |
| O3 | How gradients are implemented: LibTorch or hand-written | Resolved 2026-12-02: D19 |
| O4 | Whether to prototype in Python before C++ | Resolved 2026-12-02: D20 |
| O5 | Asynchronous processing | Research track R1 |
| O6 | Spiking vs. rate-based neurons | Research track R3 |
| O7 | Feedback mode: driving, modulatory, or predictive | Resolved 2026-12-03: D28 |
| O8 | Fixed K or adaptive halting | Resolved 2026-12-03: D29 |
| O9 | A hybrid with attention layers as a fallback | Phase 8 |
| O10 | Topographic rows | Phase 1 (as a variant) |
| O11 | Tokenizer at Tier 3 and above | Phase 8 |

### Resolution of v0.1 "Still Undecided" items

| v0.1 question | v0.2 resolution |
| --- | --- |
| Whether neurons should operate asynchronously | D4, O5 |
| How often neurons should update | Every inner step; K steps per input or token (§4.6–4.7) |
| Whether connections transmit continuously or through discrete messages | D5, O6 |
| How signals should be weighted and combined | Weighted sums; lateral and backward signals scale the forward drive by default (modulatory mode, D28) |
| How connection usefulness should be measured | D11 (§5.3) |
| How structural changes should be coordinated | Periodic structural updates under budgets (§5.4) |
| Which learning algorithms should control the three learning systems | D10, D12, D13 (§6) |

## 16. Instructions for Future Development

Treat this document as the foundational specification for the ABPNN project.

When continuing development:

- Preserve the core architectural principles (§1.1 and the central design principle below). If experiments under §9 contradict one, record the evidence and the change in §15. Do not silently drop the principle, and do not keep it against the evidence.
- Respect decision statuses. Implement Default choices first. Never decide an Open question silently; record the decision in §15.
- Distinguish established research from proposed innovations, with citations.
- Do not assume that a proposed feature improves performance without testing. Test every mechanism by ablation against the baselines in §9.2.
- Develop small experimental implementations before scaling. Do not pass a scaling gate without its evidence.
- Keep neuron learning, connection learning, and structural learning separate, both conceptually and in code and experiments.
- Give baselines the same tuning budget as ABPNN, and report negative results.
- Log every experiment as described in §12.3.
- Prioritize stability, memory retention, and computational efficiency.
- Update this document and its changelog as decisions are finalized.

**Central design principle:**

A neuron should not be restricted to communicating only with its immediate neighbors or waiting for information to travel sequentially through layers. The network should be able to establish, adapt, and reorganize communication pathways throughout its entire structure while processing information.

**What the principle means in practice:**

- Any neuron may hold a direct edge to any other.
- A signal crosses any edge in one inner step, whatever the layer distance.
- The edge set and strengths can change during inference (fast traces) and over training (permanence and structural updates).

## References

These are starting points, to be verified and expanded in the Phase 0 literature review.

- Arora, S. et al. (2023). Zoology: Measuring and Improving Recall in Efficient Language Models.
- Ba, J. et al. (2016). Using Fast Weights to Attend to the Recent Past.
- Bai, S., Kolter, J. Z. & Koltun, V. (2019). Deep Equilibrium Models.
- Banino, A., Balaguer, J. & Blundell, C. (2021). PonderNet: Learning to Ponder.
- Beck, M. et al. (2024). xLSTM: Extended Long Short-Term Memory.
- Behrouz, A., Zhong, P. & Mirrokni, V. (2025). Titans: Learning to Memorize at Test Time.
- Bellec, G. et al. (2018). Deep Rewiring: Training Very Sparse Deep Networks.
- Carpenter, G. A. & Grossberg, S. (1987). A Massively Parallel Architecture for a Self-Organizing Neural Pattern Recognition Machine.
- De, S. et al. (2024). Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models.
- Dehghani, M. et al. (2019). Universal Transformers.
- Eldan, R. & Li, Y. (2023). TinyStories: How Small Can Language Models Be and Still Speak Coherent English?
- Evci, U. et al. (2020). Rigging the Lottery: Making All Tickets Winners.
- Fedus, W., Zoph, B. & Shazeer, N. (2022). Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity.
- Frankle, J. & Carbin, M. (2019). The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks.
- Geiping, J. et al. (2025). Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach.
- Gilmer, J. et al. (2017). Neural Message Passing for Quantum Chemistry.
- Graves, A. (2016). Adaptive Computation Time for Recurrent Neural Networks.
- Gu, A. & Dao, T. (2023). Mamba: Linear-Time Sequence Modeling with Selective State Spaces.
- Hawkins, J. & Ahmad, S. (2016). Why Neurons Have Thousands of Synapses, a Theory of Sequence Memory in Neocortex.
- He, K. et al. (2016). Deep Residual Learning for Image Recognition.
- Hochreiter, S. & Schmidhuber, J. (1997). Long Short-Term Memory.
- Hoffmann, J. et al. (2022). Training Compute-Optimal Large Language Models.
- Hopfield, J. J. (1982). Neural Networks and Physical Systems with Emergent Collective Computational Abilities.
- Jaeger, H. (2001). The "Echo State" Approach to Analysing and Training Recurrent Neural Networks.
- Jozefowicz, R. et al. (2016). Exploring the Limits of Language Modeling.
- Kaplan, J. et al. (2020). Scaling Laws for Neural Language Models.
- Kirkpatrick, J. et al. (2017). Overcoming Catastrophic Forgetting in Neural Networks.
- Larkum, M. (2013). A Cellular Mechanism for Cortical Associations: An Organizing Principle for the Cerebral Cortex.
- Lopez-Paz, D. & Ranzato, M. (2017). Gradient Episodic Memory for Continual Learning.
- Maass, W. (1997). Networks of Spiking Neurons: The Third Generation of Neural Network Models.
- McClelland, J. L., McNaughton, B. L. & O'Reilly, R. C. (1995). Why There Are Complementary Learning Systems in the Hippocampus and Neocortex.
- Miconi, T., Clune, J. & Stanley, K. O. (2018). Differentiable Plasticity: Training Plastic Neural Networks with Backpropagation.
- Miconi, T. et al. (2019). Backpropamine: Training Self-Modifying Neural Networks with Differentiable Neuromodulated Plasticity.
- Mocanu, D. C. et al. (2018). Scalable Training of Artificial Neural Networks with Adaptive Sparse Connectivity Inspired by Network Science.
- Oja, E. (1982). Simplified Neuron Model as a Principal Component Analyzer.
- Peng, B. et al. (2023). RWKV: Reinventing RNNs for the Transformer Era.
- Poirazi, P., Brannon, T. & Mel, B. W. (2003). Pyramidal Neuron as Two-Layer Neural Network.
- Ramsauer, H. et al. (2021). Hopfield Networks Is All You Need.
- Rao, R. P. N. & Ballard, D. H. (1999). Predictive Coding in the Visual Cortex: A Functional Interpretation of Some Extra-Classical Receptive-Field Effects.
- Rusu, A. A. et al. (2016). Progressive Neural Networks.
- Scellier, B. & Bengio, Y. (2017). Equilibrium Propagation: Bridging the Gap between Energy-Based Models and Backpropagation.
- Schlag, I., Irie, K. & Schmidhuber, J. (2021). Linear Transformers Are Secretly Fast Weight Programmers.
- Shazeer, N. et al. (2017). Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer.
- Spoerer, C. J., McClure, P. & Kriegeskorte, N. (2017). Recurrent Convolutional Neural Networks: A Better Model of Biological Object Recognition.
- Stanley, K. O. & Miikkulainen, R. (2002). Evolving Neural Networks through Augmenting Topologies.
- Sun, Y. et al. (2024). Learning to (Learn at Test Time): RNNs with Expressive Hidden States.
- Turrigiano, G. G. et al. (1998). Activity-Dependent Scaling of Quantal Amplitude in Neocortical Neurons.
- Vaswani, A. et al. (2017). Attention Is All You Need.
- Whittington, J. C. R. & Bogacz, R. (2017). An Approximation of the Error Backpropagation Algorithm in a Predictive Coding Network with Local Hebbian Synaptic Plasticity.
- Xie, S. et al. (2019). Exploring Randomly Wired Neural Networks for Image Recognition.
- Yang, S., Kautz, J. & Hatamizadeh, A. (2024). Gated Delta Networks: Improving Mamba2 with Delta Rule.
- You, J. et al. (2020). Graph Structure of Neural Networks.
- Zenke, F., Poole, B. & Ganguli, S. (2017). Continual Learning Through Synaptic Intelligence.
- Zoph, B. & Le, Q. V. (2017). Neural Architecture Search with Reinforcement Learning.

---

*End of Version 0.2 (draft)*
