# Person B — Online Graph Memory and Graph Experiments

**Project:** Graph-Based Memory for Robust Test-Time Adaptation of Vision-Language Models  
**Primary owner:** Person B — Ife (graph-method lead)  
**Shared agreement:** [README.md](README.md), especially **Section 6: Shared experimental contract**. It defines the common model, data stream, online restrictions, memory cap, and evaluation policy. Do not implement an independent incompatible evaluation pipeline.

## Read first: your role and the repositories

**You are Person B (Ife). You own the *entire graph implementation*: graph storage, edges, online updates, retrieval, direct-neighbor equivalence check, and true relational aggregation. Person A does not build a minimal graph.**

| Repo | What you use it for | What you should do |
| --- | --- | --- |
| **[VLMExperiment](https://github.com/himccoder/VLMExperiment)** | **Where your code goes** | Implement graph memory as a swappable adapter on branch `graph-memory` |
| **Person A's frozen feature + runner interface in VLMExperiment** | **Shared implementation dependency** | Consume exactly the same frozen CLIP embeddings, pseudo-label policy, stream and evaluator; prototype on synthetic feature vectors until it exists |
| **[ECALP](https://github.com/Yushu-Li/ECALP)** | **Research/reference code for graph-related adaptation** | Read graph construction and label-propagation ideas; **not** a requirement to copy or run ECALP wholesale |
| **[ZLaP](https://github.com/vladan-stojnic/ZLaP)** | **Research/reference code for graph propagation** | Read how graph weights and propagation can be formulated; adapt concepts to *our online historical memory* |
| **[TTA-VLM](https://github.com/TomSheng21/tta-vlm)** | **Integration reference, not your own baseline project** | Understand Person A's input/output conventions; do **not** maintain your own CLIP or TDA fork |
| **[Döbler TTA](https://github.com/mariodoebler/test-time-adaptation)** | **Optional protocol reading** | No integration needed for the first prototype |

**Deliverables you build, in this order:**

1. **Graph memory itself:** Each stored image is a node; edges connect similar historical nodes. Support insert, delete/FIFO, neighbor retrieval, sparse adjacency, and timing.
2. **Direct-neighbor graph control:** For the same query and stored records, return exactly Person A's **flat kNN** result. This tests that you both agreed on features, ranking, pseudo-labels, weights and fusion. It is a **control**, not proof graphs help.
3. **Relational graph approach:** Use edges *between* historical nodes, e.g., two-hop propagation. This is the **main scientific treatment** to compare with the flat cache.
4. **Graph ablations:** Only after (2) and (3) work, test topology, `k`, hop depth, confidence weighting, pseudo-label noise sensitivity, and efficiency.

**Why A's kNN is not a graph:** A retrieves the top-k *independent records* each time. B explicitly maintains a graph of relationships among records and uses those relationships to alter evidence. Both can retrieve kNN, but only B maintains and studies historical edges.

**Research caution:** Graph label propagation is not wholly new (ECALP/ZLaP already exist). Our possible contribution is a controlled analysis of **evolving online graph memory**, equal-memory flat controls, reliability under pseudo-label noise, and runtime tradeoffs. Do not claim novelty just from drawing kNN edges.

---

## 1. Your mission

Build an **evolving graph over previously seen, unlabeled test images** and determine whether the **connections among stored examples** provide useful information beyond the same examples in a flat k-nearest-neighbor (kNN) cache.

Start with the **simplest correct graph** and progress to a relational variant only after the common pipeline works. A graph with one-hop weighted voting may behave just like a flat cache; this is an important control, not a novel result by itself.

**Research contribution:** Understand when online graph relationships help, how pseudo-label errors spread across edges, and whether local graph retrieval remains efficient.

## 2. What the graph represents

**Each image-memory node** should store:

- Stable sample ID and arrival time/stream position.
- L2-normalized frozen CLIP image embedding (shared with Person A).
- Frozen CLIP pseudo-label (v1: top-1 predicted class, **never** ground truth).
- Frozen CLIP confidence or score vector, if part of the agreed shared state.
- Optional graph-only metadata, excluding any ground-truth information.

**Each graph edge** should represent a declared similarity between two stored nodes. v1 uses cosine similarity on normalized CLIP image features. Build up to `k=10` nearest-neighbor edges as the initial pilot; compare directed/symmetrized/mutual kNN only as explicit variants with logged settings.

**The query is not already in the graph.** At test step `t`, find links from the current image feature to *historical* memory nodes, compute the prediction, log it, and only then insert the current image and update graph edges.

## 3. Deliverables (in priority order)

### B1. Implement a graph-memory adapter using the shared contract

- [ ] Read and implement the same `reset(num_classes)`, `predict(feature, clip_logits)`, and `update(sample_id, feature, clip_logits)` interface as Person A.
- [ ] Use Person A's feature vectors/class order; do not create your own CLIP checkpoint, prompts, dataset loader, or prediction evaluator.
- [ ] Support an **empty graph**: return unmodified zero-shot CLIP scores.
- [ ] Store prior test nodes only; use the shared global FIFO maximum of 2,048 nodes for the first matched experiment.
- [ ] Use the same admission policy and same frozen CLIP pseudo-label as the matched flat cache: admit every historical sample; no confidence threshold in the first comparison.
- [ ] Evict the oldest node when full and remove or rebuild all affected edges; never leave dangling references.
- [ ] Make the graph query work deterministically for a fixed sample order and configuration.

**Output:** graph method can be plugged into Person A's evaluator without modifying the evaluation loop.

### B2. Build the simplest graph: cosine kNN

- [ ] Normalize node vectors (or verify they were normalized upstream).
- [ ] Compute cosine similarity between a newly admitted node and the current memory; keep a declared number `k` of neighbors.
- [ ] Define precisely how edges are directed or symmetrized, whether self-loops are allowed (suggested: **no**), and how ties are broken (e.g., stable sample ID).
- [ ] Use nonnegative adjacency weights for propagation; e.g., `max(0, cosine_similarity)` or a positive affinity kernel. Record the choice and handle nodes with zero valid degree safely.
- [ ] Implement retrieval of the query's nearest stored images using only prior nodes. Initially, use exact nearest-neighbor search; approximate search is optional and should have an accuracy/latency comparison.
- [ ] Log edge count, average degree, isolated-node rate, and graph construction/update time.

**Important engineering point:** a dense all-pairs graph grows as O(M^2) in memory. With a capped memory of size M, use a sparse kNN adjacency and local computations. A straightforward exact neighbor search can be O(M·d) per new query; that is acceptable for a pilot, but should be measured.

### B3. Add the direct-neighbor control (graph one-hop)

- [ ] Retrieve exactly the same k neighbors Person A's flat cache retrieves, with the same similarity transform/weight normalization.
- [ ] Aggregate exactly the same cached pseudo-labels into a memory class distribution.
- [ ] Use the same mixing coefficient and scoring function as the flat cache.
- [ ] Verify that **direct-neighbor graph predictions equal flat-kNN predictions** within floating-point tolerance under the same memory state.

**Why this matters:** If these predictions differ, the experiment may be accidentally comparing different features, neighbor selection, label values, weighting, or fusion—not graph structure.

### B4. Introduce the actual relational operation (key hypothesis H1)

A simple candidate is **two-hop propagation through past-memory edges**. With normalized query-to-memory weights `a`, historical memory label matrix `Y`, and a row-normalized graph transition matrix `P`, compare:

```text
flat / graph-direct:  p_memory = a @ Y
relational graph:    p_memory = (1 - rho) * (a @ Y) + rho * (a @ P @ Y)
final prediction:    p_final  = (1 - lambda) * p_clip + lambda * p_memory
```

Here `p_clip = softmax(clip_logits)`, `Y` is the set of one-hot **pseudo-labels**, `lambda` is a shared CLIP-memory mixing coefficient, and `rho` controls how much information comes from relationships among the past nodes. **These are proposed formulas**, also specified in the shared README; they are not a claim of having implemented or tuned the method. Approve and commit the shared config with Person A before running E2.

- [ ] For `rho=0`, the relational graph must reduce exactly to the direct-neighbor/flat baseline.
- [ ] For an empty graph or a graph with no valid neighbor weights, fall back to zero-shot CLIP.
- [ ] Guard against probability sums drifting from 1; handle zero-degree nodes and evicted node references.
- [ ] Evaluate `rho>0` only after implementing and passing the `rho=0` equivalence test.
- [ ] Compare at least one small hop depth with the one-hop control; do not assume more hops are automatically better. Over-smoothing and pseudo-label error diffusion are plausible failure modes.

Optional later methods: confidence-weighted transitions, multi-step random-walk propagation, or explicit class-text prototype nodes. If adding text prototype nodes, **exclude fixed prototypes from the stored-image memory count and report their extra computation**. Treat a class-prototype model as a separate variant.

### B5. Study graph design choices (hypotheses H2 and H3)

**Topology ablation — after E2 works**

- [ ] Directed kNN versus mutual kNN (or symmetrized kNN).
- [ ] Direct edges versus two-hop/multi-hop aggregation.
- [ ] Neighborhood size: try `k` values such as `5, 10, 20` without changing other factors.

**Pseudo-label noise — controlled test**

- [ ] Observe performance when the frozen CLIP makes natural pseudo-label mistakes.
- [ ] Collaborate with Person A on paired synthetic noise experiments: corrupt a known fraction of **stored pseudo-labels only**, using the same corruption mask for flat and graph methods.
- [ ] Add confidence-aware admission or edge weighting as a distinct version. Pair it with an equivalent confidence-aware flat-cache control; otherwise you cannot attribute gains specifically to edges.
- [ ] Inspect class mixing across neighborhoods using **offline evaluator-only** ground truth; do not allow graph construction to see the diagnostic labels.

**Efficiency test**

- [ ] Log query-neighbor search time, graph maintenance time, propagation time, number of nodes/edges, memory footprint, and end-to-end per-image latency.
- [ ] Record performance with the graph memory near-empty and near-full; startup/early-stream behavior can differ.
- [ ] Test smaller local subgraphs before exploring expensive global label propagation.

## 4. Shared controls to preserve exactly

| Component | What you must match with Person A |
| --- | --- |
| Features | Same CLIP checkpoint, preprocessing, L2 normalization, text class set, score ordering |
| Stream | Identical sample IDs/order, seeds, and reset boundaries |
| Memory contents | Same historical samples and frozen-CLIP pseudo-labels in E2; max **2,048 image entries** and FIFO eviction |
| Query | Current image may use only previous memory, never itself or later samples |
| Initial direct-neighbor score | Same query kNN retrieval, weights, memory evidence, CLIP fusion as matched flat cache |
| Hyperparameters | Choose `lambda`, similarity temperature, `rho`, and k on a declared development/pilot split; do not select from final test labels |
| Timing | Report graph update/maintenance overhead, not just retrieval |
| Ground truth | Offline evaluator may inspect labels; graph method never may |

Note: The official TDA algorithm uses its own cache policies. It is a **literature baseline**, not the primary controlled equivalence test. Your main structural comparison is against **Person A's matched flat cache**.

## 5. Integration and test checklist

### Correctness tests

- [ ] `test_empty_memory`: graph predicts exactly zero-shot CLIP before any updates.
- [ ] `test_no_peeking`: inserting a query into graph only happens **after** its prediction is recorded.
- [ ] `test_no_true_labels`: update/predict never receive evaluation labels.
- [ ] `test_symmetric_contract`: adjacency semantics are consistent (directed, mutual, or symmetrized) and edges contain no invalid nodes.
- [ ] `test_fifo_eviction`: exactly one oldest sample is removed at capacity; stale edges are removed.
- [ ] `test_tie_breaking`: deterministic neighbor order with equal similarities.
- [ ] `test_zero_degree`: isolated nodes do not cause NaNs, negative distributions, or divide-by-zero.
- [ ] `test_one_hop_equivalence`: graph `rho=0` produces the same class scores as matched flat kNN for identical memory.
- [ ] `test_probability_shape`: every output has one class score per ordered class, no NaNs, and (for probability outputs) sums to ~1.
- [ ] `test_repeated_order`: same stream/config reproduces predictions and memory state.

### Experimental sanity checks

- [ ] When memory is empty, graph has no advantage over CLIP.
- [ ] Increasing `k` changes the query neighborhood as expected and never introduces future examples.
- [ ] `rho=0` is identical to the matched flat baseline; otherwise debug the comparison before making research claims.
- [ ] Graph edges only reference currently stored IDs after eviction.
- [ ] A pseudo-label noise ablation modifies the **memory label** only; the frozen feature, query ground truth, and evaluator metric remain intact.

## 6. Milestones

| Milestone | Your checkpoint | Dependency |
| --- | --- | --- |
| **M0 — Contract** | Confirm common adapter interface, feature format, memory policy, graph semantics | Both approve README v1 |
| **M1 — Graph storage** | Add/remove nodes and kNN edges; all tests pass on synthetic embeddings | No dataset required |
| **M2 — Direct graph** | Produces same predictions as matched flat kNN; integrated into common runner | Person A's runner and flat cache |
| **M3 — Relational graph** | Add two-hop/propagation; run initial controlled E2 comparison | M2 passes equivalence |
| **M4 — Experiments** | Topology, noise, k/hop/efficiency analyses and error interpretation | E2 results and time budget |

## 7. Definition of done

Your work is ready for the final report when:

1. The graph can be updated online without look-ahead or ground-truth leakage.
2. An identical-memory, direct-neighbor graph reproduces the flat-kNN prediction within tolerance.
3. At least one **genuinely relational** graph method has been tested against that control with the same sample streams.
4. Accuracy changes are reported alongside graph build/update/query latency and memory overhead.
5. You can explain where graph structure helped, did nothing, or propagated mistakes; you do not label an untested improvement as a finding.

## 8. First steps for your coding agent

1. Read [README.md](README.md), then align with Person A on the input/output interface and v1 memory rules.
2. Inspect the repository before writing files. **Do not assume the suggested code layout already exists.**
3. Implement graph storage, eviction, and sparse kNN retrieval using synthetic normalized vectors; test every invariant.
4. Implement **your** graph direct-neighbor control and prove its equivalence to **Person A's non-graph** matched flat cache.
5. Implement one **genuinely relational** variant (two-hop propagation through edges among stored images), with `rho=0` as a required regression check.
6. Add graph-specific metrics and integrate the adapter into the shared evaluation runner via a small PR.
7. Only then run topology, noise, and efficiency ablations on predeclared datasets/orders.

## Useful references

- [Shared research README](README.md)
- [ZLaP graph label propagation](https://github.com/vladan-stojnic/ZLaP)
- [ECALP dynamic graph label propagation](https://github.com/Yushu-Li/ECALP)
- [TTA-VLM evaluation framework](https://github.com/TomSheng21/tta-vlm)
- [TDA flat-cache baseline](https://github.com/kdiAAA/TDA)
