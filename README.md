# Graph-Based Memory for Robust Test-Time Adaptation of Vision-Language Models

> **CS512 research project | Planning and collaboration document**  
> **Repository:** https://github.com/himccoder/VLMExperiment  
> **Status (3 Dec 2026):** Agreed research plan / proposed setup, not completed experiments. The shared repo is being initialized with documentation. Upstream commands and methods have not yet been run or validated in our environment.

## Start here: what we agreed on

**Our shared repository is [himccoder/VLMExperiment](https://github.com/himccoder/VLMExperiment). Both contributors put their new code and experiment results here. We do not each build a separate full project.**

| | Person A: baselines + evaluation (Himnish) | Person B: graph method (Ife) |
| --- | --- | --- |
| **Main job** | Run published baselines and build the common evaluation pipeline | Implement the evolving graph-memory method and test graph-specific ideas |
| **Code to reuse** | [TTA-VLM benchmark](https://github.com/TomSheng21/tta-vlm) for ready-made CLIP and TDA; [official TDA code](https://github.com/kdiAAA/TDA) to verify algorithm fidelity | **Person A's shared frozen features and evaluator**, once available; [ECALP](https://github.com/Yushu-Li/ECALP) and [ZLaP](https://github.com/vladan-stojnic/ZLaP) for algorithm inspiration, not required dependencies |
| **New code to write** | A **flat kNN cache** without edges, plus common data/metrics/runner interfaces | A **graph memory** with edges between stored images, then relational aggregation (e.g., two-hop propagation) |
| **Must not duplicate** | Do **not** implement a graph for the baseline | Do **not** rebuild the CLIP/evaluation pipeline or TDA; use shared inputs |
| **Planning document** | [PERSON_A_BASELINES.md](PERSON_A_BASELINES.md) | [PERSON_B_GRAPH.md](PERSON_B_GRAPH.md) |

**Simplified comparison:**

```text
Same frozen CLIP embeddings + same ordered, unlabeled test stream
  |
  +-- Person A -> ① Zero-shot CLIP (no memory; reuse benchmark)
  |               ② TDA (published training-free cache; reuse benchmark)
  |               ③ Flat kNN cache (new code; entries have NO edges)
  |
  +-- Person B -> ④ Graph direct-neighbor control (should match flat kNN)
                  ⑤ Relational graph (uses links BETWEEN stored examples)
```

**The primary scientific test is (③ vs. ⑤)** under identical features, stored samples, pseudo-labels, budgets, and prediction mixing. TDA (②) is an important published **external comparator**, but it has its own cache rules, so it is not the cleanest test of graph structure. The direct graph (④) is Person B's **correctness control**, not an extra baseline assigned to Person A.

### Repository map: exactly what each external project is for

| Repository or paper | Who uses it? | Role in our project |
| --- | --- | --- |
| [himccoder/VLMExperiment](https://github.com/himccoder/VLMExperiment) | **Both** | Single shared repository for **our own code** and experiment docs |
| [TomSheng21/tta-vlm](https://github.com/TomSheng21/tta-vlm) | **Person A (primary)** | Main ready-made CLIP and online TDA benchmark starting point; provides `online_tta.py` with `clipzs` and `tda` options; identify required code/config changes |
| [kdiAAA/TDA](https://github.com/kdiAAA/TDA) | **Person A (reference)** | Original published TDA implementation, used to check cache logic, reported settings, and reproduction fidelity; not a second mandatory full pipeline |
| [mariodoebler/test-time-adaptation](https://github.com/mariodoebler/test-time-adaptation) | **Both (reading only)** | Examples of online TTA stream protocols, resets and shifts; **not** our implementation base |
| [Yushu-Li/ECALP](https://github.com/Yushu-Li/ECALP) | **Person B (research reference)** | Existing graph-based/context-aware label-propagation research; source of design ideas and related-work comparison, not required to integrate |
| [vladan-stojnic/ZLaP](https://github.com/vladan-stojnic/ZLaP) | **Person B (research reference)** | Existing graph-label propagation approach and implementation; use to understand mechanisms, not necessarily run as a baseline |
| [Sheng et al., TTA-VLM benchmark paper](https://arxiv.org/abs/2506.24000) | **Both** | Motivation for fair comparisons, reproducible protocols and reliability metrics |

**Upstream code note:** `tta-vlm` is not automatically a pip-installable library and may require manual dataset/cache paths. Person A should verify its actual commands and supported settings before promising a working run. Do not copy whole upstream repositories into our shared repo without checking licenses and clearly documenting modifications; using a pinned upstream checkout and thin integration is preferable at first.

---

## 1. Project in one paragraph

We want to test whether an **evolving graph of previously seen test images** can make a frozen vision-language model (VLM) more accurate and robust when images differ from those it normally recognizes. We will start with **CLIP** for zero-shot image classification, establish a **training-free, cache-based TTA baseline** (TDA), and compare it with a **graph-based memory** that connects related image embeddings. Our central question is not just whether a graph wins, but **when relational information helps beyond the same examples in a flat cache, why, and at what cost**.

**Primary research question:** Under distribution shift, does online graph-structured memory improve a frozen VLM's predictions beyond a comparable flat memory, without ground-truth test labels or model weight updates?

## 2. Key concepts (plain English)

| Term | Meaning in this project |
| --- | --- |
| **Vision-language model (VLM)** | A model that embeds images and text into a shared feature space. We use CLIP to score an image against text descriptions of possible classes. |
| **Zero-shot CLIP** | Predict a class from image/text similarity, without training on labeled examples from the evaluation dataset. |
| **Distribution shift** | Test images differ from familiar data (e.g., sketches, unusual styles, corruptions, blur). Accuracy can drop. |
| **Test-time adaptation (TTA)** | Use information available at inference time to improve predictions, without using test ground-truth labels. Some TTA methods update weights; ours do not. |
| **Training-free online TTA** | Keep the VLM frozen, process a stream of test images, and update an external memory after each prediction. |
| **Embedding** | The numeric feature vector CLIP assigns to an image. Similar images often have similar embeddings. |
| **Pseudo-label** | A label guessed by the model; it may be wrong. It is not a ground-truth label. |
| **Flat cache** | Stored embeddings and pseudo-labels treated as separate entries; retrieve the nearest ones for a query. |
| **Graph memory** | Stored examples are nodes; similarity-weighted edges encode relations among them. A query can retrieve nodes and their connections. |
| **Label propagation** | Combining label information across graph edges, potentially using more than immediate query neighbors. |
| **Ablation** | Change one component at a time to determine what actually causes a result. |
| **Calibration** | Whether prediction confidence reflects actual accuracy. |

### Example: why TTA could help

1. A frozen CLIP model sees a stream of unfamiliar-looking animal images.
2. The first few images are classified with high confidence. We store their embeddings and *predicted* classes.
3. A later ambiguous image arrives. Before updating memory with this image, we compare its embedding to earlier examples.
4. A flat cache uses direct matches. A graph can also consider relationships **between** those matches.
5. We combine memory evidence with CLIP's original class scores, output a prediction, and then (if allowed by the update policy) add the new example to memory.

**Important:** Test labels are used only by the offline evaluator to calculate metrics. They are never available to memory construction, updates, neighbor selection, weighting, or prediction.

## Questions we clarified in our planning discussion

**Q1. What exactly is TTA here, and why does it matter?**  
Test-time adaptation (TTA) means using information encountered during inference to improve predictions on shifted, unlabeled test data. We study **online, training-free TTA**: CLIP stays frozen, but external memory gets updated *after* each test prediction. This is not ordinary model retraining, and we cannot use true test labels to adapt.

**Q2. Are we using an already-made repository for the baselines?**  
**Yes, for two of them.** Person A starts from the [TTA-VLM benchmark](https://github.com/TomSheng21/tta-vlm) to run **zero-shot CLIP** and **TDA**, cross-checking TDA behavior against [the original TDA repo](https://github.com/kdiAAA/TDA). Person A also writes a **small custom flat kNN cache** because we need a memory control with the same rules as Person B's graph. The reference code is reused; the matched flat kNN is built by us.

**Q3. Why have *three* baselines? Isn't that too many?**

| Baseline | Purpose | Exact question |
| --- | --- | --- |
| **Zero-shot CLIP** | No adaptation | Does using test-time memory help at all? |
| **TDA** | A published training-free TTA method | Is our method competitive with existing work? |
| **Matched flat kNN cache** | The same stored examples but **no graph edges** | Is the gain really from graph structure rather than simply storing/retrieving images? |

We don't need to implement all three from scratch: **CLIP and TDA come from existing code**. For fastest early integration, get **CLIP + flat kNN + a simple graph** running together while reproducing TDA in parallel; include TDA in the final comparison once it is verified.

**Q4. Is the flat kNN cache a "minimal graph"? Is Person A doing graph work?**  
**No.** Flat kNN retrieves the nearest stored embeddings for each query and weights their pseudo-labels; **no stored image nodes are connected to one another**. Person A owns no graph implementation. Using nearest neighbors does not automatically make a method graph-based.

**Q5. Then what is Person B doing?**  
Person B builds and maintains **explicit edges among stored images**, retrieves local graph neighborhoods and tests whether using those connections (especially **multi-hop propagation through previously stored nodes**) changes predictions in a helpful way. Person B first implements a graph **direct-neighbor control** that should match Person A's flat kNN, then a relational graph that can differ. This isolates graph structure as the treatment.

**Q6. Why not immediately test lots of graph variants/similarity measures?**  
First prove that the shared pipeline is correct and that a **relational graph beats—or fails to beat—the matched flat cache**. Then vary **one factor at a time**: topology (kNN vs. mutual kNN), hop count, confidence weighting or admission, and neighborhood size. Otherwise any difference may come from inconsistent settings or a different memory rule rather than edges.

**Q7. What if graph memory does not beat TDA or even the flat cache?**  
That can still be a useful research result if we explain *when* edges help, when pseudo-label errors spread, and what extra latency or memory the graph incurs. Report controlled negative findings honestly; don't change final test settings repeatedly to chase a win.

---

## 3. Why a graph, and what is genuinely new here?

A graph *might* provide information not represented by independent nearest-neighbor lookups: local neighborhoods, links between similar examples, or propagation through several related examples. But **a graph with only direct k-nearest-neighbor voting can be mathematically equivalent to a flat kNN cache**. Therefore, a better score from an arbitrary graph implementation does not by itself demonstrate a benefit of graph *structure*.

Graph-based VLM adaptation and label propagation already exist (e.g., **ZLaP** and **ECALP**). We must not claim that “using a graph for VLM adaptation” is novel. The project focuses on **online, evolving memory**, **matched flat-versus-graph comparisons**, **local retrieval efficiency**, and **robustness to pseudo-label noise**.

## 4. Research questions and hypotheses

- **H1 — Relational value:** With the **same** frozen embeddings, samples, pseudo-labels, memory budget, and prediction mixing, does exploiting edges among stored samples (e.g., multi-hop information) beat a flat kNN cache? Direct-neighbor graph voting is a necessary control, not the final novelty claim.
- **H2 — Noise robustness:** Do confidence-aware graph edges/admission reduce damage caused by incorrect pseudo-labels? Compare against a flat cache with an **equivalent** confidence rule to isolate structure from filtering.
- **H3 — Efficiency:** How much performance is retained by retrieving a small local subgraph instead of using a larger neighborhood, and what is the latency/memory cost?

A **negative finding** is useful if it is controlled: for example, multi-hop propagation helps when labels are reliable but hurts under noise, or improvements disappear at equal memory/compute budgets.

## 5. Team ownership

| Role | Primary responsibility | Plan |
| --- | --- | --- |
| **Person A — Baselines & evaluation** | Shared CLIP/data setup, zero-shot evaluation, TDA reproduction, matched flat cache, metrics, dataset/stream protocol, analysis. | [PERSON_A_BASELINES.md](PERSON_A_BASELINES.md) |
| **Person B — Graph method** | Graph state, node/edge construction, retrieval, propagation/aggregation, graph-specific ablations, efficiency measurements. | [PERSON_B_GRAPH.md](PERSON_B_GRAPH.md) |
| **Both** | Approve the contract below, integration tests, experiment choices, interpreting results, report writing. | This README |

**Division of labor:** Implement in parallel after agreeing on the shared data/method interface. Merge a minimal end-to-end system **before** adding many variants.

## 6. Shared experimental contract — v1 proposal

> **This is a proposed starting agreement, not a claim about existing repository settings.** Both people should approve any changes before running comparison experiments. Record the final approved values in a committed config and include that config/commit hash in every result.

| Decision | Proposed v1 default / rule |
| --- | --- |
| Primary model | Frozen **CLIP ViT-B/16**. Use one identical checkpoint and tokenizer/preprocessing for all methods; record source and revision. |
| Class text | Same class vocabulary and same prompt template (pilot: `a photo of a {class}.`) for all methods. Record the *ordered* class list and mapping. |
| Feature format | Image embeddings `float32`, L2-normalized; text embeddings L2-normalized. Keep original CLIP logit scale consistent. |
| Evaluation mode | **Online inductive**, one test sample at a time (`batch_size=1` conceptually). Predict first, update memory second. |
| Weights and labels | No gradients / weight updates. No labeled training examples in memory. No true test labels available to a method. |
| Reset | Start with empty memory for each *independent* dataset/shift run. Never mix domains across runs unless explicitly testing a continual stream. |
| Memory cap | Provisional **2,048 stored image nodes/entries** globally, same cap for *matched* flat and graph methods. Record actual occupancy. |
| Matched memory admission | First controlled comparison: admit every prior image using **the frozen CLIP top-1 pseudo-label**; evict oldest globally (FIFO) when full. This deliberately isolates graph structure from confidence filtering and self-training. |
| Retrieval | Initial `k=10` direct neighbors, cosine similarity, normalized embeddings. A neighbor is always from an **earlier** test step. |
| Mixing | Use a shared formula to combine CLIP scores and memory evidence; **same fixed coefficient** for the matched flat-vs-graph pair. Select it using a pilot/development split, not final test labels. |
| Stream order | Fixed sample IDs/order per run; suggested order seeds **0, 1, 2**. Apply the same three orders to every method. |
| Initial pilot data | A manageable held-out subset of **ImageNet-R** (200-class label mapping) for style/domain shift, *subject to dataset access*. Do not report pilot scores as independent final test results if tuned on them. |
| Additional evaluation | A fixed subset of **ImageNet-C** corruptions (correct 1,000-class mapping) if available; optional ImageNet-V2 as a cleaner reference. Select corruptions/severities before final runs. |
| Reporting | Top-1 accuracy; changes from CLIP wrong→right and right→wrong; per-run mean and standard deviation; memory size; end-to-end and adaptation-only latency. Calibration/neighbor-label purity as additional diagnostics if feasible. |

### Matched prediction formula (proposed pilot)

To avoid two independently tuned scoring systems, use the **same** class-score fusion in the custom flat and graph methods. This is a *starting implementation proposal*, not a published or validated optimum:

```text
p_clip   = softmax(clip_logits)
a_j      = softmax(beta * cosine(query, neighbor_j)) over the same top-k neighbors
Y_j      = one_hot(frozen_CLIP_pseudo_label_j)
p_flat   = sum_j a_j * Y_j
P        = row-normalized, nonnegative historical graph adjacency
p_graph  = (1 - rho) * (a @ Y) + rho * (a @ P @ Y)
p_final  = (1 - lambda) * p_clip + lambda * p_memory
```

Here `p_memory` is `p_flat` or `p_graph`. `rho=0` must exactly reproduce the **matched flat kNN** result. With no valid memory, return `p_clip`. Rows of `P` for isolated nodes should behave as self-transitions (or use another documented probability-preserving convention). For an initial smoke test only, suggested constants are **`lambda=0.25`, `beta=10`, `rho=0` (direct) vs. `rho=0.5` (relational)**; these are **unvalidated suggestions**, not final hyperparameters. Approve and commit a single config before comparison, and tune only on a separately declared development split. This custom formula is **not** a claim about how official TDA computes its cache corrections.

### Critical fairness rules

1. **No future information.** For query at time `t`, prediction uses only CLIP/text prototypes and memory created from times `< t`. You may *precompute frozen embeddings for speed*, but never construct neighbors/graphs using future examples or fit preprocessing on the complete evaluation stream.
2. **No ground-truth leakage.** The evaluator can access true labels *after* predictions for metrics. Method implementations cannot access them at all.
3. **Matched methods vs. external baseline.** The **flat kNN cache and graph** must have identical memory entries, labels, admission, eviction, feature processing, and scoring/mixing rules except for graph-specific relational operations. **TDA** should first be reproduced according to its published/default mechanism and identified as a separate, not perfectly memory-matched, literature baseline. Do **not** silently modify TDA and still call it an exact reproduction.
4. **Fixed prompts and class sets.** ImageNet-R has a subset of ImageNet classes; labels/prototypes must align. ImageNet-C requires its appropriate class order. Incorrect class mapping invalidates the experiment.
5. **Fair tuning.** Choose constants using literature settings or a distinct development subset. Never select the reported best configuration by repeatedly looking at the final test labels.
6. **Comparable cost.** Report graph building/update and retrieval costs, not just CLIP inference. Clearly distinguish time that includes vs. excludes encoder execution.
7. **Stream state transparency.** Record if memory resets at dataset, corruption, severity, or domain boundaries. Stream order and memory reset policy must match within each comparison.

## 7. Common method interface (design target, not implemented code)

All models should take the **same frozen features and zero-shot class scores**. Suggested method contract:

```python
# Pseudocode interface; not runnable until implemented.
class OnlineAdapter:
    def reset(self, num_classes: int) -> None: ...

    def predict(self, image_feature, clip_logits) -> "class_scores":
        """Read-only for persistent state. Called before update()."""
        ...

    def update(self, sample_id, image_feature, clip_logits) -> None:
        """Only now may the current test example enter memory.
        Matched v1 stores argmax(clip_logits), NOT its true label.
        """
        ...
```

The shared evaluation loop, owned by Person A, should conceptually do this:

```python
method.reset(num_classes)
for sample in fixed_test_stream:
    image_feature, clip_logits = frozen_clip(sample.image)
    class_scores = method.predict(image_feature, clip_logits)
    evaluator.record(sample.id, class_scores, sample.true_label)  # outside method
    method.update(sample.id, image_feature, clip_logits)
```

**Sample metadata:** stable `sample_id`, stream position, domain/corruption ID, and ground truth (evaluator-only). **Stored memory fields:** `sample_id`, normalized image feature, frozen-CLIP pseudo-label (or full frozen scores), frozen confidence, arrival time. The graph may additionally store edges and edge weights. Both methods must agree on the numeric scale of output scores; convert to probabilities consistently when calculating calibration.

### Suggested code layout (to create, not currently assumed to exist)

```text
VLMExperiment/
├── README.md
├── PERSON_A_BASELINES.md
├── PERSON_B_GRAPH.md
├── configs/                 # shared experiment configs; commit approved values
├── src/vlm_experiment/
│   ├── encoder.py           # one frozen CLIP path
│   ├── data.py              # ordered dataset streams
│   ├── runner.py            # predict-then-update evaluation loop
│   ├── metrics.py
│   └── methods/
│       ├── clip_zs.py
│       ├── tda_wrapper.py
│       ├── flat_cache.py
│       └── graph_cache.py
├── tests/                   # leakage, reset, score-shape, and graph tests
└── results/                 # generated run logs; avoid committing large artifacts
```

No install/run command is supplied yet because the repository implementation and dependency versions have not been confirmed. When code lands, add a pinned environment file and tested exact commands here.

## 8. Planned experiments and evidence

| ID | Experiment | Key comparison / question |
| --- | --- | --- |
| **E0** | Zero-shot sanity check | Frozen CLIP accuracy, label mapping and reproducibility. |
| **E1** | Literature baseline | Reproduce **TDA** from the common framework; document deviations from the reference. |
| **E2** | Main causal comparison | Matched flat kNN vs. graph direct-neighbor vs. graph multi-hop/propagation. Does relational structure itself help? |
| **E3** | Graph topology | kNN vs. mutual kNN / alternate edge weighting. What relationships are reliable? |
| **E4** | Pseudo-label robustness | Natural error breakdown; optional synthetic corruption of **stored pseudo-labels only**; identical confidence filters in flat and graph controls. |
| **E5** | Retrieval efficiency | Vary `k`, hop count, and memory cap; plot accuracy against per-image time and memory. |
| **E6** | Shift and order | Style/shift, corruption, and repeated stream permutations; does the conclusion generalize? |

**Minimum viable result:** E0 + E1 + E2 on one shift with valid logs, plus one interpretable ablation. **Stronger result:** E0–E6 across two shifts with repeated streams and error analysis. Don't add advanced graph variants until the initial matched comparison works.

### Log this for every run

`run_id`, UTC timestamp, Git commit hash, method name + code version, full config, model checkpoint and prompts, dataset/split/class mapping, sample IDs/order/seed, memory reset/admission/eviction rule, maximum and observed memory size, hyperparameters, total correct/total evaluated, per-image predictions/scores (if storage permits), wrong→right and right→wrong counts relative to zero-shot, timing methodology, peak memory, and errors/warnings.

### Key plots / tables for the report

1. Accuracy comparison with mean ± standard deviation across orders.
2. Accuracy vs. adaptation latency and memory use.
3. Graph gains/losses grouped by pseudo-label confidence or neighbor quality.
4. Noise sensitivity plot (include a matched flat-cache noise-control run).
5. Error cases where graph corrects a wrong CLIP prediction and where graph harms a correct one.

## 9. Milestones and merge strategy

1. **Contract approval (both):** approve one frozen CLIP checkpoint, data order, class mapping, memory budget, scoring interface, and log schema. Commit the config before benchmarking.
2. **Parallel build:** Person A makes the frozen CLIP + zero-shot + TDA/matched-flat pipeline; Person B builds graph storage/queries behind the same method interface using synthetic features if necessary.
3. **Early integration:** run both methods through *one* evaluator. Test empty memory, `predict` before `update`, reset behavior, and identical paired streams.
4. **First controlled result:** compare matched flat vs. direct graph vs. relational graph before exploring more graph types.
5. **Ablations + writing:** test noise, topology, efficiency, and shifts; jointly interpret both positive and negative outcomes.

**Git collaboration:** separate feature branches (`baseline-eval`, `graph-memory`), small pull requests, no changes to shared configs without both agreeing, and review of metric/data-contract changes before merge. Do not commit datasets, model weights, or large feature caches.

## 10. Open decisions to resolve together

- [ ] Confirm compute availability, dataset access, and the first pilot dataset/subset.
- [ ] Confirm the exact CLIP checkpoint, preprocessing and prompt(s).
- [ ] Confirm dataset class-index mapping and fixed sample manifests.
- [ ] Confirm a shared dependency lock/environment and version pins.
- [ ] Confirm how memory evidence is fused with CLIP scores and how to select the coefficient without test-label tuning.
- [ ] Confirm whether a matched global FIFO budget is sufficient for the first comparison; more complex/class-balanced memories can be follow-up variants.
- [ ] Confirm which benchmark statistics can be reproduced, and record exceptions rather than claiming exact replication.
- [ ] Confirm minimum final experiments and report deadline.

## 11. Reading and code references

**Research foundations**

- Sheng et al. (NeurIPS 2025), [*The Illusion of Progress? A Critical Look at Test-Time Adaptation for Vision-Language Models*](https://arxiv.org/abs/2506.24000): motivates controlled protocols and reporting beyond accuracy. [TTA-VLM benchmark code](https://github.com/TomSheng21/tta-vlm).
- Karmanov et al. (CVPR 2024), [*Efficient Test-Time Adaptation of Vision-Language Models*](https://github.com/kdiAAA/TDA): TDA positive/negative dynamic caches; main training-free flat-cache literature baseline.
- Stojnić et al. (CVPR 2024), [*Label Propagation for Zero-shot Classification with Vision-Language Models*](https://github.com/vladan-stojnic/ZLaP): graph-based label propagation precedent.
- Li et al. (ICLR 2025), [*Efficient and Context-Aware Label Propagation for Zero-/Few-Shot Training-Free Adaptation of Vision-Language Model*](https://github.com/Yushu-Li/ECALP): dynamic graph/propagation precedent and important graph-related competitor.
- Döbler and Marsden, [*Online Test-Time Adaptation* benchmark](https://github.com/mariodoebler/test-time-adaptation): reference for evaluation streams and continual/correlated shifts; **not** the initial implementation base.

**Implementation starting point:** Prefer the [TTA-VLM benchmark](https://github.com/TomSheng21/tta-vlm) for a unified VLM evaluation and inspect the [official TDA repository](https://github.com/kdiAAA/TDA) to check fidelity. Pin the exact upstream revision used.

---

*Scope note:* This README summarizes the team's proposal and planning discussion. Everything under the shared contract is a **recommended design to agree on**, not a result of completed experiments or a statement that the linked team repository already contains these components.
