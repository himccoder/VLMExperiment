# Person A — Baselines, Data, and Evaluation

**Project:** Graph-Based Memory for Robust Test-Time Adaptation of Vision-Language Models  
**Primary owner:** Person A — Himnish (baseline/evaluation lead)  
**Shared agreement:** [README.md](README.md), especially **Section 6: Shared experimental contract**. That section is the single source of truth for the pilot defaults and fairness rules. Do not maintain a separate incompatible protocol here.

## Read first: your role and the repositories

**You are Person A (Himnish). Your work is baseline reproduction, the flat-memory control, and shared evaluation. You are *not* implementing a graph.**

| Repo | What you use it for | What you should do |
| --- | --- | --- |
| **[VLMExperiment](https://github.com/himccoder/VLMExperiment)** | **Your own code and shared deliverables** | Implement common CLIP feature extraction/runner, flat kNN, metrics, stream manifests; create a `baseline-eval` branch |
| **[TTA-VLM](https://github.com/TomSheng21/tta-vlm)** | **Primary starting implementation** for zero-shot CLIP and TDA | Review `online_tta.py` and supported `clipzs` / `tda` choices, get one existing evaluation run working, document paths/env/commit |
| **[Official TDA](https://github.com/kdiAAA/TDA)** | **Cross-check TDA fidelity** | Read positive/negative caches, cache-size policy and published scripts; use official code to verify differences, not automatically replace the benchmark |
| **[Döbler TTA](https://github.com/mariodoebler/test-time-adaptation)** | **Protocol reference only** | Read about continual, correlated, reset and mixed-domain test streams; do not merge this second framework into the first prototype |

**Your three baselines:**

1. **Zero-shot CLIP:** run/reuse existing code; predicts without any adaptation.
2. **TDA:** run/reuse existing code; published training-free cache approach, **not** the custom flat kNN.
3. **Matched flat kNN:** write small new code, using the same memory records as Person B's graph but **without edges among records**.

**Why a third baseline?** A graph can beat CLIP/TDA because it stores or scores examples differently. Only a **matched flat kNN** makes it possible to test whether *graph edges and propagation* add value beyond ordinary memory. Your matched flat cache is a non-graph control, not a "minimal graph." Person B alone builds the direct-neighbor graph control and the relational graph.

**Fastest order:** reuse CLIP first; develop the custom flat control and common runner; run TDA in parallel from its existing implementation; integrate Person B's graph early instead of waiting for all baselines to finish.

---

## 1. Your mission

Build the **common experimental backbone** and credible non-graph baselines so that every graph result can be interpreted fairly.

Your role is not merely to “get baseline accuracy.” It is to make the research comparison trustworthy: same CLIP features, same class names, same test streams, correct online update order, and transparent results. The highest-value deliverable is **one evaluator that runs both flat and graph methods under identical conditions**.

**Research contribution:** Establish whether graph-based memory really improves over a strong training-free TTA method *and* over a carefully matched flat-memory control, under controlled distribution shift.

## 2. Deliverables (in priority order)

### A1. Frozen CLIP and dataset pipeline

- [ ] Select and record the precise CLIP ViT-B/16 checkpoint, dependency versions, preprocessing, model precision, and hardware. Use this **same frozen encoder** for graph experiments.
- [ ] Implement zero-shot scoring with L2-normalized image/text embeddings and one approved class prompt(s). Record the ordered class list; don't accidentally use 1,000 CLIP prototypes when evaluating an ImageNet-R 200-class label space.
- [ ] Create a deterministic dataset loader yielding `sample_id`, image, stream position, domain/shift metadata, and an **evaluator-only** ground-truth class index.
- [ ] Create fixed sample-order manifests for seeds `0, 1, 2` so both methods process exactly the same examples in exactly the same order.
- [ ] Verify zero-shot top-1 accuracy on a small sanity sample before adding adaptation.
- [ ] Optionally cache **frozen** embeddings to reduce compute. Store class ordering, sample IDs, checkpoint, normalization, and preprocessing metadata. Do **not** build test-time memory or tune normalization using future samples.

**Output:** documented dataset class mapping, saved stream manifests, frozen feature/logit extraction path, and reproducible CLIP-only evaluation.

### A2. Shared online runner and adapter contract

Implement (or jointly finalize) the interface in [README.md](README.md):

```python
# Contract, not an existing implementation.
method.reset(num_classes)
for sample in fixed_test_stream:
    image_feature, clip_logits = frozen_clip(sample.image)
    scores = method.predict(image_feature, clip_logits)  # only earlier memory
    evaluator.record(sample.id, scores, sample.true_label)
    method.update(sample.id, image_feature, clip_logits)  # now store sample
```

- [ ] Do not expose `true_label`, future features, or future sample metadata to `predict()` or `update()`.
- [ ] Add implementations for `clip_zs` (no-op memory) and a **matched `flat_cache`**.
- [ ] Keep `predict()` read-only with respect to persistent memory. If an algorithm needs temporary query edges, discard them until `update()`.
- [ ] Reset state at each independent run. Keep state across a stream unless explicitly evaluating another reset protocol.
- [ ] Standardize class-score shapes, class index ordering, input dtypes, and logit/probability conventions with Person B.
- [ ] Keep random state deterministic and log method/config revision.

**Output:** one runner where methods are swappable without changing data or evaluation logic.

### A3. Reproduce existing baselines

**Baseline 1 — Frozen CLIP**

- [ ] Produce zero-shot predictions; verify output dimensions, labels, and accuracy.

**Baseline 2 — TDA literature reference**

- [ ] Start with [TTA-VLM](https://github.com/TomSheng21/tta-vlm) as the unified evaluation reference and inspect the [official TDA implementation](https://github.com/kdiAAA/TDA) for cache behavior and hyperparameters.
- [ ] Run the **published-style TDA** implementation with its positive/negative cache rules. Report its own memory settings; do not call it “identical-memory TDA” unless that is verified.
- [ ] Check whether the TTA-VLM environment and selected dataset are actually supported before adapting any launch commands. Pin revisions and document code modifications/deviations from published settings.

**Baseline 3 — Matched flat kNN cache (core causal control)**

- [ ] Follow the README's **matched v1 protocol**: frozen CLIP pseudo-labels, same stream, all past samples admitted, global FIFO cap, cosine kNN, no confidence filter, same score-fusion coefficient as graph.
- [ ] Store past embeddings, pseudo-labels (or agreed frozen class scores), confidence, sample IDs, and arrival time.
- [ ] Return weighted class evidence from the previous `k` neighbors; combine it with frozen CLIP scores using the shared, documented mixing rule.
- [ ] At the start of the stream, when memory is empty, predict exactly as zero-shot CLIP.
- [ ] Ensure this method uses **the same entries and pseudo-labels** as Person B's graph during matched runs; log memory snapshots or hashes for spot checks.

**Why both TDA and flat kNN?** TDA is a valuable established baseline. The custom matched flat cache is essential to distinguish gains from **graph structure** versus differences in memory admission, cache budget, or score fusion.

### A4. Reliable evaluation and results format

- [ ] Primary: top-1 accuracy, `correct / total`, per-run results, mean ± standard deviation across orders.
- [ ] Correction/harm decomposition relative to **the same example's** zero-shot CLIP result: `wrong -> right` and `right -> wrong`.
- [ ] Latency: report encoder-inclusive end-to-end time **and** adapter-only prediction+update time. On GPU, synchronize before timings; report warm-up and measurement details.
- [ ] Memory: max and observed stored entry counts, peak allocated memory if measurable; note extra graph/edge storage.
- [ ] Optional: expected calibration error (ECE), if both outputs are converted to probability distributions in a **consistent, documented** way.
- [ ] Save per-run JSON/CSV with run ID, seed, sample IDs, method, config, model, class list reference, correct count, scores/labels in evaluator-only output, latency, memory, and full Git commit hash.
- [ ] Provide a single script/notebook to generate a comparison table; it must not silently drop failed runs.

**Output:** reproducible results plus paired comparisons of methods on identical samples/orders.

### A5. Robustness and analytical experiments

Once E0–E2 work and are reviewed:

- [ ] Evaluate a second distribution shift: selected ImageNet-C corruptions if data access allows, with a fixed severity and predeclared subset; optional ImageNet-V2 as a cleaner comparison.
- [ ] Compare multiple stream orders (seeds `0, 1, 2`); optionally test class-correlated order as a separate, explicitly labeled condition.
- [ ] Run a controlled pseudo-label noise intervention: **alter a declared fraction of stored pseudo-labels only**, identically for paired flat/graph conditions. Do not corrupt the evaluator's ground truth or the query's true labels.
- [ ] Compute **neighbor purity** only as a diagnostic in the offline evaluator (compare retrieved neighbors to true labels after decisions); graph logic must not see this information.
- [ ] Compare confidence filtering in matched flat and graph methods; do not compare a filtered graph only to an unfiltered flat method and attribute the gain to structure.
- [ ] Group failures by domain/shift, pseudo-label confidence, and whether adaptation corrected or harmed CLIP.

## 3. Week-agnostic milestones

| Milestone | Your checkpoint | Dependency |
| --- | --- | --- |
| **M0 — Contract** | Model, dataset, class list, stream policy, feature shape and common method signature agreed | Both approve README v1 choices |
| **M1 — Zero-shot** | Small deterministic dataset run; zero-shot results reproducible | Dataset/model access |
| **M2 — Flat and TDA** | Flat kNN cache and TDA run (with fidelity notes); runner logs results | M1 and shared interface |
| **M3 — Integration** | Graph method runs through **same** evaluator without a special case | Person B's graph adapter |
| **M4 — Experiments** | Matched E2, then noise/shift/order comparisons and plots | M3 validated |

## 4. Concrete tests you own

- [ ] `test_no_label_leakage`: method inputs never contain ground truth.
- [ ] `test_online_order`: the current sample cannot appear in memory during its prediction; no future sample is available.
- [ ] `test_reset`: new independent run begins empty and gives the same first-example CLIP score.
- [ ] `test_class_mapping`: class-score vector indexes match exactly the dataset's ordered class list.
- [ ] `test_feature_consistency`: Person A's and Person B's adapters receive the identical frozen features/logits for a fixed sample.
- [ ] `test_matched_memory`: after each update, flat and graph methods store the same sample IDs and pseudo-labels (until explicitly testing different admission rules).
- [ ] `test_reproducibility`: same code/config/order produces identical predictions, within declared hardware tolerance.
- [ ] `test_metric_counts`: wrong→right + wrong→wrong partition of the initially incorrect cases; right→wrong + right→right partition of the initially correct cases.

## 5. Proposed ownership boundaries

**You own:** dataset/stream manifests, encoder wrapper and prompt setup, shared runner, **three non-graph baselines (CLIP, TDA, custom flat kNN)**, metrics, result schema, comparison plots.  
**Person B owns:** **all graph code**, including graph direct-neighbor control, graph nodes/edges, neighbor/subgraph retrieval, relational propagation, and graph-specific efficiency improvements.  
**Shared/review before editing:** adapter interface, class indexing, memory budgets, score fusion, hyperparameter selection and all final evaluation settings.

Recommended branches: `baseline-eval` (you) and `graph-memory` (Person B). Keep changes to shared core modules in small, reviewable PRs; avoid implementing a second, separate CLIP pipeline for the graph.

## 6. Definition of done

Your work is ready to merge when:

1. Frozen CLIP, literature TDA and matched flat kNN run on a fixed ordered stream, with code revision and config logged.
2. Every method has predictable `reset`, `predict`, `update` behavior and passes the no-leakage tests.
3. Person B can use your frozen features and evaluation loop without editing evaluation semantics.
4. You can generate a results table for **the exact same samples** across CLIP, TDA, flat cache, and graph when the graph is integrated.
5. Baseline deviations and unresolved issues are clearly documented rather than hidden.

## 7. First steps for your coding agent

1. Read [README.md](README.md) in full; treat Section 6 as authoritative.
2. Use `TomSheng21/tta-vlm` as the **baseline starting point**, checking `kdiAAA/TDA` for fidelity. Inspect the shared VLMExperiment repo before creating modules. **Do not assume any listed `src/` path or config already exists.**
3. Implement data + frozen CLIP + shared runner; write the leakage/order tests first.
4. Add CLIP zero-shot and matched flat kNN; ensure deterministic logs. **Never create a graph or graph edges in the flat kNN implementation.**
5. Integrate the official/benchmark TDA baseline, reporting any incompatibilities or adaptations needed.
6. Open a PR with the agreed interface and one end-to-end sanity run before launching a large evaluation sweep.

## Useful references

- [Shared research README](README.md)
- [TTA-VLM paper](https://arxiv.org/abs/2506.24000) and [benchmark code](https://github.com/TomSheng21/tta-vlm)
- [Original TDA code](https://github.com/kdiAAA/TDA)
- [General online TTA evaluation benchmark](https://github.com/mariodoebler/test-time-adaptation)
