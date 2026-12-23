# Reproducing the experiments

Run all commands from the repository root. For relation classification alone, go directly to [FewRel](#fewrel). Start with the [reported aggregates](../tables/) if you want to inspect a result without downloading checkpoints. The original per-request scores are excluded. After scoring, the analysis reuses local logits for all calibration rules and bootstrap draws.

## Complete study

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). Each stage is explicit. The plan reads configurations only. Preparation downloads the data and BGE-M3. Scoring loads one checkpoint per process. Analysis runs on CPU and checks all selected panels first. No command provisions hardware or uses a paid inference service.

```bash
uv sync --locked --extra data --extra torch --extra plots --group dev
source .venv/bin/activate
python -m experiments.study plan
python -m experiments.study prepare
```

The [runner](study.py) accepts `--scope intent` (26 runs) or `--scope fewrel` (6 runs) on each stage. The default includes both. A run is one model on one panel. The full plan scores 849,884 lists across 32 runs, including the 6,584 Laya control inputs. Checkpoint loading and timing repetitions are separate from this count.

```bash
# CPU
python -m experiments.study score --model laya-421m

# BF16 CUDA, one model at a time
export USE_HUB_KERNELS=0
for model in clef qwen3.8-27b glide-27b kev-27b; do
  python -m experiments.study score --model "$model"
done
```

Create the [separate Karpo environment](#other-panels-and-checkpoints) before its run. On separate machines, copy the same prepared `artifacts/` and `results/logits/_prep/` directories to each machine. Return each complete `results/logits/<model>/` directory to the analysis machine. Preserve manifests, shard names and the source revision.

```bash
.venv-karpo/bin/python -m experiments.study score --model karpo-31b
python -m experiments.study verify
python -m experiments.study analyze
diff -r --exclude=overview.png tables output/tables
```

The final command checks exact agreement with 16 reference CSVs. Machine precision can affect near-tied rankings, decisions at a threshold and intervals. Inspect any differences before drawing conclusions. The protocol uses one list per calibration request and retains all test variants. A retrieval miss stays in the denominator for automation and end-to-end coverage. Calibrating on hits only targets coverage among hits.

The rest of this guide gives individual commands for smaller experiments.

## 1. Prepare the intent candidates

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The following commands download public benchmark inputs and BGE-M3. They do not download the six decision systems.

```bash
uv sync --locked --extra data --extra torch --extra plots --group dev
source .venv/bin/activate
python experiments/prepare_data.py
python experiments/analyze_massive.py --check-inputs --out-dir results/design
python experiments/analyze_retrieval.py --check-inputs --out-dir results/design
python -m pytest -m data -q
```

| Panel | Input | Lists | Construction |
|---|---|---:|---|
| `clinc150` | [CLINC150, plus](https://huggingface.co/datasets/clinc/clinc_oos) | 27,000 | In-scope test requests, 150 labels |
| `banking77` | [BANKING77](https://huggingface.co/datasets/legacy-datasets/banking77) | 18,480 | Test requests, 77 labels |
| `retrieval_v1` | Both development corpora | 45,480 | TF-IDF or BGE-M3, including six variants of one excluded duplicate |
| `massive_v1` | [MASSIVE en-US](https://huggingface.co/datasets/AmazonScience/massive) | 23,575 | 60 labels, fixed request roles and one assigned list per calibration or audit request |
| `full_v1` | All three corpora | 14,010 | One complete catalog per request, including the excluded duplicate |

There is also a Laya-only control panel, `ablations_v1`. Its [builder](build_controls.py) derives test permutations, masked and substituted texts, modified menus and original controls directly from the two controlled panels.

The [data configurations](../configs/data/) fix dataset revisions and seeds. Each controlled request has random and nearest distractors at K = 5, 10 and 20. Both retrieval methods rank labels using the request alone. The assignment on MASSIVE is frozen before checking retrieval success. The test panel retains both retrievers at all three lengths.

The dense retriever uses [BGE-M3](https://huggingface.co/BAAI/bge-m3). Its [CLINC150](../configs/data/clinc150_labels.npy) and [BANKING77](../configs/data/banking77_labels.npy) indices contain 150 and 77 normalized vectors respectively for **intent names**, one per class in sorted label-ID order. Re-encoding them on another device can exchange near-tied candidates. The loader verifies both the names and the file digest. Query embeddings, utterances and IDs are built locally. The English MASSIVE data come from Amazon Science under [CC BY 4.0](https://huggingface.co/datasets/AmazonScience/massive/blob/main/LICENSE). We filter overlap, assign new roles and construct candidate lists.

## 2. Score a model

For a CPU check with the English [Laya encoder](../configs/models/laya-421m.yaml), score eight lists. A limited run writes only to `output/smoke/`.

```bash
python main.py --model laya-421m --dataset massive_v1 --limit 8
```

For the Laya comparison on the intent corpora, score its six panels and recompute the full-catalog intervals.

```bash
for dataset in clinc150 banking77 retrieval_v1 massive_v1 full_v1 ablations_v1; do
  python main.py --model laya-421m --dataset "$dataset"
done
python experiments/full_catalog.py
```

The catalog condition uses the same prompt and a separate calibration threshold. Laya's option header can use 512 tokens for the catalog and 384 for short lists. The total context stays at 512. The adapter rejects overflows. No other model has a reported full-catalog run.

### Primary GPU experiment

The two primary models are [Clef](../configs/models/clef.yaml) and [Qwen3.8-27B](../configs/models/qwen3.8-27b.yaml). Run them sequentially on a BF16-capable GPU. The original MASSIVE evaluation used an 80 GB A100. Model loading downloads the pinned snapshots to the Hugging Face cache.

```bash
export USE_HUB_KERNELS=0
for model in clef qwen3.8-27b; do
  python main.py --model "$model" --dataset massive_v1
done
python experiments/analyze_massive.py --logit-dir results/logits --out-dir results/massive
```

Read `primary` in each output JSON for the signed high-minus-low gap, its paired 97.5% interval and the 0.03 margin. The primary comparisons use pooled LAC on retrieval hits at K = 20. The 2,000 bootstrap draws resample contributors jointly across calibration and test, retaining the assignments and recomputing thresholds. The grouped comparisons are exploratory.

### Other panels and checkpoints

For a complete study, also score the controlled and retrieved development panels and the [GLiDE](../configs/models/glide-27b.yaml) and [Kev](../configs/models/kev-27b.yaml) replications.

```bash
for model in clef qwen3.8-27b glide-27b kev-27b; do
  for dataset in clinc150 banking77 retrieval_v1 massive_v1; do
    python main.py --model "$model" --dataset "$dataset"
  done
done
```

Completed shards can be reused with identical inputs and settings. The scorer removes the gold index before encoding. It checks the complete set of scored IDs and records shard digests. The [GLiDE loader](../src/cdm/models/glide_runtime.py) checks the source files of the pinned snapshot and applies the Transformers cache compatibility patch in a temporary directory. Clef uses a float32 decision head. Kev uses the tokenizer of its base checkpoint.

[Karpo-31B](../configs/models/karpo-31b.yaml) uses the [native Karpo implementation](https://github.com/machinepulse-ai/karpo-decision/tree/12e2e686cd67b9a0a7028b342134c10ea885408a). Use a separate environment with the CUDA build of PyTorch appropriate for the host. The original run used a 96 GB RTX PRO 6000, PyTorch 2.14.1 with CUDA 13.0 and Transformers 5.21.0.

```bash
uv venv --python 3.12 .venv-karpo
uv pip install --python .venv-karpo/bin/python -e . torch==2.14.1 transformers==5.21.0 accelerate \
  "karpo-decision @ git+https://github.com/machinepulse-ai/karpo-decision.git@12e2e686cd67b9a0a7028b342134c10ea885408a"
for dataset in clinc150 banking77 retrieval_v1 massive_v1; do
  .venv-karpo/bin/python main.py --model karpo-31b --dataset "$dataset"
done
```

The loop above covers intent classification. For both tasks, replace that loop with the Karpo command under [Complete study](#complete-study).

For the other four large models, the archived MASSIVE runs used PyTorch 2.8.0 with CUDA 12.8 and Transformers 5.26.0. The portable lock file uses the CPU study's PyTorch version. Different devices, kernels and library versions can change logits near thresholds. Original batch sizes are encoded in [main.py](../main.py). Use a clean workspace when changing environments.

## 3. Evaluate and export the intent experiments

With all 26 intent model–panel combinations scored, run the CPU analyses in dependency order. This step uses the original study seeds and reads only local files.

```bash
bash experiments/evaluate.sh
diff -r --exclude=overview.png --exclude='fewrel*.csv' tables output/tables
```

The comparison above tests exact equality. Small differences after fresh inference should be inspected in the counts and intervals. To rebuild the intent exports alone, run `python make_tables.py --from-run results --intent-only`. The output is separate from the reference files. To redraw the README figure, run `python experiments/plot_results.py`.

| Analysis | Entry points | Reported values |
|---|---|---|
| Controlled sets | [Paired study](paired_study.py), [fixed split](paired_checks.py), [transfer](analyze_shifts.py) | [Means over 200 paired partitions](../tables/controlled.csv) |
| Retrieved sets | [Development](analyze_retrieval.py), [MASSIVE](analyze_massive.py), [LAC, APS and RAPS](set_calibration.py), [mixtures](retriever_shift.py) | [Counts by K](../tables/retrieval.csv), [MASSIVE group totals](../tables/massive.csv) |
| Routing | [Transitions](economics.py), [matched ranking](selective_baselines.py) | [Workload and errors](../tables/decisions.csv), [shared quotas](../tables/ranking.csv) |
| Risk and cost | [Development](analyze_risk.py), [MASSIVE](analyze_massive_risk.py), [learned policies](run_decision_audit.py) | [108 price comparisons](../tables/cost.csv) |
| Full inventory | [Panel](build_catalog.py), [paired evaluation](full_catalog.py) | [Laya results](../tables/full_catalog.csv) |

Fractions in the intent CSV files are on a 0–1 scale. In the retrieved tables, divide `covered` by `retrieved` for coverage on hits and by `n` for end-to-end coverage. Divide `wrong_singleton` by `accepted` for selective risk when the denominator is positive. In the group table, `gap_low` and `gap_high` are interval bounds for the contrast, repeated on both group rows. Decision changes count grouped minus pooled LAC or APS. Costs use one automatic error as the unit and review prices of 0.1 and 0.5. The audit is illustrative because contributors can appear repeatedly.

## Additional analyses

| Paper | How to reproduce it | Aggregate output |
|---|---|---|
| Appendix B.2 | [5,000 resamples on the original split](paired_checks.py), including the two additional systems | [Composition and length](../tables/fixed_split.csv) |
| Appendix C.3 | [Shared difficulty and common hits](retriever_shift_controls.py) after [mixture analysis](retriever_shift.py) | [TF-IDF minus BGE-M3](../tables/common_hits.csv) |
| Appendices C.5, D and F | [Operating points, cost arithmetic and per-retriever counts](paper_checks.py) | [Allocation under the shared quota](../tables/allocation.csv) and `results/replication/paper.json` |
| Appendix E.1 | [Size-dependent Laya temperatures and log-space cutoffs](laya_scale.py) | [Laya score scaling](../tables/laya_temperature.csv) |
| Appendix E.5 | [Fit-only lookup](build_controls.py) and [order and text comparisons](laya_controls.py) | [Lookup](../tables/list_only.csv) and [paired decisions](../tables/laya_controls.csv) |
| Appendix F.3 | [Clef head precision on the same backbone states](clef_precision.py) | `results/replication/clef-precision.json` |

For the lookup, only fitting hits enter the dictionary. Test misses count as errors. Unknown lists receive uniform predictions. For the order controls, all permutations of one list share the APS draw and label-specific tie keys. The Laya temperature comparison uses the unrounded checkpoint temperatures.

### CPU timing

After preparing the intent panels, run `python experiments/timing.py --model` to time Laya and retrieval. Omit `--model` for retrieval alone. The code uses 32 matched requests per corpus, four CPU threads for Laya, batches of eight, one warm-up batch per condition and three measured passes. BGE-M3 lookup uses cached query embeddings. The timings depend on hardware and are excluded from the exact CSV comparison. Use a new output directory for another timing run by moving the prior `results/fullspace/timing/` directory aside.

### Numerical checks

For each main checkpoint the following optional diagnostic selects 192 distinct requests from the local controlled runs. It oversamples examples near decision boundaries. The selection step stays on CPU. Add `--cuda --model clef` to compare the adapter against the reference implementation on a GPU. The other choices are `glide-27b`, `kev-27b` and `qwen3.8-27b`. Numerical checks on new runs can select different boundary examples from those in the original experiment.

```bash
python experiments/adapter_parity.py
```

The scoring code checks batch token hashes for both intent retrieval panels, FewRel and the Laya controls before each forward pass. Checkpoint revisions, list ordering and grouping are fixed. If a batch differs, check the dataset and tokenizer versions, embedding precision and list ordering. Use a fresh checkout when changing inputs. Older Clef runs without the secondary BF16 scores cannot reproduce the precision comparison.

## FewRel

This experiment tests transfer to identifying a directed relation in a sentence. We use [FewRel 1.0](https://aclanthology.org/D18-1514/) and the [pinned train_wiki data and relation names](https://github.com/thunlp/FewRel/tree/278a2315d2138810a379cd8d5718914dc56e2582/data). All 64 relations are known. The official few-shot benchmark holds out entire relations, so the scores are not comparable to its leaderboard. Evaluation uses the annotated relation even when other relations could also apply.

### Prepare and check the lists

The [configuration](../configs/data/fewrel_v1.yaml) fixes the prompt, retrieval model, seed and class counts. The following commands need no intent datasets or decision models.

```bash
uv sync --locked --extra data --extra torch --group dev
source .venv/bin/activate
python experiments/prepare_data.py --fewrel-only
python -m experiments.build_fewrel
python -m experiments.analyze_fewrel --check-inputs --out-dir results/fewrel/v1
python -m pytest tests/test_fewrel_source.py -m data -q
```

The [source preparation](fewrel_source.py) verifies the upstream files and removes ambiguous mentions and repeated sentences, templates or unordered entity pairs. Individual entities can recur across partitions. Within each relation, the deterministic split reserves 100 pairs for the TF-IDF index, 8 for fitting, 30 for calibration, 16 for risk evaluation and 46 for testing. BGE-M3 compares the marked sentence with the relation names. The retrievers therefore differ in access to labeled examples.

The [builder](build_fewrel.py) verifies that rotating the reference labels leaves the candidate lists unchanged. Each calibration and risk pair gets one list assigned before retrieval. Fitting and test pairs retain both retrievers at K = 5, 10 and 20. Each system scores 23,680 lists. Of the 1,920 calibration lists, 1,519 contained the reference in our run. The [token manifest](../configs/data/fewrel_tokens.json) stores only counts and hashes. Re-encoding BGE-M3 on another platform can change floating-point scores or near-tied rankings. Check the design before scoring. A full run stops if any batch of model inputs differs from the reference token hashes.

### Score the six systems

Use the [model environments above](#other-panels-and-checkpoints), including the separate Karpo environment. Laya runs on CPU. The four other models in the loop and Karpo require a BF16-capable GPU. Run one model at a time.

```bash
export USE_HUB_KERNELS=0
for model in laya-421m clef qwen3.8-27b glide-27b kev-27b; do
  python main.py --model "$model" --dataset fewrel_v1
done
.venv-karpo/bin/python main.py --model karpo-31b --dataset fewrel_v1
```

### Analyze the saved scores

```bash
python -m experiments.analyze_fewrel --out-dir results/fewrel/v1 \
  --models clef qwen3.8-27b glide-27b kev-27b laya-421m karpo-31b
python -m experiments.fewrel_quota
python make_tables.py --from-run results --fewrel-only
for file in tables/fewrel*.csv; do diff "$file" "output/$file"; done
```

The [analysis](../src/cdm/analysis/fewrel.py) calibrates LAC, randomized APS and RAPS at α = 0.1 on hits. A high gap exceeds the median difference between the two best retrieval scores for that retriever on the fitting partition. The prespecified replication requires the lower limits of **both** 97.5% intervals for the pooled LAC gap on hits to exceed three percentage points at K = 20. We resample calibration and test pairs separately within each relation 2,000 times, keep paired lists together and recalibrate each time.

- [Coverage and decisions](../tables/fewrel.csv) gives high-minus-low gaps and interval limits in percentage points. Other rates are fractions. Empty selective risk means there were no acceptances.
- [Retrieval counts](../tables/fewrel_retrieval.csv) separates both retrievers at each K. Divide covered counts by retrieved counts for coverage on hits or by all lists for end-to-end coverage.
- [Quota comparisons](../tables/fewrel_quota.csv) give differences in errors per 1,000 **lists** as signed-margin ranking minus the reference rule. The ranking fits a logistic model to the top-two logit margin and the signed retrieval margin of the predicted label. The [bootstrap](fewrel_quota.py) keeps this fit fixed and recomputes grouped LAC quotas in each draw. A shared quota permits transfers between retrievers. Separate quotas preserve both workloads. The intervals are exploratory and pointwise.
