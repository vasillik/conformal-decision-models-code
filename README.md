# Conformal Prediction for Decision Models with Changing Candidate Lists

**Vasilii Kostiumov** · [Experiments](experiments/README.md) · [Results](tables/) · [Citation](#citation)

How reliable is a prediction set when the question stays the same but the available answers change? We vary the length and composition of candidate lists, then track which correct and incorrect answers a system gives automatically when it accepts only singleton sets.

[Reproduce the study](experiments/README.md#complete-study) · [Check the reported results](#getting-started) · [Numerical checks](experiments/README.md#numerical-checks)

The study covers four English datasets, six systems and two retrieval methods. The two prespecified models are Clef and Qwen3.8-27B. We estimate the coverage contrast separately on MASSIVE and FewRel.

## Intent classification on MASSIVE

![Coverage gaps and changes in wrong automatic answers on MASSIVE for six systems](tables/overview.png)

On MASSIVE en-US, both retrievers return 20 candidates for each of 2,929 requests. The **coverage gap** is the difference in coverage between lists with a large and a small separation of the two highest retrieval scores, among lists containing the correct label. The last two columns count changes across **all 5,858 lists**, including 441 retrieval misses.

| Model | Pooled gap (pp) | Grouped gap (pp) | Δ automatic | Δ wrong |
|---|---:|---:|---:|---:|
| Clef | 13.90 | 2.62 | +201 | +178 |
| Qwen3.8-27B | 10.61 | -0.04 | -873 | -474 |
| GLiDE-27B | 10.39 | 0.69 | +152 | +181 |
| Kev-27B | 10.02 | -2.87 | -886 | -412 |
| Laya-421M | 9.58 | 0.88 | -202 | -82 |
| Karpo-31B | 10.52 | 0.75 | -170 | -53 |

The two prespecified MASSIVE comparisons concern **pooled LAC for Clef and Qwen**. Both 97.5% interval lower bounds exceed 3 percentage points. The remaining MASSIVE comparisons are exploratory. Bars for those comparisons show pointwise 95% intervals from paired contributor resampling with recalibration.

Grouping by list length and retrieval gap narrows the observed coverage gaps. For Qwen it also sends 873 more lists for review and removes 474 automatic errors. For Clef the direction of the error change remains uncertain (+30.4 per 1,000 lists, 95% interval −19.3 to +51.5).

## Transfer to relation classification on FewRel

We tested the same six systems on 2,944 new entity pairs from 64 known relations. At K = 20, the annotated relation appeared in 5,240 of 5,888 lists. Retrieval recall therefore caps end-to-end coverage at **88.99%**. The gap below measures coverage on hits. The error counts include misses and compare two ways to select automatic predictions at the **same acceptance count within each retriever**.

| Model | Pooled gap (pp) | Interval | Accepted | Wrong, grouped LAC | Wrong, ranking |
|---|---:|---:|---:|---:|---:|
| Clef | 3.82 | 97.5% [1.57, 5.87] | 2,806 | 545 | 424 |
| Qwen3.8-27B | 2.41 | 97.5% [0.35, 4.70] | 1,322 | 211 | 165 |
| GLiDE-27B | 2.53 | 95% [0.84, 4.36] | 4,940 | 918 | 833 |
| Kev-27B | 3.45 | 95% [1.55, 5.65] | 2,751 | 478 | 357 |
| Laya-421M | 3.65 | 95% [1.65, 5.68] | 480 | 240 | 126 |
| Karpo-31B | 3.47 | 95% [1.70, 5.63] | 4,759 | 905 | 820 |

**The direction carried over. The prespecified magnitude did not replicate.** Neither 97.5% interval lies entirely above three percentage points. Grouping by length and retrieval gap reversed the sign for Clef (−3.71 pp) and Qwen (−4.44 pp). Across all six systems, grouping reduced both errors and automatic decisions.

In an exploratory comparison, ranking by the model and retrieval margins yielded 7.81–20.55 fewer errors per 1,000 lists than grouped LAC at the matched quotas. The [paired intervals](tables/fewrel_quota.csv) are pointwise. These results concern a balanced split of known relations. See the [FewRel protocol and commands](experiments/README.md#fewrel).

## Getting started

Recompute both tables and check the cost audit with Python 3.12. This reads aggregate counts and requires only the standard library.

```bash
git clone https://github.com/vasillik/conformal-decision-models-code.git
cd conformal-decision-models-code
python3 make_tables.py
```

For a small end-to-end simulation and the CPU tests, install [uv](https://docs.astral.sh/uv/) and run

```bash
uv sync --locked --group dev
uv run --locked python -m experiments.study plan
uv run --locked python -m cdm.conformal.toy
uv run --locked python -m pytest -m "not data" -q
```

To run the models, follow the [reproduction guide](experiments/README.md). It covers dataset preparation, a CPU example with Laya, GPU inference, recalibration, paired bootstrap intervals and table generation.

## Datasets and experiments

| Study | Question | Tables |
|---|---|---|
| CLINC150 and BANKING77, §5.1 | How do random and nearest distractors affect coverage at K = 5, 10 and 20? | [Controlled lists](tables/controlled.csv) |
| Three intent datasets, §§5.2–5.3 | How often is the true label retrieved and retained? | [TF-IDF and BGE-M3](tables/retrieval.csv) · [MASSIVE groups](tables/massive.csv) |
| Automatic decisions, §5.4 | Which changes in review workload accompany the change in errors? | [Decisions](tables/decisions.csv) · [Cost audit](tables/cost.csv) |
| Fixed review capacity, §5.5 | How does ranking compare with accepting singletons at the same total volume? | [Matched quotas](tables/ranking.csv) |
| Full label space, §5.6 | What changes when Laya sees all 150, 77 or 60 intents? | [Full catalogs and short lists](tables/full_catalog.csv) |
| FewRel 1.0, §5.7 | Does the gap replicate for relations between entities? | [Coverage](tables/fewrel.csv) · [Retrieval](tables/fewrel_retrieval.csv) · [Matched quotas](tables/fewrel_quota.csv) |

The [model configurations](configs/models/) pin the six checkpoints. [Source code](src/cdm/) implements list construction, model adapters, conformal scores and statistical analyses. The repository includes aggregate results and the frozen CLINC150 and BANKING77 class-name indices. It excludes request texts, contributor IDs, individual predictions and model weights.

The [appendix checks](experiments/README.md#additional-analyses) include paired bootstrap contrasts, common retrieval hits, the allocation of automatic decisions, order and text controls, and sensitivity to scoring precision and temperature.

## Citation

```bibtex
@unpublished{kostiumov2026changing,
  author = {Kostiumov, Vasilii},
  title = {Conformal Prediction for Decision Models with Changing Candidate Lists},
  year = {2026},
  note = {Manuscript},
  url = {https://github.com/vasillik/conformal-decision-models-code}
}
```

## Related work and contact

Earlier work on vision-language models is available in [VLM-Uncertainty-Bench](https://github.com/EnSec-AI/VLM-Uncertainty-Bench) and its [paper](https://arxiv.org/abs/2402.14418). For questions about these experiments, [open an issue](https://github.com/vasillik/conformal-decision-models-code/issues).
