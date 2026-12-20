# Conformal Prediction for Decision Models with Changing Candidate Lists

**Vasilii Kostiumov** · [Experiments](experiments/README.md) · [Results](tables/) · [Citation](#citation)

How reliable is a prediction set when the question stays the same but the available answers change? We vary the length and composition of candidate lists, then track which correct and incorrect answers a system gives automatically when it accepts only singleton sets.

## Main results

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

The two prespecified comparisons concern **pooled LAC for Clef and Qwen**. Both 97.5% interval lower bounds exceed 3 percentage points. All other comparisons are exploratory. Bars for those comparisons show pointwise 95% intervals from paired contributor resampling with recalibration.

Grouping by list length and retrieval gap narrows the observed coverage gaps. For Qwen it also sends 873 more lists for review and removes 474 automatic errors. For Clef the direction of the error change remains uncertain (+30.4 per 1,000 lists, 95% interval −19.3 to +51.5).

## Getting started

Recompute the table above and check the cost audit with Python 3.12. This reads aggregate counts and requires only the standard library.

```bash
git clone https://github.com/vasillik/conformal-decision-models-code.git
cd conformal-decision-models-code
python3 make_tables.py
```

For a small end-to-end simulation and the CPU tests, install [uv](https://docs.astral.sh/uv/) and run

```bash
uv sync --locked --group dev
uv run --locked python -m cdm.conformal.toy
uv run --locked python -m pytest -m "not data" -q
```

To run the models, follow the [reproduction guide](experiments/README.md). It covers dataset preparation, a CPU example with Laya, GPU inference, recalibration, paired bootstrap intervals and table generation.

## Datasets and experiments

| Study | Question | Tables |
|---|---|---|
| CLINC150 and BANKING77, §5.1 | How do random and nearest distractors affect coverage at K = 5, 10 and 20? | [Controlled lists](tables/controlled.csv) |
| All three datasets, §§5.2–5.3 | How often is the true label retrieved and retained? | [TF-IDF and BGE-M3](tables/retrieval.csv) · [MASSIVE groups](tables/massive.csv) |
| Automatic decisions, §5.4 | Which changes in review workload accompany the change in errors? | [Decisions](tables/decisions.csv) · [Cost audit](tables/cost.csv) |
| Fixed review capacity, §5.5 | How does ranking compare with accepting singletons at the same total volume? | [Matched quotas](tables/ranking.csv) |
| Full label space, §5.6 | What changes when Laya sees all 150, 77 or 60 intents? | [Full catalogs and short lists](tables/full_catalog.csv) |

The [model configurations](configs/models/) pin the six checkpoints. [Source code](src/cdm/) implements list construction, model adapters, conformal scores and statistical analyses. The repository includes aggregate results and the fixed BANKING77 class index. It excludes request texts, contributor IDs, individual predictions and model weights.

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
