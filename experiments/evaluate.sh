#!/usr/bin/env bash
# All six checkpoints must already be scored. No model loads or downloads.
set -euo pipefail
cd "$(dirname "$0")/.."
models=(clef qwen3.8-27b glide-27b kev-27b laya-421m karpo-31b)
for model in "${models[@]}"; do
    panels=(clinc150 banking77 retrieval_v1 massive_v1)
    if [[ "$model" == laya-421m ]]; then
        panels+=(full_v1)
    fi
    for dataset in "${panels[@]}"; do
        record="results/logits/$model/$dataset/verified.json"
        if [[ ! -s "$record" ]]; then
            echo "Missing $record. Score $model on $dataset with main.py first." >&2
            exit 1
        fi
    done
done
python experiments/analyze_massive.py --models "${models[@]}" --logit-dir results/logits --out-dir results/massive
python experiments/analyze_retrieval.py --models "${models[@]}" --logit-dir results/logits --out-dir results/retrieval
python experiments/paired_study.py
python experiments/paired_checks.py
python experiments/analyze_shifts.py
python experiments/set_calibration.py
python experiments/retriever_shift.py
python experiments/economics.py
python experiments/selective_baselines.py
python experiments/run_decision_audit.py
python experiments/analyze_risk.py --logit-dir results/logits --out-dir results/risk
python experiments/analyze_massive_risk.py --logit-dir results/logits --out-dir results/risk
python experiments/full_catalog.py
python make_tables.py --from-run results
