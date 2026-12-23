#!/usr/bin/env bash
# Compatibility entry point for the intent study, including the Laya controls.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python -m experiments.study analyze --scope intent
