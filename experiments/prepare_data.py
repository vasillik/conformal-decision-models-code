"""Build the four short-list panels and the full-inventory control on CPU."""

import argparse
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download
from huggingface_hub.constants import HF_HUB_CACHE

import build_catalog
import build_lists
import build_massive
import build_retrieval
import freeze_holdout

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/data"


def fetch_inputs():
    # Keep the original Parquet snapshots for filtering overlaps across corpora.
    for dataset in ("clinc150", "banking77"):
        cfg = yaml.safe_load((CONFIG / f"{dataset}.yaml").read_text())
        parts = ("train", "test", "validation") if dataset == "clinc150" else ("train", "test")
        for split in parts:
            hf_hub_download(
                cfg["hf_id"],
                f"{cfg.get('hf_config', 'data')}/{split}-00000-of-00001.parquet",
                revision=cfg["hf_revision"],
                repo_type="dataset",
            )


def fetch_encoder(embedding):
    for file in (
        "1_Pooling/config.json",
        "config.json",
        "config_sentence_transformers.json",
        "modules.json",
        "pytorch_model.bin",
        "sentence_bert_config.json",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        hf_hub_download(embedding["model"], file, revision=embedding["revision"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fewrel-only", action="store_true", help="Fetch FewRel and BGE-M3 only")
    if parser.parse_args().fewrel_only:
        import fewrel_source

        fewrel_source.prepare(download=True)
        fetch_encoder(yaml.safe_load((CONFIG / "fewrel_v1.yaml").read_text())["embedding"])
        return
    fetch_inputs()
    fetch_encoder(build_retrieval.CFG["embedding"])
    cache = Path(HF_HUB_CACHE)
    for dataset in ("clinc150", "banking77"):
        build_lists.main([str(CONFIG / f"{dataset}.yaml")])
    freeze_holdout.freeze(cache, download=True)
    build_retrieval.build(build_retrieval.LISTS, cache, verify=False)
    build_massive.build(cache, verify=False)
    build_catalog.build()
    rows, _ = build_catalog.load_panel()
    print(f"Verified the full inventory for {len(rows):,} requests.")


if __name__ == "__main__":
    main()
