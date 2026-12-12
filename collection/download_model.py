"""Download the study NLLB model and its tokenizer to a local directory."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("models"))
    args = parser.parse_args()
    snapshot_download(
        repo_id="mijuanlo/nllb-200-distilled-600M-ct2-int8",
        local_dir=args.directory / "nllb-200-distilled-600M-ct2-int8",
    )
    snapshot_download(
        repo_id="facebook/nllb-200-distilled-600M",
        local_dir=args.directory / "nllb-200-distilled-600M-tokenizer",
        allow_patterns=[
            "config.json", "special_tokens_map.json", "tokenizer.json",
            "tokenizer_config.json", "sentencepiece.bpe.model",
        ],
    )


if __name__ == "__main__":
    main()
