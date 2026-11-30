"""CLI entry point: ``python -m bootstrap <command>``.

Commands:
    fetch-artifacts   download pre-built artifacts from S4 (CPU path)
    upload-corpus     upload demo-corpus runbooks to S4
    seed-corpus       parse the S4 corpus once with Docling, embed the
                      HybridChunker chunks into OGX, and write the FT
                      dataset (sdg/ft_dataset.jsonl) to S4
    sync-model        mirror the model-cache PVC snapshot into S4 (GPU path)
"""

import logging
import sys

from bootstrap.artifacts import fetch_artifacts
from bootstrap.model_sync import sync_model
from bootstrap.seed_corpus import seed_corpus
from bootstrap.upload_corpus import upload_corpus

COMMANDS = ("fetch-artifacts", "upload-corpus", "seed-corpus", "sync-model")


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if len(argv) != 1 or argv[0] not in COMMANDS:
        print(f"usage: python -m bootstrap {{{','.join(COMMANDS)}}}", file=sys.stderr)
        return 2

    if argv[0] == "fetch-artifacts":
        results = fetch_artifacts()
    elif argv[0] == "upload-corpus":
        results = upload_corpus()
    elif argv[0] == "sync-model":
        results = sync_model()
    else:
        results = seed_corpus()
    for source, destination in results.items():
        print(f"{source} -> {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
