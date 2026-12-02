"""CLI entry point: ``python -m bootstrap <command>``.

Commands:
    fetch-artifacts      download the pre-built served model from S4
                         (CPU path)
    fetch-gsma           fetch GSMA telecom-standards subsets from
                         HuggingFace into the S4 corpus prefix
                         (GSMA_SOURCES / GSMA_PER_SOURCE /
                         GSMA_3GPP_RELEASE env knobs)
    upload-corpus        upload demo-corpus runbooks to S4
    upload-documents DIR upload a proprietary-document tree (markdown)
                         to the S4 documents prefix
    seed-corpus          parse the S4 corpus once with Docling, embed the
                         HybridChunker chunks into OGX, and write the FT
                         dataset (sdg/ft_dataset.jsonl) to S4
    run-sdg              run the SDG knowledge-tuning flows against the
                         vLLM teacher and write sdg/sdg_output.jsonl to S4
                         (VLLM_API_BASE / SDG_WAIT_SECONDS env knobs)
    sync-model           mirror the served model into S4 + the MLflow
                         registry: the HF snapshot of MODEL_ID (llm-service
                         paths) or, when MODEL_URL is set, the single GGUF
                         it points at (cpu-dev path)
    fetch-checkpoint URI DIR
                         materialize a raw-prefix checkpoint from S4 into
                         DIR (the pipeline eval endpoint's initContainer;
                         refuses a prefix without the completion marker)
    promote-checkpoint   stage + register an OSFT checkpoint, but only
                         when its eval gate report passed (GAP-14);
                         flags: --gate-report --base-model
                         [--training-data --training-samples]
                         [--checkpoint-s3-uri (pipeline: promote from the
                         TrainJob's raw S4 prefix)]
    launch-trainjob      apply the pipeline's per-run OSFT TrainJob and
                         wait for completion (flag-rich, parsed by
                         bootstrap.trainjob)
    eval-endpoints       stand up / tear down the pipeline's per-run eval
                         endpoints (tuned-model InferenceService + bridge
                         Service + per-run BFF; flag-rich, parsed by
                         bootstrap.eval_endpoints)
"""

import logging
import sys

from bootstrap.artifacts import fetch_artifacts
from bootstrap.checkpoint_sync import fetch_checkpoint
from bootstrap.eval_endpoints import main as eval_endpoints_main
from bootstrap.gsma_fetch import fetch_gsma
from bootstrap.model_sync import sync_model
from bootstrap.promote import main as promote_main
from bootstrap.s4 import DOCUMENTS_S3_PREFIX
from bootstrap.sdg_run import run_sdg
from bootstrap.seed_corpus import seed_corpus
from bootstrap.trainjob import main as trainjob_main
from bootstrap.upload_corpus import upload_corpus

COMMANDS = (
    "eval-endpoints",
    "fetch-artifacts",
    "fetch-checkpoint",
    "fetch-gsma",
    "launch-trainjob",
    "promote-checkpoint",
    "run-sdg",
    "seed-corpus",
    "sync-model",
    "upload-corpus",
    "upload-documents",
)
# Commands taking positional arguments: command -> count.
ARG_COMMANDS = {"fetch-checkpoint": 2, "upload-documents": 1}
# Flag-rich commands: parsed by their own argparse modules.
COMMAND_PARSERS = {
    "eval-endpoints": eval_endpoints_main,
    "launch-trainjob": trainjob_main,
    "promote-checkpoint": promote_main,
}


def main(argv: list[str] | None = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    command, args = (argv[0], argv[1:]) if argv else ("", [])
    if command in COMMAND_PARSERS:
        return COMMAND_PARSERS[command](args)
    expected = ARG_COMMANDS.get(command, 0)
    if command not in COMMANDS or len(args) != expected:
        usage = f"usage: python -m bootstrap <command> [args]\ncommands: {', '.join(COMMANDS)}"
        print(usage, file=sys.stderr)
        return 2

    if command == "fetch-artifacts":
        results = fetch_artifacts()
    elif command == "fetch-checkpoint":
        checkpoint_dir = fetch_checkpoint(args[0], args[1])
        print(f"{args[0]} -> {checkpoint_dir}")
        return 0
    elif command == "fetch-gsma":
        results = fetch_gsma()
    elif command == "run-sdg":
        results = run_sdg()
    elif command == "sync-model":
        results = sync_model()
    elif command == "upload-corpus":
        results = upload_corpus()
    elif command == "upload-documents":
        results = upload_corpus(corpus_dir=args[0], prefix=DOCUMENTS_S3_PREFIX)
    else:
        results = seed_corpus()
    for source, destination in results.items():
        print(f"{source} -> {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
