# Fine-tune the assistant with Training Hub

The OSFT trainer reads the SDG dataset from S4, fine-tunes the base model with Red Hat Training Hub, and uploads one Hugging Face checkpoint for evaluation. The static Helm TrainJob and the Data Science Pipelines TrainJob both use the chart's `osft-trainer` Kubeflow Trainer v2 runtime.

## Training flow

1. The trainer validates the OpenAI `messages` JSONL and tokenizes each user and assistant exchange with the model's chat template. It limits the token and label arrays to `osft.maxSeqLen` while retaining an assistant token for training. `osft.maxTokensPerGpu` sets the per-GPU token budget. Both default to 1024.
2. Kubeflow passes the rendezvous settings to the Python launcher, and Training Hub starts one worker per visible GPU. Set `osft.numNodes` for the number of trainer pods and `osft.resources` for GPUs and host memory per pod. For gated models, `make deploy` or `make hf-token-secret` creates the optional `hf-token` Secret from `HF_TOKEN`.
3. Training Hub 0.12.1 uses Mini Trainer 0.9.0. For GPT-OSS, the SVD subspace applies to the Q, K, V and output attention projections. The fused expert tensors use regular optimizer updates. FSDP2 shards the model across GPUs and recomputes activations per transformer block during backward passes.
4. The coordinator publishes the final checkpoint and `train_metadata.json` under `checkpoints/<base>/<name>`. The pipeline promotes a checkpoint to `models/<base>/osft/<name>` after the evaluation gate passes.

Use `osft.resumeFromCheckpoint` or `--resume-from-checkpoint` to start from a complete S4 checkpoint. The trainer stages its weights and records the source URI as lineage. The new run starts a fresh optimizer and needs a new `osft.checkpointName` on the static chart path.

## GPT-OSS 20B memory budget

Mini Trainer expands the MXFP4 expert weights to BF16 on the coordinator for loading and requantizes the experts to MXFP4 for export. Other weights in the export stay in BF16. The estimates below use 21 billion parameters and a global effective batch size of 32. A full GPT-OSS 20B training run is needed to measure the peaks.

| Budget | Calculation and starting configuration |
| --- | --- |
| GPU memory | Weights at two bytes per parameter take about 42 GB (39.1 GiB). Budget another 42 GB for BF16 gradients and 84 GB for two BF16 optimizer moments. These states total about 39.1 GiB per GPU across four GPUs or 19.6 GiB per GPU across eight. Activations, layer gathers, SVD workspace, and rank-zero requantization add to those estimates. The largest expert tensor has about 531 million elements, so each temporary FP32 copy during export adds about 2 GiB on rank zero. The GPU overlay defaults to eight pods with one GPU each, sized for 48 GB cards. With 80 GB GPUs, start with four total workers and adjust `osft.numNodes` and `osft.resources` to match your topology. |
| Host memory | Request and limit 80 GiB per trainer pod for model loading, the coordinator's BF16 gather, MXFP4 export, and temporary buffers. The L40S nodes on the development cluster have approximately 58 GiB allocatable per node. Use larger hosts for the full model. |
| `/scratch` | The 60 GiB limit holds one ~13 GB MXFP4 input and one ~13 GB export. A resumed run from an older ~42 GB BF16 export uses about 55 GB (51.2 GiB) for input and final weights. The job writes one final export and disables epoch and optimizer-state checkpoints. Leave the remaining space for tokenized data and temporary files. |

## Run from the workspace

Use Python 3.12 on a CUDA host with the GPU capacity shown above. Run from the repository root with the SDG JSONL path and an empty output directory.

```sh
PET_NPROC_PER_NODE=gpu \
  uv run --python 3.12 --package noka-osft-trainer --group train python -m noka_osft.train \
    --base-model=openai/gpt-oss-20b \
    --train-data-path=/path/to/sdg_output.jsonl \
    --output-dir=/path/to/output/model \
    --unfreeze-rank-ratio=0.25 \
    --max-seq-len=1024 \
    --max-tokens-per-gpu=1024
```

With `S4_*` settings configured, the trainer accepts an `s3://` dataset path and uploads the result.

### Run a quantized development smoke test

Use `--base-model=tiny-random/gpt-oss-mxfp4 --epochs=1 --effective-batch-size=4` with a small SDG JSONL file and one CUDA GPU. Set `PET_NPROC_PER_NODE=1` for the command above. The fixture has random weights and exercises MXFP4 loading and export for development checks. [Tiny GPT-OSS MXFP4 fixture](https://huggingface.co/tiny-random/gpt-oss-mxfp4)

Run the trainer's unit tests from the root with `uv run --python 3.12 --package noka-osft-trainer pytest packages/osft-trainer/tests`. Add `--group train` before `pytest` to include the training dependencies.
