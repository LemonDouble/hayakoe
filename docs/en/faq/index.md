# FAQ

A collection of frequently asked advanced configuration topics.

## Changing the Cache Path

If the default cache path (`./hayakoe_cache/`) does not suit your needs, there are two options.

```bash
# Environment variable
export HAYAKOE_CACHE=/var/cache/hayakoe
```

```python
# Directly in code
tts = TTS(cache_dir="/var/cache/hayakoe")
```

HuggingFace and S3 sources are downloaded under this root, while local sources are read directly from their original path without copying.

## Loading Models from Private HuggingFace or S3

To use speakers from a private HF repo or models stored in an S3 bucket, specify the source URI.

If using an S3 source, install the extras first.

```bash
pip install hayakoe[s3]
```

```python
tts = (
    TTS(
        device="cuda",
        bert_source="s3://models/bert",
        hf_token="hf_...",                     # for private HF repo
        cache_dir="/var/cache/hayakoe",
    )
    .load("my-voice", source="s3://models/voices")
    .prepare()
)
```

S3-compatible endpoints (MinIO, Cloudflare R2, etc.) can be specified via the `AWS_ENDPOINT_URL_S3` environment variable.

## Viewing Internal Logs

Following [loguru's library convention](https://loguru.readthedocs.io/en/stable/resources/recipes.html#configuring-loguru-to-be-used-by-a-library-or-an-application), HayaKoe emits no internal logs by default and does not change the host application's logging configuration.

If you need internal logs such as model download and loading progress, turn them on yourself.

```python
from loguru import logger

logger.enable("hayakoe")
```

## How Much More Memory Does Loading Multiple Speakers Use

Since BERT is shared across all speakers, the per-speaker increase is only the much lighter synthesizer portion.

I ran bench scripts on my local machine out of curiosity, but note that numbers vary by hardware, OS, torch version, and ORT build — **focus on the increase trend rather than absolute values**.

::: info Measurement Environment
- CPU — AMD Ryzen 9 3950X (16 cores), WSL2
- GPU — NVIDIA RTX 3080 (10 GB), Driver 610.88
- Software — ONNX Runtime 1.23.2, PyTorch 2.11.0 (CUDA 13.0)
- Text — Two Japanese sentences (including sentence boundary, ~50 characters)
- Speakers — `jvnv-F1-jp`, `jvnv-F2-jp`, `jvnv-M1-jp`, `jvnv-M2-jp`
- Each scenario was run in a separate Python process (to prevent heap contamination)
:::

### Memory by Speaker Count (Loaded but Idle)

| Speakers | CPU (ONNX) RAM | GPU (PyTorch) RAM | GPU VRAM |
| :------- | -------------: | ----------------: | -------: |
| 1        | ~1.1 GB        | ~1.2 GB           | ~1.7 GB  |
| 4        | ~2.1 GB        | ~1.3 GB           | ~2.5 GB  |

Dividing the increase from 3 additional speakers by 3, the approximate per-speaker cost is:

- **CPU RAM** — ~+330 MB / speaker
- **GPU VRAM** — ~+280 MB / speaker

### Running 4 Speakers Simultaneously

In real services, multiple speakers might run concurrently, so we measured **sequential 4 runs** and **concurrent 4 threads** separately (peak during synthesis).

| Scenario         | CPU RAM peak | GPU RAM peak | GPU VRAM peak |
| :--------------- | -----------: | -----------: | ------------: |
| 1 speaker synth  | ~1.7 GB      | ~2.1 GB      | ~1.7 GB       |
| 4 speakers seq   | ~2.7 GB      | ~2.1 GB      | ~2.7 GB       |
| 4 speakers conc  | ~2.9 GB      | ~2.2 GB      | ~3.1 GB       |

Even with concurrent execution, memory does not quadruple.

Concurrent execution stops at about +200 MB more CPU RAM and about +400 MB more GPU VRAM than sequential execution.

### Reproducing Locally

Scripts are included under `docs/benchmarks/memory/` in the repository.

```bash
# Single scenario
python docs/benchmarks/memory/run_one.py --device cpu --scenario idle4

# All 10 scenarios (CPU/GPU x idle1/idle4/gen1/seq4/conc4) in separate processes
bash docs/benchmarks/memory/run_all.sh
```

- `run_one.py` runs one scenario and prints a single JSON line.
- `run_all.sh` runs all scenarios in separate Python processes, collecting results into `results_<timestamp>.jsonl` beside the script.
- RAM is measured by polling RSS with `psutil` every 50ms for the peak, and VRAM uses the `torch.cuda.max_memory_allocated()` value directly.
- Synthesis scenarios (`gen1`, `seq4`, `conc4`) call `torch.cuda.reset_peak_memory_stats()` after warmup to exclude torch.compile cold start from the peak.

For the most accurate numbers, run the measurement on your own environment and compare.
