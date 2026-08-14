# Low-Latency Quantized LLM Inference Server

A from-scratch LLM inference server: continuous batching scheduler, custom KV cache
manager, and a fused int4 CUDA kernel, built on top of `transformers` + `bitsandbytes`.

Model: `Qwen/Qwen2.5-3B-Instruct` (chosen over Llama-3-8B class models to fit the
6GB VRAM budget of the dev GPU — see Hardware notes below).

## Phase 1 — Baseline server

Single-request FastAPI server, fp16, no batching. This is the control group every
later phase is benchmarked against.

### Setup (WSL2 / Linux)

```bash
python3 -m venv ~/venvs/llm-inference-server   # keep the venv off any /mnt/c path — see note below
source ~/venvs/llm-inference-server/bin/activate
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
huggingface-cli login --token <your_hf_token>
```

> **Windows/WSL2 note:** creating the venv directly on a `/mnt/c/...` path breaks —
> pip's nested vendored packages don't create/delete cleanly through the DrvFs mount.
> Keep the venv on the native Linux filesystem (`~/venvs/...`); the project code can
> still live on the Windows-side Desktop path.

### Run locally

```bash
cd /path/to/llm-inference-server
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

### Test

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is the capital of France?", "max_new_tokens": 64}'
```

Response includes `latency_s` and `tokens_per_s` for quick manual benchmarking.
Note: the first request after startup pays a one-time CUDA warmup cost — always
benchmark from the second request onward.

### Docker

```bash
docker build -t llm-inference-server:phase1 .

docker run -d --rm --gpus all -p 8000:8000 \
  --env-file .env \
  llm-inference-server:phase1
```

Copy `.env.example` to `.env` and fill in your own `HF_TOKEN` first. Never bake the
token into the image itself — pass it at `docker run` time only.

### Hardware notes

Dev GPU is an RTX 4050 Laptop (6GB VRAM). Qwen2.5-3B-Instruct in fp16 uses
~5.9GB, leaving only ~230MB free — confirmed via `nvidia-smi` during testing.
This means:
- Phase 1/2 (single in-flight request) fit fine.
- Phase 3/4 (multiple concurrent sequences + growing KV cache) will need either
  the 4-bit quantized model or a small hard cap on concurrent sequences to avoid
  OOM. This will be measured empirically in Phase 3/4, not assumed.

### Results (baseline, single request, post-warmup)

| Metric | Value |
|---|---|
| Model | Qwen2.5-3B-Instruct, fp16 |
| VRAM used | 5.9 GB / 6.1 GB |
| Generation throughput | ~10 tokens/s |

## Phases 2-6

Not yet implemented — see task list / repo structure below.

## Repo structure

```
/server        - FastAPI app, request queue
/scheduler     - continuous batching logic, KV cache manager
/kernels       - CUDA kernel + pybind bindings
/quantization  - quantization scripts, calibration
/benchmarks    - load testing scripts, result graphs
Dockerfile
```
