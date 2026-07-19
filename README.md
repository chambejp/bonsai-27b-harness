# bonsai-27b-harness

A 60-probe, real-task test harness for PrismML's **Bonsai 27B** low-bit
rebuilds (1-bit `Q1_0` and ternary `Q2_0`) against the **Qwen3.6-27B** base
model they were trained from. Same prompts, same GPU, same engine — every
generation scored programmatically (regex, JSON validation, a fake tool
server), no LLM judges.

Built for a video on [The Local Ceiling](https://www.youtube.com/@TheLocalCeiling),
where we found (V100 32GB, PrismML llama.cpp fork @ `79697f23a`):

| model | quality /60 | decode tok/s (tg128) | hit thinking cap (n=39) |
|---|---|---|---|
| base Q4_K_M (16.8 GB) | 50 | 33.1 | 10.3% |
| base Q6_K (21.4 GB) | 50 | 23.8 | **23.1%** |
| ternary Q2_0 (7.2 GB) | 49 | 44.8 | 5.1% |
| 1-bit Q1_0 (3.9 GB) | 47 | **55.1** | 15.4% |

Full write-up in [FINDINGS.md](FINDINGS.md); per-probe scores in
[results/](results/). Highlights: reasoning non-termination is a *base-model*
trait (Q6_K is the worst offender), `--reasoning-budget 2048` turns it off
(Q6: 19/26 → 26/26 clean completions), and the 1-bit build runs a 27B at 32K
context on a $90 Tesla P4 from 2016 at 14 tok/s (`results/p4-32k-q8kv.log`).

## What it tests

- **52 single-turn probes** across coding, reasoning/math, summarization,
  rewriting, RAG-with-refusal, multilingual (RU/FR/ES), and instruction
  following — see [probes.json](probes.json).
- **8 multi-step tool scenarios** (thermostats, calendars, email triage)
  against a fake tool server that checks every call —
  [tool_scenarios.py](tool_scenarios.py).
- Thinking mode on for math/code/tool probes (matching PrismML's own
  benchmark setup), off for everyday tasks. Sampling T=0.7, top_p=0.8,
  top_k=20, fixed seed.

## Related work (independent tests we cite)

- ArmanJR's Jetson Orin quality ladder — where 1-bit actually pays (math,
  Persian): https://github.com/ArmanJR/PrismML-Bonsai-vs-Qwen3.5-Benchmark
- Kubesimplify's RTX PRO 6000 / DGX Spark test (also saw the token-budget
  exhaustion): https://blog.kubesimplify.com/bonsai-27b-rtx-pro-6000-dgx-spark
- PrismML's announcement and weights:
  https://prismml.com/news/prismml-releases-bonsai-27b ·
  https://huggingface.co/prism-ml/Bonsai-27B-gguf ·
  https://huggingface.co/prism-ml/Ternary-Bonsai-27B-gguf

## Install (before you run anything)

1. **Build PrismML's llama.cpp fork** with CUDA (we tested at commit
   `79697f23a`; mainline llama.cpp ≥ `e3546c7` also carries the `Q1_0`/`Q2_0`
   types):

   ```bash
   git clone https://github.com/prism-ml/llama.cpp ~/1bitllama/llama.cpp
   cd ~/1bitllama/llama.cpp
   cmake -B build -DGGML_CUDA=ON && cmake --build build -j
   ```

   The harness expects `llama-server` at
   `~/1bitllama/llama.cpp/build/bin/llama-server` (edit `FORK_SERVER` in
   `run_harness.py` if yours lives elsewhere).

2. **Download the models** into `~/models/` (edit `MODELS_DIR` otherwise):
   `Qwen3.6-27B-Q4_K_M.gguf`, `Qwen3.6-27B-Q6_K.gguf`, the
   `Ternary-Bonsai-27B-gguf` repo (use the plain `Q2_0` file — the prepacked
   `PQ2_0` fails to load with `invalid ggml type 142`, see FINDINGS), and the
   `Bonsai-27B-gguf` repo.

3. **Python 3.8+**. No pip installs — stdlib only.

4. A CUDA GPU. `run_harness.py` pins itself to the first V100 it finds via
   `nvidia-smi -L`; on other cards, replace `v100_index()` with your GPU
   index.

## Quickstart

```bash
python3 run_harness.py --list            # show models + probe counts
python3 run_harness.py --model base-q4km # run one model (starts/stops its own server)
python3 run_harness.py --all             # the full grid
python3 run_harness.py --summary         # rebuild results/summary.md
```

Results append to `results/<model>.jsonl` and are resumable — already-scored
probe ids are skipped, so a crashed run continues where it left off.

Knobs (env vars):

| var | effect |
|---|---|
| `HARNESS_SEED` | sampling seed (default 42; our seed study used 42/43/44) |
| `HARNESS_SUFFIX` | appended to the results filename (e.g. `-seed43`) |
| `HARNESS_CATEGORIES` | comma-separated category filter |
| `HARNESS_PER_CAT` | cap probes per category (0 = all) |
| `HARNESS_SERVER_ARGS` | extra llama-server flags — e.g. `--reasoning-budget 2048` |

Example — reproduce the overthinking fix:

```bash
HARNESS_SUFFIX=-budget2048-s42 HARNESS_SERVER_ARGS="--reasoning-budget 2048" \
  python3 run_harness.py --model base-q6k
```

## What's in results/

Every `.jsonl` row is one scored generation: probe id, full model output,
pass/fail, and the reason. `summary.md` is the rebuilt category table.
`llama-bench.md` is the speed ladder (pp512/pp2048/tg128). The `p4-*.log`
files are the raw Tesla P4 runs (32K ctx, q8 KV cache,
`--ctx-checkpoints 0`), and `run-*.log` are the harness stdout logs the
video's terminal shots replay.

## Scoring philosophy

Deterministic-ish by construction, honest about the rest: temperature is
PrismML's own recommended 0.7 (not 0), so we ran a 3-seed study on the
thinking probes before claiming any gap — at n=39/model, the quality gaps
are within noise and we say so. Every scorer is code you can read in
`run_harness.py` (`score()`), including the check that caught a 1-bit model
inventing a "4x faster" number that appeared nowhere in its source text.
