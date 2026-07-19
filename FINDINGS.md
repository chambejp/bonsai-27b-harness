# Bonsai 27B — tested findings (The Local Ceiling harness, 2026-07-18)

Setup: 60-probe suite (52 single-turn + 8 multi-step tool scenarios) across real
local-model tasks, all scored programmatically (no LLM judges). Same V100 32GB, same
engine (PrismML llama.cpp fork @ 79697f23a, 2026-07-17), sampling T=0.7 top_p=0.8
top_k=20. Thinking mode on for math/code/tool (matches PrismML's benchmark setup),
off for everyday tasks. Models: base Qwen3.6-27B at Q4_K_M (16.8GB) and Q6_K
(21.4GB) vs Bonsai ternary Q2_0 (7.2GB) and 1-bit Q1_0 (3.9GB).
Total scored generations: 396 (60×4 main + 39×4 seed study − overlap).

## Headline results

### 1. Quality: quantization costs almost nothing on this suite
Main run (seed 42, 60 probes): base-Q4 **50/60**, base-Q6 **50/60**, ternary
**49/60**, 1-bit **47/60**. Category table in results/summary.md. Notably identical
across all four: RAG-with-refusal 7/8, multilingual (RU/FR/ES) 6/6, tool loops 8/8.
The vendor's own numbers predicted tool-calling collapse (80→66) and the HF
discussions complain about Russian degradation — **neither reproduced** on short
realistic tasks. (Caveat: our tool scenarios are 2–6 calls; PrismML flags
*long-horizon* agentic work as weak, which we did not test.)

### 2. Overthinking: it's the base model, not the quantization
Seed study (13 thinking probes × 3 seeds, n=39/model):

| model | pass | hit 6144-token cap |
|---|---|---|
| base Q4_K_M | 35/39 | 10.3% |
| base Q6_K | 30/39 | **23.1%** |
| ternary | **35/39** | **5.1%** |
| 1-bit | 32/39 | 15.4% |

Seed-42 alone made 1-bit look like the loop-monster (3 unique never-terminating
failures); across seeds the effect washes out — **Q6_K overthinks worst, ternary
least**. Honest claim: reasoning non-termination is a Qwen3.6 trait with high seed
variance; 1.58/1-bit QAT does not measurably worsen it. n=39 ⇒ all gaps within
noise. (Reasoning-budget rescue test running — see follow-ups.)

### 3. Speed: fast, but far below the bandwidth ceiling (video #9 setup)
Decode on V100 (harness-measured, small ctx): 1-bit **54.7 tok/s**, ternary
**45.0**, Q4_K_M **33.6**, Q6_K **25.6**. Effective weight-bandwidth: Q4 ≈ 565GB/s
(~63% of V100's 900GB/s) vs 1-bit ≈ **213GB/s (~24%)**. The model is 4.3× smaller
but only 1.6× faster ⇒ compute-bound unpack/extraction path on Volta (fork commit
"speed up Q1_0 extraction with byte permutes" confirms extraction is a known hot
spot). If binary matmul hit Q4-level bandwidth efficiency: **~140 tok/s**.
Prefill (from server logs, 381-token prompt, ternary): 589 tok/s. Proper pp512/
pp2048 table: llama-bench run pending (results/llama-bench.md).

### 4. First-anywhere hardware datapoints
No published 3090/4090-absolute/P40/V100 numbers existed. **The 1-bit kernels run
on Volta (sm_70) out of the box** at the numbers above. VRAM in use: ~5.2GB for
1-bit incl. 8K ctx — a 27B in the footprint of a 7B-Q4.

**And on Pascal: 1-bit 27B runs on a Tesla P4 — 7.7GB, 75W, ~$90 used — at
14.1 tok/s generation / 36.1 tok/s prompt** (sm_61, 2K ctx, 3.97GB resident;
results/p4-smoke.log). Usable chat speed on a card that cannot hold a 13B at Q4.
Prompt-processing side clearly on a slow fallback path (more kernel-video fuel).
VRAM-tier story: 24GB gains speed+headroom; 12GB gains its first 27B (ternary,
~8.4GB peak @4K); 8GB runs the 1-bit comfortably (~5GB).

**P4 context ceiling: 32K context fits and runs at the same 14.0 tok/s** with
q8 KV cache + `--ctx-checkpoints 0` (p4-32k-q8kv.log; 16K/q8 also clean at 14.0
— context scaling is effectively free on this card thanks to hybrid attention
keeping full KV on only 16/64 layers). Checkpoints-off trade-off: prompt-cache
rewinds reprocess linear-attn layers from scratch — fine one-shot, minor cost in
chat. Server note: fork defaults to n_parallel=4 with kv_unified=true (each slot
still sees full n_ctx — harness results not context-compromised); pin `-np 1` on
tight-VRAM cards. Production visual: shoot the three owned cards side by side
(P4 / P40 / V100) for the tier segment.

> **CORRECTION 2026-07-18 evening:** "zero independent benchmarks" (research brief +
> finding text) is stale — two independent tests are now public and verified:
> ArmanJR Jetson Orin quality ladder (ternary ~91% retention agrees w/ us; 1-bit
> pays in math 100→64 and Persian 80→45 — scope 1-bit claims accordingly) and
> Kubesimplify RTX PRO 6000/DGX Spark speeds (also independently observed the
> 1-bit token-budget exhaustion). Volta/Pascal numbers remain unpublished — the
> capstone is still ours, and it decays daily.

## The fine print (all verified first-hand)

- **The PQ2_0 trap**: ternary repo ships three GGUFs; the prepacked
  `Ternary-Bonsai-27B-PQ2_0.gguf` fails with `invalid ggml type 142` in **PrismML's
  own current fork** (and everywhere else). Plain `Q2_0` works. This is the same
  error string in the LM Studio bug reports — user-facing footgun, not "broken
  ecosystem."
- **Upstream support is real**: mainline llama.cpp (checked at e3546c7, 2026-07-11)
  has both `GGML_TYPE_Q1_0=41` and `GGML_TYPE_Q2_0=42`. PrismML's "merged upstream"
  claim holds at source level for both plain formats. (Runtime confirmation on the
  stock build still pending.)
- **MTP heads stripped**: both Bonsai GGUFs = 851 tensors, zero `nextn.*` tensors;
  our MTP-preserving base requant has them (866). Their replacement is the DSpark
  external drafter — +1.9GB (Q4_1), i.e. ~half the 1-bit model's size again.
  MTP-based stacks lose native speculation moving to Bonsai. (DSpark speedup
  measurement pending.)
- **Marketing footprint nuance**: "5.9GB ternary" is the ideal-packing number; the
  shipped GGUF is 7.17GB.
- Base-model provenance: not pruning/distillation — QAT-style low-bit rebuild of
  Qwen3.6-27B (method/token budget undisclosed; whitepaper unread). Apache 2.0.

## Failure-mode color (for script use)
- 1-bit, summ-03: turned "40s→9s sync" into "4x faster" — derived/rounded number
  not present in source (our no-fabricated-numbers check caught it; base did not
  do this on the same seed).
- 1-bit, rewrite-05: produced correct resume content but ignored the bullet-format
  requirement (plain lines).
- Ternary, long-03: 19/20 flashcards — off-by-one on an exact-count instruction.
- Smoke test: asked for exactly five words, gave four ("Hello there, friend!").

## Follow-up results

### The one-flag fix for overthinking: `--reasoning-budget 2048`
13 thinking probes × 2 seeds, budget-capped vs unrestricted:
- **base Q6_K: 19/26 → 26/26 (perfect), caps 7 → 0**
- **1-bit: 20/26 → 24/26, caps 5 → 1**
Forcing thinking to close at 2048 tokens made both models *more* accurate, not
less — the tail of the thinking distribution is actively harmful. This is the
practical takeaway slide: one server flag turns the loop problem off.

### llama-bench (V100, fa=1, build 79697f23a) — prefill is NOT weight-bound
| model | pp512 | pp2048 | tg128 |
|---|---|---|---|
| Q4_K_M | 829 | 817 | 33.1 |
| Q6_K | 873 | 862 | 23.8 |
| ternary Q2_0 | **918** | 902 | 44.8 |
| 1-bit Q1_0 | 897 | 893 | **55.1** |
Prefill is essentially flat across formats (~830–918 t/s) — compute-bound, so
extreme quantization neither helps nor hurts it (contrast: turboquant's March
build tanked prefill 8.5x on Volta; PrismML's doesn't). Decode ladder confirms
the harness numbers. The kernel-video target is decode-side: 55 t/s at ~24%
bandwidth utilization vs Q4's 63% ⇒ ~140 t/s theoretical.

### DSpark speculative decoding — first attempt silently inert
With just `-md`, the fork loads the 1.7GB drafter but logs
`common_speculative_init: no implementations specified` and runs plain decode
(measured exactly 1.00x — a footgun worth showing on camera: you can "enable"
speculation, pay the VRAM, and get nothing). Requires `--spec-type draft-dspark` AND `--spec-draft-n-max 4` (hard error
otherwise: drafter block_size is fixed at 4). Three failure modes before the
first drafted token: wrong file (PQ2_0), missing --spec-type (silent), wrong
draft length (fatal).

**With speculation active** (acceptance 63–74% observed): ternary 45.5 → 52.0
tok/s (**1.14x**); 1-bit 55.3 → 57.0 (**1.03x — not worth 1.9GB on Volta**).
Vendor's 1.37x is an H100 number; on V100 the drafter overhead eats the margin
on the fast 1-bit target. Quality within noise (17/20 vs 18/20 on the subset).
Guidance: skip DSpark on older cards, or ternary-only for a modest win.

## Video verdict (draft, pending John)
Two videos. #8 = this test ("we tried to break the 4GB 27B — here's what actually
broke"): quality parity + overthinking-is-the-base + fine-print traps + bandwidth
cliffhanger. #9 = kernel optimization on Volta (nsys/ncu → fix), only if profile
shows a win; targets the ~140 tok/s number teased in #8. Thumbnail: real Bonsai
logo (secured: videos/_staging/bonsai-assets/bonsai-logo.svg) in terminal-ASCII
bonsai treatment, Colibrì-style. LoRA/QVAC-Fabric idea parked as video #10 seed.
