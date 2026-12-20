# Restored strata-muse vs PR3 engine — benchmark report (2026-12-20)

Purpose: measure the engine restored by PR cobra91/Strata-DualGPU#56 (the pre-deletion `engine/src/museglimmer/` tree) against the reviewed PR3 binary, and against the live serving numbers already published in #10415.

Setup: RTX 4080 SUPER, CUDA 12.4, SM 89, IQ4_XS pack, Q8 KV, `--max-context 131072 --kv q8 --tier-hot 52 --chunk 256`, chunk 256, the standard `muse_bench.py` harness (128 generated tokens per depth, ignore_eos, distinct first token per cold case). Raw log: `muse_bench_restore_run1.txt`.

Binaries:

- restored: `/mnt/data2/strata-10460-restore/build/strata-muse` (PR #56, base `0746448cf`)
- control: `/mnt/data2/muse-perf.RR6MeV/pr3-build/strata-muse` (head `759c985b0`)

## Cold prompt / decode, full matrix

| prompt tokens | restored prompt t/s | PR3 prompt t/s | restored decode t/s | PR3 decode t/s | matched tokens |
|---:|---:|---:|---:|---:|---:|
| 16 (shallow) | 85.15 | 83.77 | 29.59 | 29.56 | 128/128 |
| 1,024 | 164.64 | 163.99 | 26.41 | 26.39 | 128/128 |
| 4,096 | 155.40 | 154.81 | 22.93 | 22.89 | 128/128 |
| 8,192 | 150.31 | 149.95 | 21.17 | 21.16 | 128/128 |
| 16,384 | 143.01 | 142.94 | 18.32 | 18.34 | 128/128 |
| 32,768 | 130.80 | 130.80 | 14.48 | 14.47 | 128/128 |
| 65,536 | 111.91 | 111.80 | 10.21 | 10.19 | 128/128 |
| cache-cold 4,224 | 154.64 | 154.05 | 23.15 | 23.09 | — |
| cache-warm 4,096 suffix | 133.00 | 132.51 | 23.09 | 23.09 | — |

Every row is within 0.3% and the output tokens are identical at all six depths (the harness reports `MATCH ... 128/128` for every case).

## Against the published #10415 matrix

Published combined: 163.99 / 154.80 / 149.99 / 142.89 / 130.78 / 111.90 prompt and 26.40 / 22.90 / 21.14 / 18.32 / 14.49 / 10.20 decode at 1k / 4k / 8k / 16k / 32k / 65k. The PR3 control run today reproduces it within 0.05–0.1%; the restored build sits within the same noise band on the other side (e.g. 65k 111.91 vs 111.90).

## Against the live serving numbers

Live 49k serving run on the PR3 binary: prefill 120.6 t/s, decode 12.0 t/s. The matrix interpolates to ~124 t/s prompt and ~12.2 t/s decode at 49k, so the live run is consistent. The restored build's curve is the same curve, so the same serving numbers apply to it.

## Quality gates

- `muse_parity.sh` on the restored binary with `MUSE_KV="--kv q8 --tier-hot 44"`: strict 1000/2048 ok, 2049/2100 chunk parity ok, tier-hot 44 ok, q8 ok.
- Token identity between the two binaries: 128/128 at every depth.

## Conclusion

The restored engine is not a downgrade: it carries the same optimizations and produces identical tokens, at the same speed within run-to-run noise. #56 therefore restores the reviewed implementation and its two quality gates without costing anything measurable.

## Real-tool and live serve tests (restored binary)

- `engine/tests/muse_tools.py`: `ok: llama.cpp tool name, argument and channel`; `ok: safe rewind reused, stale rewind rebuilt`.
- Live HTTP on the restored engine behind the PR2 serve tree (`/v1` on :8092, isolated launch): `/props` caps all as expected (tools, tool calls, system role, preserve reasoning; parallel false); forced Anthropic `tool_choice` → `tool_use get_weather(city="Paris")`; forced OpenAI function choice → `tool_calls get_weather(city="Paris")`; thinking-disabled short prompt → `end_turn '4'`; `logprobs` → 400.
- The systemd :8092 service is back on the PR3 binary afterwards.

Note: the launcher tree in `strata-muse15` predates the PR2 Muse caps code; live capability checks must run from the PR2 tree.

## KV snapshot prototype (cross-process resume)

Prototype in the restored engine: `MUSE_KV_SNAPSHOT=<path>` writes the reusable q8 KV cells plus the token sequence after each finished request; `MUSE_KV_RESUME=<path>` preloads it before the first request (checks ctx, layer count, head geometry; refuses a mismatched file). Driver: `muse_kv_snapshot_test.py`.

32,768-token prompt, same token id in both runs (`130`):

| path | wall | engine prompt_ms | snapshot |
|---|---:|---:|---:|
| fresh prefill + save | 250.33 s (save adds 0.17 s for 280.7 MB) | 250,255 | 280.7 MB |
| restart + resume | 0.31 s | 184 ms (last token only) | — |

Scale: a 100k-token conversation snapshot is ~857 MB and restores in roughly half a second, replacing ~13 minutes of prefill. Windowed layers store only their ring; full layers store the prefix actually used. Not wired to the serve protocol yet (env flags, prototype), and the DFlash draft rings are excluded.

## DFlash-2 on CUDA: enabled, blocked by the drafter file

In the restored tree `STRATA_MUSE_DFLASH` was defined only under `__HIPCC__`, so a CUDA build ignored `--dflash` entirely. With the define and the `muse_dflash.cuh` include opened to CUDA, the draft path compiles cleanly (no HIP-only constructs in it).

It now activates, and the first blocker is the drafter GGUF: `/mnt/data2/AI/Models/dflash-kquant.gguf` (general.name `Hf_Museglimmer`, 1.55 GiB, 58 tensors) is an older Gufo format. It lacks `dflash.conv_kernel_size`, `dflash.conv_group_size`, `dflash.selector_rank`, `dflash.selector_top_k`, `dflash.attention.causal` and `tokenizer.ggml.mask_token_id`, and has no selector or conv tensors, so the loader stops at the first check (`unsupported dflash.attention.causal`; absent is not the same as 0 in the strict `expect`). A drafter written for this loader (or an old-format path in `muse_dflash.cuh`) is needed before CUDA DFlash-2 numbers can be measured.

## DFlash1 packs: load and propose, acceptance unverified

The loader now accepts the older pack (`selector_hidden.weight` absent): conv/selector metadata and tensors become optional, `dflash.attention.causal` may be absent, block projections take Q4_K/Q5_K/Q6_K/F16/BF16/Q8_0, and the proposal path runs the block and then argmaxes the target lm head per row instead of the selector lattice. `fail()` now `_exit`s, because a failure inside a request deadlocked in stdio teardown with the stdin reader thread.

State: the pack loads (1.6 GiB), generation completes, and proposals are produced — but the target accepted **0 of 22** drafts at 16k, so the v1 forward (mask/position or attention detail) is not yet equivalent to the reference driver. The driver for v1 is not in `llama-muse15`, so the next step is the Gufo reference or a v1-compatible drafter for comparison before any number is quoted.

### DFlash1: ingest attempt and findings

The draft also attends its own history, so a v1 request now ingests the prompt through the five draft blocks before generation (`DFlash::ingest`), and target taps are skipped for v1. Result: proposals are produced consistently (no hangs, no crashes) but remain wrong — 0 of 22 accepted, row 0 at the anchor already disagrees with the target. The pack's `fc.weight` (5 x 6656 -> 6656 over `target_layers`) points to an EAGLE-style tap-conditioned input, which the current embedding-only block does not build. Neither `llama-muse15` nor Gufo at `ba4ba672` implements this variant's driver, so there is no local oracle for its proposals yet.

### Oracle result: llama.cpp also accepts 0 drafts from this pack

Running the same draft with llama.cpp (server, `-md dflash-kquant.gguf`, CUDA) reports `max possible draft: 0` and `draft acceptance = 0.00000 (0 accepted / 39 generated)`. The 0/22 measured in this engine therefore is not a port defect: the old pack does not produce usable drafts under the reference implementation either. CUDA DFlash numbers need a drafter this loader and llama.cpp both accept.

### Official drafter loads; acceptance still 0

`ggml-org/Muse-Glimmer-1.5-30B-GGUF` publishes `dflash-...-BF16/Q8_0/Q4_0` and unsloth/meta-models publish variants; the BF16 pack (5.2 GiB) has the full selector set. Two loader fixes were needed for it: `fc.weight` is sliced by its own quant block (BF16 here, Q4_0 in the small pack) instead of assuming Q4_K, and the block projections already accept the pack's type mix. It loads (5164 MiB VRAM at `--tier-hot 24`, ctx 8192) and proposes (92 proposals in a 4096-token run) but the target accepted 0. Debugging the verification path is the next step; the drafter itself is now a real, official one.

### DFlash-2 working: both roster drafters accept

Two bugs caused the 0-acceptance: `project_bf16` used N as the input width and always computed 16 rows (wrong for BF16 attn_output/ffn_down and prompt taps past row 15), and the selector logits skipped the target's logit_scale/softcap so raw logits swamped the selector reranking.

Natural prompt (64 greedy tokens, tier-hot 24, ctx 8192, q8 KV, `--draft-tokens 8`):

| drafter | proposals | accepted | decode t/s | no-drafter t/s |
|---|---:|---:|---:|---:|
| ggml-org BF16 | 214 | 36 | 2.58 | 1.24 |
| unsloth Q8_0 | 206 | 37 | 2.59 | 1.24 |

Output tokens identical with and without the drafter. The 4080's tiered config is slow overall (host FFN), so the 2.1x ratio is what matters; on the resident 52-layer profile the drafter needs ~2.1 GiB free and does not fit beside 14.16 GiB target + q8 KV at 16 GB without tiering.
