# Restored strata-muse vs PR3 — final benchmark report (2026-12-20)

This report measures the `engine/src/museglimmer/` tree restored by [cobra91/Strata-DualGPU PR #56](https://github.com/cobra91/Strata-DualGPU/pull/56) against the reviewed PR3 binary, and against the live serving numbers published with PR3.

- **PR3** is the Q8 performance PR, [Niko1221/Strata PR #10415](https://github.com/Niko1221/Strata/pull/10415); its reviewed head is `759c985b0`.
- **PR2** is the serve PR, [Niko1221/Strata PR #10414](https://github.com/Niko1221/Strata/pull/10414).

## Setup

RTX 4080 SUPER, CUDA 12.4, SM 89, Muse-Glimmer-1.5-30B-Uncensored IQ4_XS pack, Q8 KV, `--max-context 131072 --kv q8 --tier-hot 52 --chunk 256`. The `muse_bench.py` harness loads each binary once, generates 128 tokens per depth with `ignore_eos`, and starts each cold case with a distinct first token. Raw log: [docs/bench-results/2026-12-20-muse-restore/muse_bench_restore_run1.txt](bench-results/2026-12-20-muse-restore/muse_bench_restore_run1.txt).

Paths shown are from our box; substitute your own build, model and log locations.

Binaries:

- **restored**: `/mnt/data2/strata-10460-restore/build/strata-muse`, branch `restore-strata-muse` at `1a78cfcfc` and later (the [restore PR #56](https://github.com/cobra91/Strata-DualGPU/pull/56), base `0746448cf`).
- **control**: `/mnt/data2/muse-perf.RR6MeV/pr3-build/strata-muse`, PR3 head `759c985b0`.

## Restored vs control, full matrix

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

Prompt speed is within **0.4%** at every depth from 1,024 up, including both cache cases. The 16-token shallow case is **1.65%** faster on the restored build. Decode is within **0.3%** everywhere. Output token IDs are identical at all seven depths the harness compares (the shallow case plus the six 128-token depths): `MATCH ... 128/128` on every one. The two cache rows generate one token, so they are timing checks only.

## Against the published PR3 matrix

PR3's published combined matrix is 163.99 / 154.80 / 149.99 / 142.89 / 130.78 / 111.90 prompt t/s and 26.40 / 22.90 / 21.14 / 18.32 / 14.49 / 10.20 decode t/s at 1k / 4k / 8k / 16k / 32k / 65k. The PR3 control run today reproduces it within 0.05–0.1%; the restored build sits within the same noise band on the other side (for example 65k 111.91 vs 111.90).

## Against the live serving numbers

The live 49k serving run on the PR3 binary measured 120.6 t/s prompt and 12.0 t/s decode. Linear interpolation of the matrix between 32,768 and 65,536 tokens gives ~121 t/s prompt and 12.0–12.3 t/s decode at 49k, so the live run is within ~1% on prompt and ~3% on decode. The restored curve is the same curve within noise, so the same serving numbers apply to it.

## Quality gates

- `muse_parity.sh` on the restored binary with `MUSE_KV="--kv q8 --tier-hot 44"`: strict 1000/2048 ok, 2049/2100 chunk parity ok, tier-hot 44 ok, q8 ok.
- Token identity between the two binaries: 128/128 at every compared depth.

## Real-tool and live serve tests (restored binary)

- `engine/tests/muse_tools.py`: `ok: llama.cpp tool name, argument and channel`; `ok: safe rewind reused, stale rewind rebuilt`.
- Live HTTP on the restored engine behind the PR2 serve tree (`/v1` on :8092, isolated launch): `/props` caps all as expected (tools, tool calls, system role, preserve reasoning; parallel false); forced Anthropic `tool_choice` → `tool_use get_weather(city="Paris")`; forced OpenAI function choice → `tool_calls get_weather(city="Paris")`; thinking-disabled short prompt → `end_turn '4'`; `logprobs` → 400.
- The systemd :8092 service is back on the PR3 binary afterwards.

Note: the launcher tree in `strata-muse15` predates the PR2 Muse caps code; live capability checks must run from the PR2 tree.

## DFlash-2 on CUDA: final state

The restored tree defined `STRATA_MUSE_DFLASH` only under `__HIPCC__`, so a CUDA build silently ignored `--dflash`. Opening the define and the `muse_dflash.cuh` include to CUDA fixes that; the draft path compiles cleanly for CUDA (it has no HIP-only constructs).

Two loader/verification bugs then caused the official drafters' proposals to be rejected:

- `project_bf16` used `N` as the input width and always computed 16 rows, so every BF16 attention-output/ffn-down projection and every prompt tap past row 15 was wrong.
- The selector logits skipped the target's `logit_scale` and `softcap`, so raw logits swamped the selector reranking.

With both fixed, both roster drafters accept drafts. The final tree also uses the loaded mask id for the mask row instead of a fixed token id, and applies the draft attention's sliding window per row.

Natural prompt (64 greedy tokens, `--tier-hot 24`, ctx 8192, q8 KV, `--draft-tokens 8`):

| drafter | proposals | accepted | decode t/s | no-drafter t/s |
|---|---:|---:|---:|---:|
| ggml-org BF16 | 214 | 36 | 2.58 | 1.24 |
| unsloth Q8_0 | 206 | 37 | 2.59 | 1.24 |

Output token IDs are identical with and without the drafter in both runs. The 4080's tiered config is slow overall (host FFN), so the ~2.1x ratio is the number that matters; on the resident 52-layer profile the drafter needs ~2.1 GiB free and does not fit beside the 14.16 GiB target + q8 KV at 16 GB without tiering.

### History: the old DFlash1 pack

The first pack tried, `/mnt/data2/AI/Models/dflash-kquant.gguf` (an older Gufo format), lacked `dflash.conv_kernel_size`, `dflash.conv_group_size`, `dflash.selector_rank`, `dflash.selector_top_k`, `dflash.attention.causal` and `tokenizer.ggml.mask_token_id`, and had no selector or conv tensors. The loader initially stopped at `unsupported dflash.attention.causal`. After the loader was relaxed (optional conv/selector metadata and tensors, causal absent allowed, block projections taking the pack's type mix, and a target-lm-head argmax in place of the selector lattice), the pack loaded and proposed, but the target accepted 0 of 22 drafts at 16k. The pack's `fc.weight` (5 x 6656 → 6656 over `target_layers`) points to an EAGLE-style tap-conditioned input that the embedding-only block did not build. Neither `llama-muse15` nor Gufo at `ba4ba672` implemented this variant's driver, so there was no local oracle at that point.

The oracle that could be run agreed with the engine: llama.cpp (server, `-md dflash-kquant.gguf`, CUDA) reported `max possible draft: 0` and `draft acceptance = 0.00000 (0 accepted / 39 generated)`. The 0/22 was therefore **not a port defect** — that old pack does not produce usable drafts under the reference implementation either. It is history, not the DFlash-2 conclusion.

The official `ggml-org/Muse-Glimmer-1.5-30B-GGUF` BF16 pack (5.2 GiB, full selector set; the unsloth Q8_0 variant included the same shapes) then exposed the two port bugs above. One additional loader fix was needed first: `fc.weight` is sliced by its own quant block (BF16 here, Q4_0 in the small pack) instead of assuming Q4_K.

## KV snapshot prototype (cross-process resume)

Prototype in the restored engine: `MUSE_KV_SNAPSHOT=<path>` writes the reusable q8 KV cells plus the token sequence after each finished request; `MUSE_KV_RESUME=<path>` preloads it before the first request, checking context, prefill chunk, layer count, head geometry, KV type and a model fingerprint, and refusing a mismatched file. Driver: [engine/tests/muse_kv_snapshot_test.py](../engine/tests/muse_kv_snapshot_test.py).

32,768-token prompt, same token id in both runs (`130`):

| path | wall | engine prompt_ms | snapshot |
|---|---:|---:|---:|
| fresh prefill + save | 250.33 s (save adds 0.17 s for 280.7 MB) | 250,255 | 280.7 MB |
| restart + resume | 0.31 s | 184 ms (last token only) | — |

Scale: a 100k-token conversation snapshot is ~857 MB and restores in roughly half a second, replacing ~13 minutes of prefill. Windowed layers store only their ring; full layers store the prefix actually used. The prototype is not wired to the serve protocol yet (environment flags only).

The path is hardened now: the header carries the prefill chunk and a model fingerprint (`general.name` plus the GGUF file size under FNV-1a) that resume checks; a save writes `<path>.tmp` beside the snapshot and atomically renames it into place, so a crash leaves the previous snapshot intact; and a resume with `--dflash` loaded is discarded, because the draft rings are not saved.

## Conclusion

The restored engine is not a downgrade. It carries the same optimizations, produces identical output tokens at every compared depth, and matches the PR3 control on prompt within 0.4% (1.65% faster at the shallow case) and on decode within 0.3%; the live 49k serving figures carry over. [PR #56](https://github.com/cobra91/Strata-DualGPU/pull/56) therefore restores the reviewed implementation and its quality gates without costing anything measurable. DFlash-2 now drafts with both official roster drafters (36/214 and 37/206 accepted, ~2.1x decode), and the KV snapshot prototype resumes a 32k-token conversation in 0.31 s. Remaining caveats: the snapshot is still an environment-flag prototype, and DFlash on the resident 52-layer profile needs tiering to fit 16 GB.
