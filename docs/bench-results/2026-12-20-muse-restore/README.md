# 2026-12-20: restored strata-muse vs the PR3 engine

Raw evidence for the restore benchmark. The report is [docs/MUSE_GLIMMER_RESTORE_BENCH.md](../../MUSE_GLIMMER_RESTORE_BENCH.md); this folder keeps the harness and the unedited log it produced.

## Hardware and software

- GPU: NVIDIA GeForce RTX 4080 SUPER (16 GB), CUDA 12.4, SM 89
- Model: Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf (14.16 GiB on the GPU)
- Engine options: `--max-context 131072 --kv q8 --tier-hot 52 --chunk 256`
- Restored build: `build/strata-muse`, branch `restore-strata-muse` at `1a78cfcfc` and later ([cobra91/Strata-DualGPU PR #56](https://github.com/cobra91/Strata-DualGPU/pull/56), base `0746448cf`)
- Control build: `/mnt/data2/muse-perf.RR6MeV/pr3-build/strata-muse` ([Niko1221/Strata PR #10415](https://github.com/Niko1221/Strata/pull/10415), head `759c985b0`)

## Method

`muse_bench.py` loads each binary once and drives it over the engine's stdio protocol. Every request uses `ignore_eos` and asks for an exact token count. The cold cases start with a distinct first token so a later request cannot reuse an earlier prefix; the warm case differs at token 4,096 and is checked to reuse exactly the 4,096-token prefix. Prompt and decode milliseconds are the engine's own timings. The restored build ran first, then the control build in the same session; candidate token IDs are compared with the first build (the log's `MATCH` lines). One run per binary; the report relies on the deltas being small and the token matches being exact, not on a single-run absolute.

## Files

- [muse_bench.py](muse_bench.py) — the harness (`python3 muse_bench.py EXE [EXE ...]`, `MUSE_MODEL` set; optional `MUSE_FLAGS`, `MUSE_BENCH_DEPTHS`, `MUSE_SERVICE`). SHA-256 `c1f2a7d3e619b40adb33036ab63bc4469cfce769c4e6f5dc0cba2633b801b8e5`.
- [muse_bench_restore_run1.txt](muse_bench_restore_run1.txt) — the raw stdout of both builds in that order. SHA-256 `189f9ade7eeae8b1986dbee7cb98e9a318fb767ad86fe48e7852e825ef939647`.
- The KV snapshot driver is not duplicated here: it already lives at [engine/tests/muse_kv_snapshot_test.py](../../../engine/tests/muse_kv_snapshot_test.py).

The DFlash-2 acceptance runs used the official `ggml-org` BF16 and `unsloth` Q8_0 drafters with the same engine, `--tier-hot 24`, context 8,192 and `--draft-tokens 8`; their numbers are in the report.
