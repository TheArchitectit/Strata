# Muse Glimmer 30B: host-RAM FFN tiering and the sliding-window KV ring

`strata-muse` (built with `-DSTRATA_BUILD_MUSE_GLIMMER=ON`, CUDA) runs the dense 52-layer Muse
Glimmer pack (`muse-glimmer`). The whole model at IQ4_XS is 14.16 GiB, which on a 16 GiB card
leaves barely a gibibyte for K / V. Two things buy that headroom back without changing a single
number in the forward:

- **`--tier-hot N`** keeps attention, embeddings and the FFNs of the first `N` layers in VRAM;
  the FFN tensors (`ffn_gate`, `ffn_up`, `ffn_down`) of layers `N` and past live in pinned host
  memory and stream over PCIe.
- **The sliding-window KV ring**: the pack's `attention.sliding_window_pattern` marks 39 of the 52
  layers as windowed (`swa` = 2048 cells). Those layers keep only their window; the 13 full
  layers stay linear.

## Streaming the cold FFNs

Each cold layer's three tensors are pinned once at load (`cudaHostAlloc`) and laid out back to
back in a per-layer blob; the copy lands in one of two VRAM scratch blobs. At the head of layer
`l`'s FFN the engine waits that layer's blob and immediately issues the copy for the next cold
layer on a second, non-blocking stream, so a layer's 213 MiB transfer runs under the previous
layer's GEMVs. Two events per slot order the copy stream against the compute stream. The bytes
copied are the quantized bytes themselves, so a tiered build is bit-identical to a resident one —
greedy output has been the same at every split tested.

The cost is bandwidth, and the ceiling is the platform, not the kernel: a raw pinned host-to-device
copy of the same 213 MiB blob measures **7.4 GB/s** on the workstation-a box (i9-11900, PCIe 4.0 x16),
i.e. ~28 ms per cold layer per token, of which the overlap can only hide the layer's compute
(~3 ms). The split curve follows from that.

## Measured split (ctx 8192, greedy, 16 tokens, RTX 4080 SUPER)

| `--tier-hot` | decode t/s | VRAM free after load | tiered / token |
|---|---|---|---|
| 52 (all resident) | 6.65 | 1.08 GiB | 0 |
| 48 | 4.94 | 1.48 GiB | 808 MiB |
| 44 | 3.26 | 2.27 GiB | 1.6 GiB |
| 40 | 2.44 | 3.07 GiB | 2.4 GiB |

Every row produced the same 16 tokens. The first serialized implementation (copy, then multiply,
no overlap) measured 3.77 / 2.63 / 2.02 t/s at 48 / 44 / 40; moving to the two-blob pipeline was
worth ~30%.

## Context is now VRAM bound, not shared-memory bound

The attention kernel reads a row in tiles of 4096 scores and runs an online (flash) softmax over
them, so the shared-memory footprint is one tile (16 KiB) no matter how long the row is. A row
that fits one tile takes the plain softmax in the same arithmetic order as before; longer rows
rescale the running max and denominator per tile. The online path was validated by rebuilding
with a 128-position tile (64 tiles per row at ctx 8192) and getting the same greedy output.

What limits context now is the full-attention KV: 13 layers of fp16 K / V at 1 KiB per position,
plus the 82 MiB of window cells. Verified allocations and decodes: 65536 at `--tier-hot 48`
(0.77 GiB free), 131072 at 44 (0.75 GiB), 262144 at 36 (0.71 GiB). The pack's nominal million
tokens does not fit this card: the full-layer KV alone is ~13.6 GiB even before weights.

## Reproduce

```sh
strata-muse --model /mnt/data2/AI/Models/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf \
            --ctx 8192 --tier-hot 48 --tokens 200000 --n 16
```

The load line reports what stayed resident and what was tiered; the decode line reports the
generated-token count and t/s. In serve mode the same `--tier-hot` line applies.

## Speed status

These numbers are the exactness reference's naive path: one CUDA block per output row, no batched
rows, no graph capture. They are not a claim about the engine's final speed and should not be
compared against llama.cpp figures on this model yet.
