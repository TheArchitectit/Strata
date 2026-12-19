// include/strata/museglimmer/engine.hpp - the Muse Glimmer 30B / 1.5-30B (GGUF architecture muse-glimmer) reference
// path: exactness first, one token at a time, the whole model resident on one GPU.  Checked against llama.cpp's
// src/models/muse-glimmer.cpp (greedy tokens).  See src/museglimmer/muse_ref.cu.
#pragma once

namespace strata::museglimmer {

/// strata-muse-ref --model FILE [--tokens IDS] [--n N] [--ctx N] [--dump-logits FILE].  Returns the process exit code.
int ref_main(int argc, char** argv);

}  // namespace strata::museglimmer
