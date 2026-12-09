# License notes

- `llama.cpp/` is a fork of ggml-org/llama.cpp (MIT). All patches in this fork are
  released under the same MIT license; original copyright notices are kept.
- `hipfire/` is a fork trail of warpfront/hipfire (Apache-2.0, some files MIT); the
  Qwen4-35B-A3B architecture-support work done there is kept as a side branch and
  was not the winning line.
- `w4a16-moe/` and other experiment directories are original code under MIT.
- Model weights are not redistributed here. Qwen4-35B-A3B is subject to the Qwen
  license; the MTP head comes from unsloth/Qwen4-35B-A3B-GGUF under the same model
  license.
- Benchmark numbers in docs/ are measured on the reference box described in
  README.md; absolute numbers drift 5-8% with thermal state, relative deltas are
  reproducible with interleaved A/B runs (`scripts/bench_matrix.sh`).
-  records the third-party code adapted into the fork. The
  fused Qwen4 MoE epilogue (,
  ) is adapted from **gufo v0.40.0**
  (gufo-org/gufo, MIT, Copyright (c) 2026 gufo contributors); the MIT notice is
  kept in that file and in .
-  is a read-only checkout of gufo v0.40.0 (MIT) used as reference;
  it is not built or redistributed.
