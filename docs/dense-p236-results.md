# P2/P3/P6 dense-layer wins: artifacts and measurements

Tree: llama.cpp @ 02a8309 + uncommitted changes (see `git status` in the tree).
Binaries: patched `llama.cpp/build-hip`, pristine snapshot `llama-pristine-02a8309/build-hip`
(built from `git archive HEAD` of 02a8309).

Environment switches (all default on, gfx1151-only):
* `LLAMA_HIP_QWEN4_DENSE_LT=0`     master off
* `LLAMA_HIP_QWEN4_HC_DOWN_LT=0`   P2 HC down hipBLASLt
* `LLAMA_HIP_QWEN4_ROUTER_BF16=0`  P3 router bf16
* `LLAMA_HIP_QWEN4_SE_GATE_UP=0`   P6 merged SE gate+up
* `LLAMA_HIP_QWEN4_DENSE_LT_SCAN=0` use heuristic algo 4 instead of the one-time timing scan

## pp8192 A/B (llama-bench -p 8192 -n 0 -r 1 -ngl 999 -t 8 -b 4096 -ub 1024 -fa on)
Counterbalanced A/B, B/A, A/B; each run 17-19 s, GPU 52-67 C at start, no foreign compute
process during any of the six runs (`bench.csv`, `bench.log`).

| arm | tok/s |
|---|---|
| A pristine (02a8309) | 1384.87, 1416.21, 1404.51 (median 1404.51) |
| B patched (P2+P3+P6) | 1458.62, 1473.93, 1459.45 (median 1459.45) |

Median delta **+3.91 %** (5.833 -> 5.613 s/pass); per-round paired deltas +5.32 / +4.08 / +3.91 %,
mean +4.44 %.

## Parity
* PPL, wikitext-2 test and a zh corpus, 8 chunks x 2048, f16 KV, -fa on, greedy: en 5.4029
  (A, reproduced exactly) -> 5.3984 (B) = -0.08 %; zh 32.2283 -> 32.1954 = -0.10 % (`ppl.txt`).
* Greedy 64 tokens, temp 0, seed 42: en/zh/long (~1.7 k-token prefill) byte-identical after
  stripping the banner/timing lines (`A.*.norm` vs `B.*.norm`); the code prompt differs by one
  reasoning sentence. Not bit-exact, so the quality gate was run.
* 32-case quality gate (llama-server, q8_0 KV, 131072 ctx): patched 30/32, pristine 30/32. Both
  fail `json/string_array`; the tools failure differs (`translate_zh` vs `file_limit`), i.e. the
  gate is neutral and partly flaky in this harness (`quality-patched.json`,
  `quality-pristine.json`).

## Not measured
Per-item attribution: the co-tenant (qwenox validation) held the GPU at 94-96 C / 100 % for most
of the window; per-arm runs that overlapped it were discarded (e.g. an all-off control run
measured 1010 tok/s with a foreign process active). The kill switches and `wait_run_r.sh` /
`items.sh` are in place to finish this in a quiet window.

## Backend ops
test-backend-ops -o MUL_MAT -p type_a=q4_K -b ROCm0: 144/144 passed (ROCm0 OK).
