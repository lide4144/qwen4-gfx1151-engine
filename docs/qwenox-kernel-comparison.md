## Kernel-level comparison: our fork vs Qwenox engine (same box, same GGUF, 8k prefill)

From rocprofv3 traces captured in qwenox-profile-artifacts/traces (llama-8k = our
fork at commit 2ad6718; qwenox-8k = Qwenox feat/qwen4-35b-a3b serve path).

| role | our fork (12.54 s kernel) | Qwenox (8.33 s kernel) | gap |
| --- | --- | --- | --- |
| dense+MoE GEMM (MMQ/rocBLAS/hipBLASLt) | 6866 ms, 9360 launches | 3682 ms dense + 2267 ms MoE, 5123 | ours has ~1.0-1.5 s more GEMM/glue |
| HC (hyper-connection) | 1311 ms, 2524 | 405 ms (fused `k_gr_scatter_norm_inj_bf16_v2`), 1139 | **~0.9 s** |
| conversions/quantisation | 1150 ms, 12704 + (other 606 ms, 16543) | 404 ms other, 7425 | **~1.3 s** of glue+launches |
| GDN | 1043 ms | 858 ms (`k_gdn_fused`) | ~0.2 s |
| attention | 874 ms | 661 ms (`k_qsa_wmma_u`) | ~0.2 s |
| norm | 211 ms | 57 ms (fused into HC/GDN kernels) | ~0.15 s |
| MoE reduce | 418 ms | (inside fused MoE) | - |
| **dispatches** | **46,035** | **15,136** | 3x fewer |

Qwenox's hot kernels (names map to src/engine/engine_kernels.h + parts/*.inc):
- `Cijk_..._MT96x128x64/MT128x64x64/MT64x48x64/MT96x96x32` hipBLASLt dense GEMMs
  (~30% of its time, tuned tile shapes for the 35B projection dims)
- `k_moe_gg<type,J,...>` grouped expert GEMMs (BN tiles, fused tail) ~24%
- `k_gdn_fused` single fused GDN kernel (7.4%)
- `k_qsa_wmma_u` QSA sparse attention (5.4%)
- `k_gr_scatter_norm_inj_bf16_v2` fused hyper-connection scatter + gated norm +
  inject (4.4%) - one kernel replaces our dsv4_hc_pre + hc_post_norm + several
  elementwise/copy kernels
- `k_gemm_wmma<...>` custom WMMA dense GEMM for shapes hipBLASLt does not like (6.8%)

Actionable priorities for our fork (est. savings on the 12.54 s pass):
1. Fuse HC pre + gated norm + post/scatter into 1-2 kernels (and eliminate the
   bf16 conversion around it): ~0.9-1.1 s (~+7-9% pp8192).
2. Kill the conversion/quantisation glue: use bf16 in place where the model
   produces/consumes bf16, remove redundant convert_unary + tiny elementwise
   kernels: ~0.8-1.2 s.
3. Fuse GDN conv+recurrence+gating further (ours 1043 vs 858): ~0.2 s.
4. Attention: our FA 874 vs their QSA 661; their QSA union kernel wins at 8k: ~0.2 s.
5. MoE: their grouped kernel at BN=... with fused tails vs our MMQ + separate
   reduce (418 ms); could fold more (also see i4r path for a bigger win).
Sum: a realistic ~2.3-2.7 s of the 12.54 s = +18-22% end-to-end before touching
GEMM efficiency, which is how they reach 2329-2470 vs our 1370.
