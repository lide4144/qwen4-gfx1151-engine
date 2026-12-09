# Gufo v0.40 长上下文预填充零衰减机制深度分析与 llama.cpp 移植方案

> **分析对象**：Gufo v0.40（只读源码 `/root/workspace/gufo-src`，MIT 协议），聚焦 `src/models/qwen4_35b_a3b/` 与 `src/runtime/hip/`。  
> **硬件与模型基准**：AMD Strix Halo（Ryzen AI Max+ 395, Radeon 8060S, gfx1151, 40 CU / 20 WGP, 2 MB L2, 32 MB MALL, ~210 GB/s 实测 UMA 带宽），ROCm 10.1，Qwen4-35B-A3B（40 层 = 30 GDN + 10 QSA Full-Attn，16 Q / 2 KV 头，GQA=8，`head_dim=256`，`compress_ratio=4`，`indexer_top_k=2048`，256 专家 / top-8）。

---

## 核心结论（先讲人话）

**Gufo 在 8K → 64K 几乎不掉速（2564 → 2458 tok/s，仅 `-4.1%`，即每 token 仅增加 `+0.017 ms`），并不是靠单一黑科技，而是靠一套“两端夹击”的系统级设计**：

1. **一端压死长上下文增量（把我们的 `+0.119 ms/tok` 增量压到 `+0.035~0.045 ms/tok`）**：
   - **从 2048 token（而非 8192/16384）就开启稀疏 QSA**，消灭“8K 走稠密、16K/32K 掉进慢速稀疏”的断崖；
   - **核内 LDS Union + 4-bit 成员位图 + 2 级软件流水线（`WmmaCausalAttentionKernel`）**，干掉 `QSA_UNION` / `qsa_expand` / `rows[]` / `keep[]` 全部 DRAM 往返，把稀疏 FA 单 cell 成本打到与稠密持平；
   - **Indexer 评分严格按 20 MiB 分块（`select_score_floats_ <= 5M`）驻留 32 MB MALL** + FP16 紧凑 `block_k`，让 score 矩阵几乎不碰 DRAM。
2. **另一端在长上下文反向赚回权重分摊（`-0.020~0.030 ms/tok` 负增长，直接对冲掉大部分二次项）**：
   - **动态宽块预填充（`kWidePrefillChunkTokens = 14208` + 128 tail）**：8K 跑 1 次（8192 tok，权重 3.66 MB/tok，256 tok/专家），64K 跑 5 次（4×14208 + 8704，权重降到 **2.29 MB/tok，少读 37% 权重！**，444 tok/专家 = 3.5 个满载 `BN=128` 瓦片），再加上跨块 PLE n-gram 异步预取，**64K 在非注意力部分比 8K 反而更便宜**；
   - **防止宽块冲爆 32 MB MALL 的三道护栏**：GEMM 4096-token 分组光栅化（`GroupedRasterTile`）、跨 Attention/MoE 延迟残差合并（`HcCombineMoeF16Kernel` 省掉 128–450 MB 残差读写）、全链路 F16/Q8t 中间激活复用——这恰好解开了我们之前 `-ub 1024 → 4096` 时“MoE 快了 220 ms，但非 MoE 暴涨 +443 ms”的谜团。

---

## A. Gufo v0.40 长上下文几乎不掉速的机制逐条拆解

### A1. 预填充动态宽块策略与“长上下文反向摊薄权重”

* **源码位置与关键常量**：
  * `src/models/qwen4_35b_a3b/weight_source.hpp:160` — `WeightSource::PreferredPrefillChunk()` = **`4096`**（窄块基线）
  * `src/models/qwen4_35b_a3b/engine.cpp:44-47` — **`kWidePrefillChunkTokens = 14208`**，**`kPrefillTailTokens = 128`**（合并尾部短残块，最大单块 **`14336`**；`14336 + 2048(indexer_top_k) = 16384` 正好填满 2 的幂次 `index_k` 环形缓冲）
  * `src/models/qwen4_35b_a3b/engine.cpp:900-915` — `Session::SyncImpl()`：若 `tokens.size() > exec.narrow_batch()`（4224），调用 `exec.AcquireWidePasses()`；并将块边界向下对齐到 `compress_ratio = 4` 的整数倍（避免跨块拆散 selection block）
  * `src/models/qwen4_35b_a3b/kernels/rocm/executor.cpp:1340-1348, 1571-1602, 4386-4401` — `Executor::AcquireWidePasses()` / `ReleaseWidePasses()` / `WidePassScope`：按需通过 HIP VMM（`scratch_arena_->MapTransient()`）映射一套 **4.6 GiB 临时宽块行缓冲**（仅在无并发 decode 时启用，进入 decode 即释放，不常驻显存）
  * `src/models/qwen4_35b_a3b/kernels/rocm/kernels.hip.cpp:5225-5242, 8766` — **`kRasterTokens = 4096`**，`GroupedRasterTile<BN>()`
  * `src/models/qwen4_35b_a3b/kernels/rocm/executor.cpp:2649-2653` — `RouteHints()`：宽块 prefill 对 routed experts 统一按 **`128` token/tile** 分桶（`RoutedPairF16Kernel` 与 `RoutedF16Gemm` 共用同一份 `tiles_host_`）
* **为什么有效**：
  1. **权重读取次数暴降 + 8K→64K 反向摊薄**：
     * 8K：1 次前向（8192 tok），全模型权重读 **1 次**（约 3.66 MB/tok），每专家均值 `8192×8/256 = 256` tok（2 个 `BN=128` tile）。
     * 32K：3 次前向（14208 + 14208 + 4352），权重读 **3 次**（2.75 MB/tok，**-25%**），87% token 落在 **444 tok/专家**（3.5 个 tile）。
     * 64K：5 次前向（4×14208 + 8704），权重读 **5 次**（2.29 MB/tok，**-37%**），87% token 落在 **444 tok/专家**。
     * 按 ~210 GB/s 实测带宽与每专家 Q4_K/Q5_K 解码固定开销折算，**64K 相比 8K 仅靠块宽拉大就反向赚回 ~0.020–0.025 ms/tok（约 1.3–1.6 s）**，直接抵消了大半长上下文注意力/indexer 增长！
  2. **为什么 14,208 不把 32 MB MALL 冲炸？**
     * 稠密 GEMM（`W8A8BlockedWmmaGEMMKernel` 和 `DenseF16GEMMKernel`）全部使用 **`GroupedRasterTile<BN>()`**，把 grid 按 **`kRasterTokens = 4096`** 切组：每组 4096 token 的 F16 激活为 `4096 × 2048 × 2B = 16 MB`（Q8 为 8 MB），**全量驻留 32 MB MALL**，把整组所有输出行 tile 扫完再换下一组 4096 token；
     * MoE 路由专家则直接吃满 14,208 token（444 tok/专家），把单次专家权重读取和解码 ALU 摊薄到近乎极限。
  3. **Prefill 不用 Persistent Kernel**：Gufo 仅在 Decode（`n_tokens <= 8`）使用常驻单核（`HcMixQ8Fused` / `GdnDecodeFusedKernel` / `RouterFusedKernel` / `IndexerDecodeFusedKernel`）；Prefill 全部采用高吞吐分块普通核 + 软件流水线。
* **与我们的差异**：
  * 我们当前 `-ub 1536`：64K 要切 **43 个 ubatch**（每层 256 个专家被重复读取+解码 43 次，仅 **48 tok/专家**，远低于 gfx1151 屋顶线拐点 ~128 tok/专家）；且 8K（6 块）到 64K（43 块）每 token 权重读取次数几乎不变，**完全没有“长上下文权重反向摊薄”效应**。
  * 更致命的是，我们在 llama.cpp 里一旦把 `-ub` 拉到 2048/4096，由于缺少 `GroupedRasterTile`、缺少延迟残差合并且有大量 F32 中间张量，非 MoE 激活冲爆 32 MB MALL 导致暴涨 `+443 ms`（见 C 节诊断）。

---

### A2. 稀疏门限设在 `indexer_top_k = 2048`（消灭 8K→16K/32K 断崖）

* **源码位置与关键常量**：
  * `src/models/qwen4_35b_a3b/kernels/rocm/executor.cpp:4530` — `const bool sparse = c.compress_ratio > 0 && start_pos + n > c.indexer_top_k;`（`c.indexer_top_k = 2048`）
  * `src/models/qwen4_35b_a3b/kernels/rocm/executor.cpp:3685-3707` — `Executor::DefaultAttention()` 内的 `attend` lambda：同一个 chunk 内自动按 `c.indexer_top_k` 切分：
    * `pos < 2048` 的 query（即前 2048 token）走稠密 `WmmaCausalAttention(..., mask=nullptr)`；
    * `pos >= 2048` 的 query **立刻走稀疏 `WmmaCausalAttention(..., mask=s_.mask)`**。
* **为什么有效**：
  * 在 **8K 预填充**中，tokens `2048..8191`（占 75%！）已经全部跑在稀疏路径上（每 token 至多看 2048 个 KV cell，而非稠密因果平均 5120 cell）。
  * 因此 Gufo 的 8K → 32K → 64K 曲线是**“稀疏 vs 稀疏”的平滑对比**（唯一变化只是 4-query union 随上下文略微膨胀，约 1.3–1.4×），不存在“8K 用快稠密、16K/32K 切慢稀疏”的阶跃下跌。
* **与我们的差异**：
  * 我们的稀疏门限之前设在 `n_kv >= 16384`，最新刚降到 `n_kv >= 8192`（且以整个 ubatch 的 `n_kv` 判定）。这导致 8K 全部（或几乎全部）走快稠密 `ncols=128` FA，而 16K/32K/64K 的中后段才切到单 cell 成本高 1.45× 的稀疏 `ncols=32` FA，在 8K→16K（`-9.6%`）与 16K→64K 出现明显台阶。

---

### A3. QSA 稀疏注意力内核（`WmmaCausalAttentionKernel`）：单 cell 成本追平稠密的核心设计

* **源码位置与关键常量**：
  * `src/models/qwen4_35b_a3b/kernels/rocm/kernels.hip.cpp:4314-5098` — `WmmaCausalAttentionKernel<kQueryRows, kKeys, kPackHeads, kQueryHeads>`
  * `src/models/qwen4_35b_a3b/kernels/rocm/kernels.hip.cpp:10158-10221` — `LaunchWmmaCausalAttention<16>()` / `WmmaCausalAttention()`
  * 关键常量：`kWmmaHeadDim = 256`、`kWmmaKvHeads = 2`、`kWmmaRatio = 4`、`kWmmaKeys = 16`（= 4 个 selection block）、`kPackedQueries = 4`、`kListCapacity = 4 * 512 + 4 = 2052`、`kWmmaPassWords = 256 * 8 = 2048`（单轮扫描覆盖 262,144 token）、`kWmmaMemberShift = 28`、`__launch_bounds__(256, 2)`。
* **六大核心机制（逐条解释为何单 cell 成本≈稠密）**：
  1. **GQA 零填充紧打包（`kPackHeads = true`）**：
     * 稠密模式打包 `16 queries × 2 heads = 32 rows`（`kRowBlocks = 2`）；
     * 稀疏模式打包 **`4 queries × 8 GQA heads = 32 rows`**（同样 `kRowBlocks = 2`，完全填满 2 个 16-row WMMA 瓦片，0 填充！）。同一份 `16 × 256` K/V 瓦片加载一次喂给 32 行 Q，而且 4-query union 膨胀率极低（4 query 共享度高，源码实测 16K 下 union 仅 846 块 vs 512 预算 = 1.65×，而 32 query 会暴涨到 2478 块 = 4.84×）。
  2. **核内 LDS Union + 高 4-bit 成员掩码打包（彻底消灭 `QSA_UNION` 与 `qsa_expand`！）**：
     * 源码 `4484-4626`：进入 kernel 后，256 线程直接读入本组 4 条 query 的紧凑位图 `mask[query_start + 0..3]`，在寄存器按位 OR + 裁剪 `tail_block` + block 级 prefix-scan，直接写入 **`__shared__ unsigned union_words[2052]`**（仅 8 KB LDS）：
       * **低 28 bit**：`block_id`（支持到 `2^28` 块 = 10 亿上下文）；
       * **高 4 bit（`bits 28..31`）**：4 条 query 各自是否选中该块的 **`members` 位图**！
     * 取瓦片 `gather_tile()`（`4674-4685`）从 LDS 读 4 个 uint32，**把 4 个 block 的 16 个成员 bit 直接打包进单个寄存器 `tile.members`**！
     * **收益**：0 次额外 union kernel 启动、0 次 expand kernel 启动、0 字节 `rows[]` / `keep[]` / `kvmax[]` DRAM 读写！
  3. **2 级软件流水线（`S(j+1)` 与 `PV(j)` 重叠 + K/V 寄存器预取）**：
     * 源码 `4409-4412, 5004-5067`：因为 `kKeys = 16` 足够小，**`k_lds`（`16×264×2B = 8.25 KB`）和 `v_lds`（`256×24×2B = 12 KB`）独立共存**，无需复用同一块 LDS！
     * 主循环每步仅 **2 次 `SyncLds()`**：
       * **Phase A**：`scores()` 计算 `S(j+1) = Q @ K(j+1)^T`（4 个 wave 做 split-K over `head_dim/2 = 128`）与 `accumulate(cur)` 计算 `O += P(j) @ V(j)`（8 个 wave）背靠背执行；用 `asm volatile("" : "+v"(o_acc[rb][t]))` 锁死调度防止 LLVM 把 PV WMMA 下沉到 Phase B 拖长关键路径。
       * **Phase B**：`softmax(next)` 与 `stage_v(v_regs)` + `stage_k(k_regs)` 并行，紧接着发出下一轮全局预取 `load_k(k_tile)`（`j+2`）和 `load_v(v_tile)`（`j+1`），把不规则 sparse gather 延迟完全藏在 Phase A 的 WMMA 算力背后！
  4. **V 矩阵寄存器内 DPP 转置无冲突写 LDS**：
     * 源码 `4765-4788`：`load_v` 让相邻 lane 读相邻 key 的同一 dim 切片，随后用 **`__builtin_amdgcn_mov_dpp(own, 0xB1, 0xF, 0xF, false)` + `__builtin_amdgcn_perm`** 在寄存器内把偶数/奇数 key 拼成 32-bit half2 对，直接无 bank 冲突写入转置布局 `v_lds[dim][kVtStride]`（`kVtStride = 24`）。
  5. **块级单次掩码判定 + 跳过未选块 LDS 分数读 + 融合 Sigmoid Gate 尾声**：
     * 源码 `4841-4881`：`kSoftmaxLanes = 4`，每个 lane 恰好负责 `kPerLane = 4 = compress_ratio` 个 key（正好 1 个 selection block！）。因此每个 lane **只需 1 次寄存器位测试** `((tile.members >> member) & 1u)` 判定整个 4-key block；若未选中，**直接跳过读 `s_lds[0]` / `s_lds[1]`**，节省无效 LDS 带宽。
     * 源码 `5091-5094`：epilogue 写回前直接 `value *= SigmoidF(gate[offset])`，省掉一整趟 `n_tokens × 4096 × 4B` 的 `attn_gate` 独立读写内核。
  6. **直算 KV 地址（0 查表）+ L2/MALL 友好发射序**：
     * 源码 `4712`：`key_position = blk * 4 + (r % 4)`，不读 `pools[]` 也不读 `rows[]`；
     * 源码 `4383-4388`：`linear = blockIdx.y * gridDim.x + blockIdx.x; query_group = linear / 2; kv_head = linear % 2;` ——把同一 `query_group` 的 KV head 0 和 head 1 排在相邻 workgroup 发射，且相邻 `query_group` 紧挨着发射。因为 KV 物理布局是 `[pos, kv_head=2, 256]`（单 token 1024 B 含双 KV head），相邻 CU 命中同一批缓存行与 MALL 行。
* **与我们的差异**：
  * 我们当前 `fattn-qsa.cu` + `fattn-mma-f16.cuh`（`<256, 256, 4, 8>`）：
    1. 走 **4 段式串行流水**：`GGML_OP_QSA_UNION`（写 `qsa` 到 DRAM）→ `qsa_expand_kernel`（读 `qsa`+`pools`，写 `rows[n_cols]` I32 + `keep[n_cols]` U8 + `kvmax` 到 DRAM）→ `cudaMemcpyAsync(KV_max)` → `flash_attn_ext_f16`（每次加载 K 和 V 都要**两次**从 DRAM 间接读 `rows[c]` + 读 `keep[c]` + 展开写 `tile_mask` 到 LDS 再读回！）；
    2. `nbatch_fa = 64` 过大，且 AMD 上 `cp_async_available == false` 导致 **`nstages = 0`（完全没有 K/V 跨 tile 软件流水线）**，每一次不规则 `rows[c]` gather 都裸露等待；
    3. `kvmax` 向上对齐到 `FATTN_KQ_STRIDE = 256`（平均白算 ~128 列无效列 ≈ +2.5%），且 `attn_gate` 仍在 FA 外部单独做 `SigmoidMul`；
    4. 这就是我们 `qsa-phase2c-report.md:110` 测得稀疏 FA 单 query 耗时 **5.2 ms vs 稠密 3.6 ms（1.45× 惩罚）** 的全部根源！

---

### A4. Indexer 与 Top-K：20 MiB MALL 常驻分块 + 窗口化精确 Radix 选择

* **源码位置与关键常量**：
  * `src/models/qwen4_35b_a3b/kernels/rocm/executor.cpp:1188-1195` — **`select_score_floats_ = max(8 * score_stride, min(5 * 1024 * 1024, 512 * score_stride))`**（**硬上限 5M floats = 20 MiB**，精准卡在 Strix Halo 32 MiB MALL 容量之内！）
  * `src/models/qwen4_35b_a3b/kernels/rocm/executor.cpp:3641-3669` — `DefaultAttention()` 中的 `select_chunk` 循环：
    * `max_blocks = ceil((start_pos + n_tokens)/4 / 32) * 32`（紧缩到当前活跃上下文，而非 `max_context`）
    * `select_chunk = min(512, select_score_floats_ / max_blocks)`（64K 时 `max_blocks = 16384`，`select_chunk = 320` query，每批 score 缓冲 = **`320 × 16384 × 4B = 20.0 MiB`**）
    * `live = (start_pos + t0 + n) / 4` 传给 `SelectScoreKernel` 裁剪 grid.y，跳过未来块的空 workgroup
  * `src/models/qwen4_35b_a3b/kernels/rocm/kernels.hip.cpp:2793-2840` — `PoolBlocksKernel`：把 4 个 F32 原始 key（来自 16384 行定长环形缓冲 `index_k`）求均值 + RMSNorm + RoPE 后，**直接以 FP16 存入紧凑连续数组 `block_k[b][128]`**（64K 仅 **4 MiB**！）
  * `src/models/qwen4_35b_a3b/kernels/rocm/kernels.hip.cpp:2920-2979` — `SelectScoreKernel`：每线程算 1 个 `(query, block)`，一次性加载 `uint32_t key[64]`（128 个 FP16），复用 across 4 个 query head，用 `__builtin_amdgcn_sched_barrier(0)` 控住 VGPR 防止 LLVM 23 spill；因为 `block_k` 仅 4 MiB，全量驻留 MALL
  * `src/models/qwen4_35b_a3b/kernels/rocm/kernels.hip.cpp:3038-3226` — `SelectMarkKernel<kBlock>`（Prefill 用 `kBlock=256`，Decode 用 `kBlock=1024`）：
    * **窗口化 4096-bin 精确直方图**（`complete >= 4096` 时先采样前 256 个 score 找 `maximum`，设 `prefix_bits = 14`、`base = (max >> 14) - 2047`，降低指数集中导致的桶冲突；越界自动回退 `prefix_bits = 20`）；
    * **4 路向量化 `uint4` 预取扫描**（`kLoads = 4`，每线程每次发射 4 条 16B 加载 = 16 个 score）；
    * 若阈值桶元素 `<= 4096`，压入 LDS `candidates[4096]` 做 8-bit/pass radix 精化；
    * **快路径位图发射**（`3174-3195`）：当 `remaining == state[2]`（绝大多数非平局情况）直接每线程拼 32 个 bit 写 1 个 `uint32_t` 到 **`mask[t][mask_words]`**（64K 每 token 仅 **2 KB**，无需平局 prefix-scan 和 `atomicOr`）！
* **为什么有效**：
  * **避免完整 `[n_tokens, n_pool]` 分数矩阵落 DRAM**：在 14,208-token 宽块下，完整分数矩阵高达 `14208 × 16384 × 4B = 931 MiB`！Gufo 按 `320` query 分块把临时缓冲死锁在 **20 MiB**，`SelectScoreKernel` 写进 MALL，紧接着 `SelectMarkKernel` 立刻从 MALL 读出并直接吐出 2 KB/token 位图——**彻底省掉百 GB 级别的 DRAM 分数往返**！
  * **紧凑 FP16 `block_k`（4 MiB @ 64K）** + **定长环形 `index_k`（8 MiB/层，不随上下文增长）**：内存占用极低且连续无跨步。
* **与我们的差异**：
  * 我们的 Phase 2d（`ggml_cuda_qsa_indexer_topk`）算子内部把 score kernel 重排到了 `64×64`（纯算力其实比 Gufo `SelectScoreKernel` 更高！），但有 **3 个明显短板**：
    1. **未按 MALL 大小切分 query**：一次为整块 `-ub 1536` 分配 `[16384, 1536]` F32 = **100.7 MiB**（是 32 MB MALL 的 3.1 倍！），导致写分数 + 两趟 `qsa_topk_kernel` 全部打穿到 LPDDR5X DRAM（`qsa-phase2d-report.md:88` 实测 64K 仍有 **~67 GB DRAM 往返 ≈ 300–400 ms**）；
    2. **Indexer cache 为 F32 且 `raw|pooled` 交错**：`qsa-phase2d-report.md:37, 81` 实测运行 `qsa_indexer_scores_kernel<float>`，相比 Gufo 紧凑 FP16 `block_k` 流量至少翻倍（若跨步读取则更高）；
    3. **输出 I32 `top_k[512, T]` 再二次转 union+expand**，而不是直接输出供 FA 核内消费的紧凑位图（或与 FA 核内融合）。

---

### A5. KV Cache 组织与访存模式：硬件 VMM 零间接扁平连续布局

* **源码位置与关键常量**：
  * `src/models/qwen4_35b_a3b/kernels/rocm/executor.cpp:40-43, 2006-2112` — `kKvTileRows = 2048`、`kKvAheadRows = 8192`、`Executor::DeclareSessionState()`、`Executor::EnsureKv()`、`Executor::MapKvAhead()`
  * `src/runtime/hip/state_region.hpp:28-134`、`src/runtime/hip/state_page_pool.cpp:39-64` — `gufo::mem::Region` / `PagePool`：**`kPageBytes = 2 MiB`**（`hipMemAddressReserve` + `hipMemCreate` + `hipMemMap`）
* **为什么有效**：
  1. **虚拟地址完全连续、物理按 2 MiB 页按需映射**：
     * 物理布局为 `[pos, kv_head=2, head_dim=256]` FP16（每 token = `512 × 2B = 1024 B`）。
     * **1 个 2 MiB 物理页恰好装 `2048` 个 token（`kKvTileRows = 2048`）**！
     * 1 个 4-token selection block 恰好是连续 **4 KiB**，同 1 个 token 的两个 KV head 紧挨在同 1 个 1 KiB 内，随机 gather 一个 4-token block 时合并访存效率 100%（一个 wave 32 线程 `load_k` 一次恰好读 1 行 512B 连续内存，`kernels.hip.cpp:4738`）。
     * **无 PagedAttention 的软件 block-table 查表开销**：内核眼里就是扁平指针 `k_cache + pos * 512 + kv_head * 256`，同时后台线程池通过 `MapAhead(end + 8192)` 提前映射未来 4 页，避免缺页/分配停顿。
  2. **极小总 KV 体积**：Qwen4 仅 10 层全注意力，64K 上下文总 KV = `10 × 2(K/V) × 65536 × 1024 B = 1.28 GiB`，再加 40 MiB `block_k` + 80 MiB `index_k` 环形缓冲，总计仅 **1.40 GiB**。
* **与我们的差异**：
  * **好消息**：llama.cpp 统一 KV cache 在 F16 下的物理存储布局同样是 token-major `[n_embd_k_gqa=512, n_kv]`（`nb11 = 1024 B`, `nb12 = 512 B`），**与 Gufo 的物理布局完全一致！** 因此移植 Gufo 的 `WmmaCausalAttentionKernel` **不需要改动 llama.cpp 的 KV cache 物理布局**。
  * 真正差异在于：我们的 QSA 目前用 `pools[4, n_pool]` + `rows[n_cols, n_tile]` 做两级软件查表，而 Gufo 在单序列连续 KV 下直接用 `blk * 4 + (r % 4)` 算地址（对单序列无碎片预填充完全等价，仅在多序列/碎片槽位时才需要退回 `pools[]` 查表）。

---

### A6. 预填充流水线、双流并行与 CPU/GPU 重叠

* **源码位置与关键常量**：
  * **双 GPU Stream（`stream_` + `side_stream_`）**：`executor.cpp:1100` 创建 `side_stream_`（注：`prefetch_stream_` 仅用于 decode，`executor.cpp:3969` 明确 `if (prefill_phase) return;`）。Prefill 中两处使用双流重叠：
    1. **MoE 共享专家 || CPU 路由瓦片构建 + 路由专家**：`executor.cpp:3775-3944`（`Moe()` / `DefaultMoeFfn()` / `RouteHints()`）：`ExpertCounts` 后发起异步 D2H 拷贝并记录 `counts_ready_`；紧接着把 **Q8_0 共享专家**派发到 `side_stream_`；同时主机 CPU 等待 `counts_ready_`、在 CPU 构建 128-token 紧凑路由瓦片表 `tiles_host_` 并 H2D 上传，再在主 `stream_` 跑 `RoutedPairF16Kernel` + `RoutedF16Gemm(down)`，最后 `JoinSide()` 汇合。CPU 构表开销被完全藏掉，且共享专家与路由专家可并行吃满尾浪 CU。
    2. **GDN 的 Z 投影 || 卷积边界 + α/β + GDN 递推**：`executor.cpp:3328-3353`（`DefaultLinearAttention()`）：`DenseF16SsmGemm` 把 `Z` 门控分支放到 `side_stream_` 计算，主 `stream_` 同步推进 `SsmConvBoundary` + `alpha_beta` GEMM + `GdnPrefillKernel` 递推，直到 `GdnEpilogue` 消费 `z` 前才 `hipStreamWaitEvent(z_ready)`。
  * **Chunk 级 CPU/IO 与 GPU 重叠（PLE N-gram 预取双缓冲）**：`executor.cpp:3130-3256, 4463-4471`（`PleFetch` / `PrefetchPle` / `WaitPle`）与 `engine.cpp:993-1001`：
    * Chunk 0 的 n-gram 表读在 layer `0..ple_layer-1` 期间异步完成；
    * 一旦当前 chunk 到达 `ple_layer`，立刻启动**下一个 chunk (`next`)** 的 n-gram 磁盘/主机表读取到 `prefetch_.rows` 双缓冲，完全与当前 chunk 剩余层的 GPU 计算重叠；
    * 且使用 `hipHostMallocMapped | hipHostMallocCoherent` 零拷贝映射（`executor.cpp:1210-1222`），UMA 下 GPU 直接消费主机相干缓冲，免去额外 H2D 拷贝。
* **与我们的差异**：
  * ggml 当前为单流同步执行图，无双流重叠（共享专家与路由专家串行、GDN Z 与递推串行）；但实测在 4096+ 大 chunk 下单核已充分吃满 40 CU，双流本身对 8K→64K 衰减率的贡献较小（约 1–2%），远不如 A1–A4 与 A7 关键。

---

### A7. 其它让宽块成立、且进一步降本的关键机制

1. **延迟残差合并 + MoE Epilogue + 下层 RMSNorm/Q8t/F16/Inject 四合一融合（宽块不爆 MALL 的核心！）**：
   * **源码**：`executor.cpp:2805-2860, 4901-4936`（`Combine()`、`defer_residual_`）；`kernels.hip.cpp:818-1194`（`HcCombineVec4Kernel<__half, kDefer=true, kInject>` + `HcCombineMoeF16Kernel<kNormalize, kPrior=true, kInject>`）。
   * **机制**：Attention/GDN 输出 `block_out` 后，不把 4 流 FP32 残差 `res`（4096 tok 时高达 **128 MB**！）写回再读出，而是只保留 1 流的 `block_out`（32 MB）与 4 个权重 `hc_defer_w`，等 MoE 算完 F16 `down_e` 后，由 `HcCombineMoeF16Kernel` **一次扫过 `res`**，同时完成：补算上一次延迟残差 + 累加 top-8 F16 路由输出 + 累加 sigmoid 门控共享专家 + 算下一层 HC RMSNorm + 直接吐出 `xn_half`（F16）和 `xn_q8t`（tiled Q8）+ 顺手算完下一层 `inject` 点积！
   * **收益**：直接砍掉每层 1 整趟 `res` 读+写（4096 tok 下省 **256 MB/层 × 40 层 = 10.2 GB** DRAM 流量；14,208 tok 下省 **36 GB**），这就是 Gufo 能开 4096/14208 宽块却不发生我们那种 `+443 ms` MALL 崩溃的真正秘密！
2. **全链路激活格式追踪与低精度中间态（零冗余转换）**：
   * **源码**：`executor.cpp:4847, 4906`（`half_only`、`no_f32`）、`executor.cpp:3401-3409`（`out_half` + `half_stride = cols + 32` 躲避 12 KiB cache-set 冲突！）、`executor.cpp:4046-4055`（`half_src_` / `q8t_src_` 缓存命中跳过重复 narrow/quantize）、`executor.cpp:4091-4099`（`down_e` 以 F16 落盘，流量减半）。
3. **末层非 Logit 行跳过 Attention Query 与 FFN/MoE（白捡 ~2.3–2.5%）**：
   * **源码**：`executor.cpp:4861-4865`（`last_attention`：Layer 39 保留全部 K/V/indexer 写入，但 `SelectBlocks` 只算最后 16 条 query `first_query = n_tokens - 16`，`WmmaCausalAttention` 只算最后 1 个 query group！）；`executor.cpp:4893-4974`（`skipped = (n - 96) / 128 * 128`，跳过 Layer 39 98% 以上行的 FFN/MoE！）。
   * 注意：在 `engine.cpp:1000` 中，对多 chunk 预填充（非 MTP 模式），除最后 1 行外所有前面行在 Layer 39 均无后续消费者，因此**每一块**（4096 或 14208）都可跳掉近一整层 FFN+Attention 计算！
4. **融合 QKV+Norm+RoPE+KV直写（`AttentionF16Gemm`）与融合 SSM+4-tap Conv（`DenseF16SsmGemm`）**：
   * **源码**：`kernels.hip.cpp:8710-9545`。我们已在 v1.3 / GDN 分支移植了其中大部分思路。

---

## B. 我们的 llama.cpp Fork 可移植清单（按 ROI / 收益 / 工作量 / 风险排序）

> **当前基线**（`-b 8192 -ub 1536`，Q4_K_M）：`8K = 2109 tok/s (3.88 s)`、`16K = 1906 (8.60 s)`、`32K = 1797 (18.24 s)`、`64K = 1686 (38.87 s)`（8K→64K 掉 **-20.1%**）。

| 优先级 | 移植项 | 具体改动文件 / 函数 / 做法 | 改 KV 布局？ | 改图结构？ | 预期收益 (8K / 32K / 64K) | 工作量 | 风险 |
|---:|---|---|---:|---:|---|---|---|
| **P0** | **1. 移植 Gufo `WmmaCausalAttentionKernel`（核内 LDS Union + 4×8 GQA 打包 + 2 级软件流水线 + 内联 Sigmoid Gate）** | **新增/重写**：`ggml/src/ggml-cuda/fattn-qsa.cu`（新增 `qwen4_wmma_qsa_kernel<4, 16, true, 16>`，直接移植 MIT 协议的 `WmmaCausalAttentionKernel` 骨架）；<br>**改动**：`src/models/qwen4exp.cpp` (`build_qsa_sel` / `build_attn_qsa`) 在单序列 F16 路径跳过 `GGML_OP_QSA_UNION` 和 `qsa_expand_kernel`，把 `GGML_OP_QSA_INDEXER_TOPK` 输出的 bitmask（或直接由 `qsa_topk_kernel` 额外输出紧凑 `uint32_t mask[T, mask_words]`）与 `attn_gate` 一起喂给新 kernel；多序列/碎片槽位保留旧 `pools[]` fallback。 | **否**（llama.cpp 统一 F16 KV 物理布局已是 `[pos, kv_head=2, 256]`，完全同构！） | **小改**（新增/扩展 `GGML_OP_FLASH_ATTN_EXT_QSA` 接受 `mask_bits` + 可选 `gate`，单序列下跳过 `GGML_OP_QSA_UNION`） | **8K: +2~4%**<br>**32K: +8~12%**<br>**64K: +12~17%**<br>*(64K FA 从 ~9.3s 压到 ~4.5–5.5s，8K→64K 衰减从 -20% 骤降至 ~-8~10%)* | **M–L**（3–5 天） | **中**（数值与现有 F32 softmax 需做 `test-qsa-fa` + PPL/needle 回归；需遵守 MIT 归属写入 `NOTICE`） |
| **P1** | **2. `GGML_OP_QSA_INDEXER_TOPK` 改为 20 MiB MALL 常驻分块 + 直接输出 bitmask + 紧凑 FP16 `block_k`** | **改动**：`ggml/src/ggml-cuda/qsa-indexer.cu` (`ggml_cuda_qsa_indexer_topk`)：<br>① 把 `scratch_alloc` 从 `n_kv * n_batch`（100 MiB）改为按 `select_chunk = min(512, 5M / n_kv_aligned)` 循环调用 `qsa_indexer_scores_kernel` + `qsa_topk_kernel`（保留我们更快的 `64×64` score tile！），把临时缓冲死锁在 **≤20 MiB（100% 命中 MALL）**；<br>② 传入每 chunk 因果上界 `live_pools` 剪掉未来块 grid.x；<br>③ `qsa_topk_kernel` 增配直接发射紧凑 `uint32_t mask[T, mask_words]` 的输出模式（配合 P0 省掉 `top_k` → `union`）；<br>④ 可选进阶：`src/llama-memory-hybrid-idx.cpp` 把 pooled key 单独以 **FP16 紧凑存储**（或至少 `kpool` 视口用 FP16），把 64K key 流量减半（8→4 MiB）。 | **阶段①–③：否**<br>**阶段④：改 indexer cache（不动主 KV）** | **阶段①–②：否**<br>**阶段③：小改** | **8K: +0~0.5%**<br>**32K: +1.0~1.8%**<br>**64K: +2.0~3.5%**<br>*(64K indexer+topk 从 ~1.25s 压到 ~0.75–0.90s)* | **S**（①–③ 1–2 天；④ 1–2 天） | **低**（①–② 完全 bit-exact，零质量风险） |
| **P2** | **3. 稀疏门限从 `n_kv >= 8192` 下探到 `pos >= 2048`（块内稠密/稀疏双段切分）** | **前提**：完成 P0（否则单 cell 贵 1.45× 在 2K–8K 反亏）。<br>**改动**：`src/models/qwen4exp.cpp` (`build_qsa_sel` / `build_attn_qsa`) 与 `fattn-qsa.cu`：按 Gufo `executor.cpp:3687` 逻辑，只要 `start_pos + n_tokens > 2048` 就启用稀疏；同一 ubatch 内 `pos < 2048` 走稠密 `WmmaCausalAttention`，`pos >= 2048` 走稀疏 `WmmaCausalAttention`。 | **否** | **小改**（同 ubatch 切 2 段或 kernel 内按 `pos < 2048` 走全 1 mask） | **8K: +3~5%**（8K 75% token 变稀疏！）<br>**16K: +4~6%**<br>**32K/64K: +1~2%**<br>*(顺手消灭 8K→16K 断崖！)* | **S**（1 天） | **低**（完全符合模型原生 `indexer_top_k=2048` 语义） |
| **P3** | **4. 定位并消除 `-ub 2048/4096` 非 MoE `+443 ms` MALL 溢出（解锁 `-ub 4096` 宽块！）** | **分两步**：<br>**Step 4a（诊断+轻改）**：对 `ub1024/1536/2048/4096` 跑逐算子 `rocprofv3` 拆出 `+443 ms` 精确归属（头号嫌犯：① `hc_post_norm` / `res` 4 流 F32 达 64–128 MB 冲爆 MALL；② hipBLASLt/MMQ 大 `N` 掉慢 plan 或无 `kRasterTokens=4096` 扫爆激活；③ `qkvz` F32 达 192 MB）。<br>**Step 4b（落地 Gufo 两项护栏）**：<br>① `ggml/src/ggml-cuda/dsv4-hc.cu` + `moe-lds.cu` 移植 **`HcCombineVec4(kDefer=true)` + `HcCombineMoeF16`**（把 `moe_lds_reduce` 与 `hc_post_norm` + 延迟残差合并为一个核，砍掉 128 MB `res` 往返！）；<br>② 自研 WMMA 核（`attn_proj` / `qwen4-gdn-conv.cu` / `moe-lds.cu`）加 **`GroupedRasterTile`（`kRasterTokens=4096`）**。<br>随后将默认 prefill 推至 **`-ub 4096`**（长上下文再评估 `-ub 8192`）。 | **否** | **中改**（`src/models/qwen4exp.cpp` 融合 `moe_reduce + hc_post` 节点，延迟前一次 `hc_post` 到 MoE 尾声） | **8K: +4~7%**<br>**32K: +6~9%**<br>**64K: +7~11%**<br>*(MoE 省 120–160 ms/8K + HC 省 100–150 ms/8K，且让长上下文权重读降 2.7×！)* | **M–L**（3–5 天） | **中**（需验证内存峰值与 `ub4096` 下 PPL/gate 稳定） |
| **P4** | **5. 末层（Layer 39）非 Logit 行跳过 Attention Query & FFN/MoE** | **改动**：`src/models/qwen4exp.cpp` (`build_layer_attn` / `build_layer_ffn`)：在 `il == n_layer - 1` 且 `n_outputs == 1`（或 `n_outputs << n_tokens`，且非 MTP 需全量 hidden 时），KV/indexer 正常写全量，但 Q 投影后只对最后 `n_outputs` 行（或对齐到 16/128 行的尾部切片）跑 FA 和 MoE/FFN！（注：请先核对 `llama.cpp` 现有 `cparams.logits_all` / `build_qwen4exp` 是否已只对 `inp_out_ids` 算末层 FFN——如尚未剪掉末层 FA 与 MoE，此项白捡近一整层）。 | **否** | **小改**（仅 Layer 39 加 `ggml_view_2d` 切片） | **8K / 32K / 64K 均 +2.0~2.5%**（对每块生效；若已剪 FFN 仅剪 FA 则 +0.3~0.8%） | **S**（0.5–1 天） | **极低**（纯死代码消除，数值 bit-exact） |
| **P5** | **6. GDN `ssm_out` / `se` / `attn_out` 剩余 MMQ 换 LDS-decode F16 + `half_stride` 防冲突填充** | **改动**：延续现有路线（`agy-analysis2.md` 排名 #1/#2），并借鉴 Gufo `executor.cpp:3408` 对 `gdn_out` F16 缓冲加 `half_stride = cols + 32` 躲避 12 KiB cache-set 冲突。 | **否** | **小改** | **8K / 32K / 64K 均 +6~9%**（拉高整体水位，缩小与 Gufo 绝对差距，但不改变衰减斜率） | **M**（已在进行中） | **低–中** |
| **P6** | **7. 宽块动态 14K（`ub > 4096`）或双流重叠（Shared Expert \|\| Routed）** | **不建议优先做**：① ggml 计算图当前单流架构强行拆双流改动大，且 4096 宽块下收益仅 ~1%；② 14K 宽块在 llama.cpp 中需要动态切换 4.6 GiB 临时图缓冲（ggml graph 静态分配会常驻吃掉过多内存），应先吃到 `-ub 4096` 再视 64K 实测决定是否上 `-ub 8192`。 | **否** | **大改**（后端多流 / 动态图缓冲） | **8K: +0~1%**<br>**64K: +2~4%** | **XL**（2+ 周） | **高** |

> **叠加预期（仅完成 P0 + P1 + P2 + P3 + P4 后，不含 P5 的非注意力提速）**：
> * **8K**：`2109 → ~2,300–2,400 tok/s`（若叠加 P5 → **~2,480–2,580 tok/s**，逼近/追平 Gufo 2564！）
> * **32K**：`1797 → ~2,150–2,280 tok/s`（叠加 P5 → **~2,350–2,450 tok/s**）
> * **64K**：`1686 → ~2,080–2,220 tok/s`（叠加 P5 → **~2,280–2,400 tok/s**）
> * **8K → 64K 衰减率**：从 **`-20.1%`** 收敛到 **`-6% ~ -9%`**！

---

## C. 我们现有实现的差距定量诊断（结合 `q4-docs` 与本地实测 Profile）

### C1. 8K → 64K 衰减账本拆解：我们的 `+7.80 s` vs Gufo 的 `+1.11 s`

先把两边端到端吞吐折算为 **每 token 绝对耗时（ms/tok）** 与 **64K 相对 8K 的总时间膨胀**：

| 指标 | 我们的 llama.cpp（`-ub 1536`） | Gufo v0.40（宽块 `14208`） | 差距归因 |
|---|---:|---:|---|
| **8K 吞吐 / 耗时 / 单 tok** | `2109 tok/s` / `3.884 s` / **`0.474 ms/tok`** | `2564 tok/s` / `3.195 s` / **`0.390 ms/tok`** | 绝对底盘差 `0.084 ms/tok`（GDN/MMQ/ub1536） |
| **32K 吞吐 / 耗时 / 单 tok** | `1797 tok/s` / `18.235 s` / **`0.556 ms/tok`** (`+0.082`) | `2469 tok/s` / `13.272 s` / **`0.405 ms/tok`** (`+0.015`) | 我们比 Gufo 多膨胀 **`+0.067 ms/tok`** |
| **64K 吞吐 / 耗时 / 单 tok** | `1686 tok/s` / `38.871 s` / **`0.593 ms/tok`** (`+0.119`) | `2458 tok/s` / `26.662 s` / **`0.407 ms/tok`** (`+0.017`) | 我们比 Gufo 多膨胀 **`+0.102 ms/tok`** |
| **8K → 64K 衰减率 / 64K 总增量** | **`-20.1%`**（多花 **`+7.80 s`**） | **`-4.1%`**（多花 **`+1.11 s`**） | **核心差距 = `6.69 s`（`0.102 ms/tok`）** |

结合 `qsa-phase2c-report.md`、`qsa-phase2d-report.md`、`agy-analysis2.md` 和 `docs-lds-down-opt.md` 的 `rocprofv3` 实测，把我们 **64K 多出来的 `+7.80 s`（`+0.119 ms/tok`）** 拆成 4 笔精确账目：

1. **头号杀手 — 稀疏 FA 单 cell 成本过高 + 8K→16K 稠密/稀疏断崖（约占 `+5.5 ~ +6.0 s`，即 70–77% 的衰减！）**：
   * 8K 下稀疏门限未触发（或仅末块触发），全走 `ncols=128 (q_share)` 稠密 FA，平均看 4096 key，仅 **`0.050 ms/tok`**（`0.41 s / 8192`）。
   * 64K 下 `qsa-phase2c-report.md:66-67` 测得 `attention total` 单 pass 约 **`9.30 s`**（`18.59 s / 2`）= **`0.142 ms/tok`**（其中稀疏 FA 核本身 `7.72 s` + `qsa_union`/`qsa_expand`/门控/前段稠密 `~1.58 s`）——比 8K 暴涨 **`+0.092 ms/tok`（`+6.0 s`）**！
   * 为什么涨了 2.84×？
     * `qsa-phase2c-report.md:28, 110` 指出：合成 bench 序列下 64K 的 4-query union 有效列数约 **5400 列**（比 8K 稠密均值 4096 多 `1.32×`），**叠加** 稀疏 `ncols=32` 核单 query 成本是稠密的 **`1.45×`**（5.2 ms vs 3.6 ms）+ `QSA_UNION` + `qsa_expand` + `rows[]` 两次间接访存 + `keep[]` + `nstages=0` 无软件流水线 + `256` 列对齐浪费！
   * 反观 Gufo：8K 已经有 75% token 走稀疏 `WmmaCausalAttentionKernel`，且核内 union + 2 级流水线把稀疏单 cell 成本压到与稠密齐平，所以 8K→64K 注意力增量不到我们的 1/3！

2. **二号因素 — Indexer + Top-K 100 MiB 分数矩阵打穿 MALL + F32 键表（约占 `+1.0 ~ +1.3 s`，即 13–17% 的衰减）**：
   * `qsa-phase2d-report.md:79-88` 实测融合后 64K 单 pass 的 `indexer + select` 仍占 **`1.246 s`**（`0.019 ms/tok`，其中 score 核 `0.845 s` + topk 核 `0.199 s` + 门限前旧路径 `0.202 s`；8K 时仅 `~0.11 s = 0.013 ms/tok`，且随着门限拉到 8K 后，8K→64K 净增量仍受限于 `O(N^2)` 二次项）。
   * 关键诊断：`qsa-phase2d-report.md:88` 明确记录了 **67 GB/pass 的 score 矩阵 DRAM 往返**（100.7 MiB > 32 MiB MALL）。按实测带宽估算，把 score 缓冲按 Gufo 的 `select_chunk` 锁死在 ≤20 MiB 驻留 MALL，即可立刻砍掉其中 `~0.25–0.35 s`；再配合紧凑 FP16 `block_k` 砍一半 key 流量，可压到 `~0.75–0.85 s`。
   * *注*：我们自己在 `qsa-phase2d-report.md:196` 曾以为 score DRAM 往返只有 0.2–0.3 s 且“必须融合直方图才能去掉”——**这是视野盲区！** Gufo 证明了**根本不需要融合直方图**，只要在 host 循环里按 `select_chunk <= 512`（保证 `select_chunk × max_blocks × 4B <= 20 MiB`）交替 launch `scores` 和 `topk`，利用 Strix Halo 的 **32 MiB MALL** 作为隐式片上 SRAM 缓冲，就能以极低代码量消灭这 67 GB DRAM 往返！

3. **三号因素 — 缺少“宽块反向摊薄权重”机制（与 Gufo 拉开 ~`1.3 ~ 1.6 s` 的剪刀差）**：
   * 我们的 `-ub 1536` 在 8K 和 64K 下每 token 的权重读次数完全一样（都是 `1/1536` 次模型权重/tok），**不能对冲二次项增长**。
   * Gufo 从 8K（1×8192）到 64K（4×14208 + 8704），每 token 权重读减少 **37%**，反向赚回 ~1.3–1.6 s，把 `+2.5 s` 的注意力/indexer 增长硬生生对冲成了 `+1.11 s`（`-4.1%`）！

4. **顺带解开历史悬案：`docs-lds-down-opt.md` 中 `-ub 1024 → 4096` 非 MoE 暴涨 `+443 ms` 的真因**
   * `docs-lds-down-opt.md:45-50` 实测：`ub1024 → ub4096` 让 MoE 暴省 `-220 ms`，但全图总核时反而 `+223 ms`（非 MoE 暴慢 **`+443 ms`**）。
   * 对照 Gufo 源码，核心诱因高度明确：
     1. **4 流 F32 残差 `res` 与中间张量冲爆 32 MB MALL**：`ub=1024` 时 `res = 1024×4×2048×4B = 32 MB` 刚好贴着 MALL 边缘；`ub=4096` 时 `res = 128 MB`、`qkvz = 192 MB`、`xn = 128 MB`，全图数十次读写全部从 MALL 命中退化为 LPDDR5X DRAM 读写（仅 40 层 HC 残差往返就能多吃 150–250 ms！）；
     2. **稠密 GEMM（hipBLASLt / 自研核）缺少 `kRasterTokens = 4096` 激活分块光栅化**，在 `N=4096` 时逐行 tile 反复把大激活矩阵从 DRAM 拖进拖出。
   * Gufo 正是通过 **`HcCombineVec4(kDefer=true)` + `HcCombineMoeF16` 延迟残差合并 + `GroupedRasterTile(4096)` + 全 F16 中间态** 彻底消灭了这 `+443 ms`，从而吃下了大 chunk 的全部 MoE 红利。

### C2. 对候选原因的逐一核销

| 原候选假设 | 源码核验结论 |
|---|---|
| 稀疏 FA 单 cell 成本是稠密 1.3–1.5× | **✅ 头号真因（占衰减 ~70%+）**。根源是 `QSA_UNION`+`expand`+`rows[]` 二次间接访存+`nstages=0` 无软件流水线+`nbatch_fa=64` 过大+独立 `attn_gate`。 |
| Prefill 分块 1536 太小，每块重复读权重 | **✅ 核心真因（既是绝对速度差距源，也是缺少 8K→64K 反向摊薄的根源）**。Gufo 用 4096/14208 块 + 延迟残差合并 + `kRasterTokens=4096` 解锁大块。 |
| Indexer/selection 占 64K ~3.3% | **✅ 真实次要因素（占衰减 ~15%）**。主要浪费在 100 MiB 分数缓冲打穿 32 MiB MALL（应改为 ≤20 MiB `select_chunk`）以及 F32 `kpool`。 |
| KV cache 布局 / MALL 利用不如它 | **⚠️ 半对半错**：主 KV 物理布局 `[pos, kv_head=2, 256]` 两者**其实一致**，无需大改主 KV；真正的 MALL 差距在于**分数矩阵 100 MiB vs 20 MiB**、**残差延迟合并**、**GEMM `GroupedRasterTile`** 以及 **FP16 紧凑 `block_k`**。 |
| 每块只对 `n_kv >= 8192` 启用稀疏 | **✅ 放大了 8K→16K/32K 跌幅**。Gufo 从 `pos >= 2048` 启用，8K 已有 75% token 走稀疏；但我们在完成 P0 压低稀疏单 cell 成本前不可盲降门限。 |

---

## D. 方法学与验证建议

1. **逐项隔离验证与微基准先行（绝不打包合入）**：
   * **P0（`WmmaCausalAttentionKernel` 移植）**：先在 `qsa-probe/bench/` 或独立 `test-qsa-fa` 中对同一组 64K 真实 top-k dump 测单核对比（旧 `fattn-qsa` vs 新 `qwen4_wmma_qsa`），硬目标：**稀疏单 query 耗时从 5.2 ms 压至 ≤3.2–3.5 ms（与稠密 3.6 ms 持平甚至更快），且 `max|d| < 1e-3`、`rel-L2 < 2e-3`**。
   * **P1（20 MiB MALL 分块 Indexer）**：先保留现有 `qsa-indexer.cu` 数学不动，仅加外层 `select_chunk` 循环，用 `test-qsa-indexer` 验证 **0/512 rows differ（完全 bit-exact）**，并用 `rocprofv3` + PMC（`TCC_HIT` / `FETCH_SIZE` / `WRITE_SIZE`）直接核实 MALL 命中率跃升与 DRAM 流量砍半。
   * **P3（解构 `ub1024 → ub4096` `+443 ms`）**：先跑一趟 `ub1024` vs `ub4096` 的**全算子归类 `rocprofv3` diff**（按 `HC` / `GDN` / `hipBLASLt` / `attn` / `convert` / `MoE` 列出每类精确 delta），确认前 2 大溢出来源后再动手改延迟残差合并与光栅化，避免盲优化。
2. **严谨的端到端测速协议（防热漂移与内存污染）**：
   * 严格沿用既有 **ABBA 交替轮次**（≥3 轮，取中位数），每次模型加载前确保 GPU 温度回落 `< 55°C`、主机可用内存 **`≥ 60 GiB`**（`gufo-evaluation.md §2.3` 已证实内存/GTT 残留可让性能腰斩！），跑完单进程间隔 30 s。
   * 同时测 **合成 prompt（`llama-bench -p 8192,16384,32768,65536`）** 与 **真实文本长上下文**（例如 WikiText/代码库 32K/64K）：注意合成 token 的 4-query union 约 1350 块（5400 列），而真实文本仅 ~760 块（3040 列），P0 在真实文本上的长上下文收益还会比 `llama-bench` 更高！
3. **质量与回归门禁（每次只看真指标，不迷信 greedy bit-identical）**：
   * 如 `STATUS.md:240` 所述，gfx1151 上推理本身存在非确定性，因此每步合并的硬门禁为：
     1. 单元测试：`test-qsa-indexer`（0 row diff）、`test-qsa-fa`（parity OK + `--shuffle` + `--dead-query` + 64K）、`test-backend-ops`；
     2. 混淆度：WikiText-2 en + 中文文章集在 `-c 32768` 与 `-c 65536` 下 PPL 漂移在 `±0.1%`（1σ）内；
     3. 32 题质量门禁（`-c 131072 -fa on` f16 KV）：稳定 **`31/32`** 且 **needle 8K/32K/64K/128K 全过（4/4）**；
     4. 合入前补跑一次 AR/MTP decode 冒烟，确认未因宽块缓冲或 `ub` 调整挤占 decode 性能。
4. **开源协议合规**：
   * Gufo v0.40 为 MIT 协议，移植 `WmmaCausalAttentionKernel`、`SelectMarkKernel`、`HcCombineMoeF16Kernel` 等算法/核结构时，按既有规范在 `llama.cpp/NOTICE` 中注明来源与归属。
