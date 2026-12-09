# 简历素材（Qwen4-35B-A3B on AMD Strix Halo）

> 用途：个人简历/面试准备。事实范围：基于 llama.cpp fork 的深度优化，20+ 项
> kernel 级改动已在 `docs/STATUS.md` 逐项记录（commit、测量方法、质量门禁）。
> 项目未声称是"从零写的引擎"，避免面试追问失分。

## 一句话

面向 AMD Strix Halo（gfx1151、RDNA3.5 APU、124 GB 统一内存）的 Qwen4-35B-A3B
MoE 推理引擎优化：基于 llama.cpp fork 独立完成 20+ 项 kernel 级优化与完整
测量/质量验证体系，预填充 +93%、生成 +30%、长上下文 64K +99%，质量与基线持平。

## 中文要点（AI Infra / 性能工程）

- **吞吐**：预填充 8K 1095→2109 tok/s（+93%），16K 1906（+90%），32K 1797（+62%），
  64K 1686（+99%）；生成 AR 32→43.5 tok/s（+30%）；MTP 投机解码 62 tok/s（代码）/
  54（散文）；质量门禁 31/32 与基线持平。
- **MoE kernel**：LDS 内 K-quant 解码的分组 WMMA（权重保持 4bit 压缩、片上解码、
  gate+up 融合 SwiGLU、down+加权归约融合）→ MoE 1.77×、整机 +17%；用数据否决
  了"预解压 F16 影子"方案（+60 GB 内存、反而 -8.6%）。
- **稀疏注意力（QSA）**：设备端选块并集 → mask-free 稀疏 FA → 融合 indexer/精确
  top-k → Gufo 风格核内 union/流水线内核；长上下文 32K +10.9%、64K +13.2%，
  8K→64K 衰减 -20%→-5.5%，indexer 开销 -56%，稀疏单 cell 成本从 1.45× 稠密
  压到接近持平。
- **融合算子**：GDN 投影+4-tap 卷积+SiLU、注意力投影（QKV+norm+RoPE+KV 写）、
  HC 超连接链单 launch + Q8_0 权重；均做到数值等价（PPL 逐位一致或噪声内）。
- **方法学**：快照对比 + 冷却 + 反平衡 ABBA（控制热漂移到 ±1%）、PPL/KLD、
  32 题质量门禁、长上下文 needle；用这套体系否决约一半"看起来更快"的改动，
  抓到多个真 bug（MTP 短词表误作用主模型、HC bf16 行偏移、MTP inject 步长）。
- **对照评测**：与 MIT 参考引擎 Gufo 在同机同模型对比（预填充 2109 vs 2564=82%、
  生成 43.5 vs 55=79%），输出逐项差距归因与移植路线。

## English bullets (AI Infra / Performance Engineer)

- Delivered 20+ kernel-level optimizations for a 35B MoE model on an RDNA3.5 APU
  (gfx1151): prefill **+93%** (1095→2109 tok/s), decode **+30%**, MTP speculative
  decoding 62 tok/s, 64K-context prefill **+99%**, quality-gate parity (31/32).
- Built an LDS-decoding grouped MoE kernel (Q4_K/Q6_K compressed in HBM, decoded
  per-lane in shared memory, fused gate+up/SwiGLU and down+reduce): 1.77x MoE,
  +17% e2e; rejected an F16-shadow alternative with measurements (+60 GB, -8.6%).
- Implemented QSA sparse attention from scratch through a Gufo-style in-kernel
  union/pipelined kernel: +10.9% at 32K, +13.2% at 64K, long-context attenuation
  -20% -> -5.5%, indexer cost -56%, per-cell sparse cost near dense.
- Fused GDN projection+conv+SiLU, attention projection (QKV+norm+RoPE+KV write),
  and the hyper-connection decode chain (single launch + Q8_0 weights), all
  value-exact.
- Established a rigorous measurement/quality methodology (snapshot A/B with
  cooldown and counterbalanced ABBA, PPL/KLD, 32-case gate, needle tests);
  rejected ~half of the candidate optimizations and caught multiple real bugs.
- Cross-engine benchmarked against the MIT reference engine on the same box and
  model; delivered quantified gap analysis and a porting roadmap.

## 面试可能被追问

1. 怎么保证测的是真的？→ ABBA 反平衡、独立快照二进制、冷却 9-10 分钟、
   中位数、单任务隔离；同二进制波动 ±1-5% 的教训。
2. 为什么某些方案被否决？→ F16 影子（+60GB/-8.6%）、int8 MMQ（-8.2%）、
   dot2c（指令上限 10 TF/s）、寄存器预取（-0.4%），都有实测数据。
3. 稀疏注意力的数值一致性？→ parity harness（max|d| 5e-4）、PPL、needle、并集
   选择精确性测试（0 row diff）。
4. 和参考引擎的差距？→ 逐项归因（宽块权重摊薄、MALL 分块 indexer、末层跳算、
   更彻底融合），以及为什么有些不能直接搬（权重格式/图结构耦合）。
