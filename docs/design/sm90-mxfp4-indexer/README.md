# H200（SM90）DeepSeek-V4.1 MXFP4 Indexer 工程实现、实测结果与归档评估

- **归档日期**：2026-12-08
- **基线提交**：`8aceb9705f`（`[Bugfix] Reject boolean values for model loader num_threads (#69793)`）
- **开发分支**：`hapi-sglang-pr`
- **测试硬件**：8×NVIDIA H200（SM90，141 GiB/GPU，`job-c95339fc-fc2f-449d-a1a2-e13e44e52e61-worker-0`）
- **目标模型**：`DeepSeek-V4.1-Flash`（40 层文本模型，`kv_source_layer_ids = [2, 8, 14, 20]`，`compress_ratios = [2, 2, 2, 1]`，`index_n_heads = 32`，`index_head_dim = 128`，`index_topk = 512`，`candidate_topk_blocks = 2048`，`candidate_block_size = 8`）

## 1. 核心结论与归档原因

本分支已完整打通 Hopper（SM90 / H200）上 `attention_config.indexer_kv_dtype="mxfp4"` 的全部核心路径（Dense Decode、`SparseAttnIndexer` Prefill 候选消费者、`CandidateIndexer` Decode & Long Prefill 与 FULL CUDA Graph），并通过全部 H200 回归测试（175 + 80 passed）。综合算力 Roofline、极限显存净收益与上游生态路线对比，**在 Hopper 上继续投入高复杂度手写 kernel 的性能回报已无实际意义**，故完整归档：

1. **算力上限被 Hopper 硬件锁死，难以超越原生 FP8**：
    - SM90 无原生 FP4 Tensor Core（`MmaF4Op` 仅 SM100+），也无硬件 TMA 解压，MXFP4 必须在计算前扩宽/解包为 FP8 才能喂给 FP8 Tensor Core。
    - **Prefill（1× FP8 池复用方案）**：数学天花板严格为 `1.00×` FP8。最终实测在 `q=512/2048` 达 **`0.914×–0.975×` FP8**（`2.08×–3.56×` Dense），`B=4` 多请求 HBM 达 **`0.966×–0.990×` FP8**（`1.95×–3.89×` Dense），已基本贴近物理上限。
    - **Decode（`CandidateIndexer` 直读 68 B MXFP4 + 160 B SMEM LUT `prmt`）**：`B=1` CUDA Graph 达 **`0.933×–0.946×` FP8**（单核 `logits` `5.11–5.20 µs` 微超 FP8 `5.13–5.23 µs`）；`B=16` 为 **`0.819×–0.853×` FP8**，`B=64` 为 **`0.744×–0.823×` FP8**。大并发下由于每个 tile 的软件解包指令串行落在 WGMMA 主循环内，若想反超 FP8 需复杂的 2-Warpgroup Warp-Specialized 管线，工程复杂度与收益不成正比。
    - **完整 40 层 8×H200 TP8 端到端服务**：Phase 1 MXFP4 vs Stock vLLM FP8 在 24 个 ABBA 工况下输出吞吐比中位数 **`0.9946×`**（`0.976×–1.017×`），整体持平 FP8。

2. **显存净收益远小于直觉，极端高并发甚至倒贴**：
    - `DeepSeek-V4.1-Flash` 本身已将 40 层压缩共享为 4 个 KV 源层（等效 **`2.5 states/token`**），FP8 Indexer 仅占总长上下文 KV 的 **18.4%**（SM90 576B 页对齐后 **19.2%**）。即使塞满单卡 **80 GiB** H200 KV 池（约 `47.0M` tokens），理论极限也仅省 **`7.01–7.49 GiB/卡`**（总容量 **`+10.3%`**）。
    - SM90 为活跃页去重扩宽常驻预留 `compact_pages.kv`（`cr=2` `4,228 B/页` + `cr=1` `8,452 B/页` = **`198 B/token`**），大于 MXFP4 省下的 **`171 B/token`**。盈亏平衡点为 **`总 KV 池 token > 1.16 × (max_num_seqs × max_model_len)`**：仅在“超大 Prefix Cache 池 >> 活跃并发”场景可净赚 **`+5~6 GiB/卡`（`+7%~8%` 容量）**；在极端高并发打满场景（如 `L=1M, max_seqs=64`）反而净亏 `~1.1 GiB/卡`（`-1.5%`）。
    - 在 vLLM 统一 Block Pool 中，Full 组块从 `116,928 B` 缩至 `105,984 B` 会导致 40 层 SWA（每层 `19,008 B`）从 **7 组裂变为 8 组**，在 `24 GiB, L=16K` 实测中反令并发度从 `185.51× (3,039,452 tok)` 略降至 `184.06× (3,015,697 tok)`。

3. **生态与路线定位**：
    - **SGLang** 在 V4.1 上因全平台写死 `force_fp4=True`（68 B MXFP4 Indexer）对齐训练精度，才需要 PR `#50719` / `#52841` 在 Hopper 上把 MXFP4 扩宽回 FP8 喂给 DeepGEMM 以摆脱极慢的 Torch fallback。
    - **vLLM** 在 Hopper 上默认全链路 FP8（主 KV `fp8_ds_mla` 584 B + Indexer `fp8` 132 B），零扩宽开销、无 `compact_pages` 显存反噬、不拆 SWA 组，更为通用最优；本分支实现的 SM90 MXFP4 路径用于需要显式对齐 68 B MXFP4 格式/精度或异构 PD 互通时的无退化选项。

---

## 2. 基线与工程改动总览

相对基线 `8aceb9705f`，本分支的 SM90 MXFP4 工作分为三个演进阶段，共涉及 **20 个工程/测试/文档文件**（不含工作区个人学习笔记 `compressor.py` 与 `model_runner.py`）：

### 阶段 1：SM90 MXFP4 Dense Decode（`compact_decode`）与 FULL CUDA Graph 解锁

- **核心问题**：原代码在 SM90 MXFP4 Decode 走逐请求 nonpaged gather + 非分页 logits，且捕图时读取设备标量导致 FULL CUDA Graph 失败。
- **实现方案**：
    - `vllm/v1/attention/backends/mla/indexer.py`：新增 `CompactDecodePages` 静态缓冲管理，3-pass GPU 去重、重映射、清理活跃物理页；`build` 与 draft update 共享 `_refresh_sm90_compact_decode_pages`，全程零 host sync，解锁全部 7 档 FULL CUDA Graph。
    - `vllm/model_executor/kernels/attention/dsa/fp4_to_fp8.py`：新增 Triton 精确扩宽算子 `widen_fp4_to_fp8`、`widen_fp4_to_fp8_and_scale_weights`、`widen_paged_fp4_to_fp8`（显式 RTNE + 位构造 UE8M0→FP32 scale，支持 `page_size ∈ {16, 32, 64}` 及 `cap` 截断）。
    - `vllm/model_executor/layers/sparse_attn_indexer.py`、`vllm/v1/attention/ops/common.py`：接入批量 paged logits；`pack_seq_triton` / `unpack_seq_triton` 支持显式传入 `max_len` / `num_tokens` 消除 host `.item()` 同步。
    - `vllm/models/deepseek_v41/attention.py`、`vllm/models/deepseek_v41/nvidia/specialized_decode/hopper/indexer.py`：新增静态 `widen_decode_kv` producer 标志，同源 consumer 复用已扩宽缓冲；修复 `mqa_cls.weights_dtype` 引用。
    - `vllm/v1/core/kv_cache_planning.py`、`vllm/v1/kv_cache_interface.py`、`vllm/v1/worker/gpu/attn_utils.py`：新增 `compact_indexer_block_size` spec 字段、`_reserve_compact_indexer_workspace` 显存预算预留及 KV 绑定时静态缓冲预分配。

### 阶段 2：`SparseAttnIndexer` SM90 MXFP4 Prefill 候选消费者优化

- `vllm/model_executor/layers/sparse_attn_indexer.py`：新增 `_try_sm90_compact_prefill` 与 `_widen_sm90_consumer_k`，当 `indexer_sparse_logits=False`（稠密掩码候选路径）执行 SM90 MXFP4 Prefill 候选消费时，仅打包并扩宽候选块命中的 K 页，避免全上下文扩宽。

### 阶段 3：`CandidateIndexer`（L24/28/32/36）SM90 MXFP4 Decode 直读与 Prefill 1× FP8 池复用

- `vllm/models/deepseek_v41/nvidia/ops/candidate_paged_logits.py`：实现 SM90 CuTeDSL `use_fp4=True` 路径（64 B 非 swizzle TMA `byte_alignment=1024`、2-stage 多 tile 流水、160 B SMEM LUT + `cute.arch.prmt` 向量解包、融合 packed-Q 解包 prologue），用于纯 Decode 直读 MXFP4 页。
- `vllm/models/deepseek_v41/nvidia/ops/candidate_indexer.py`、`vllm/v1/attention/backends/mla/indexer.py`：
    - 提取 `compact_sm90_page_table()`；在 Prefill / Mixed 步由首个 consumer（L24）执行一次 `prefill_compact`（去重 + `widen_paged_fp4_to_fp8` 写入 `compact_pages.kv`），随后 L24/28/32/36 四层全部复用 `plan.fp8_kv`，配合 `widen_fp4_to_fp8_and_scale_weights` 走原生 FP8 TMA `candidate_paged_logits(..., use_fp4=False)`，保持 8-token 精确候选粒度并将 Prefill 阈值统一回 `L >= 2 * max(width, q_len)`。
    - 纯 Decode 步保持 `plan.fp8_kv is None`，直读 68 B MXFP4 页。
- `vllm/models/deepseek_v4/common/ops/fused_indexer_q.py`：SM90 增加无 `cvt.e2m1x2` 的 Triton RTNE `_fp32_to_fp4_sm90`，并在 SM90 上绕过仅支持 SM100+ 的 CuTeDSL E2M1 量化核。
- `vllm/config/attention.py`、`docs/features/quantization/quantized_kvcache.md`：更新 SM90 MXFP4 `indexer_sparse_logits` 默认支持说明与文档。

### 测试与 CI 注册（6 个文件）

- `tests/kernels/attention/test_fp4_to_fp8.py`（新增，227 行）：14-binade 精确边界、极值指数、weights 融合、`page_size=[16, 32, 64]` 逐比特 paged 扩宽验证。
- `tests/kernels/attention/test_sm90_fp4_indexer.py`（新增，488 行）：SM90 MXFP4 dense prefill/decode、多窗口 prefill、TP2、shared decode CUDA Graph、ragged decode、prefill consumer 入口及候选 top-k 精确对齐。
- `tests/model_executor/layers/test_mla_short_prefill_indexer.py`：扩展 MXFP4 零容差 logits 对照、大步长（`>2^33` B）、变参 Graph replay，新增 spy 断言 `widen_paged_fp4_to_fp8` 在 MXFP4 Prefill/Mixed 仅执行 1 次、纯 Decode 执行 0 次。
- `tests/models/deepseek_v41/nvidia/test_candidate_indexer.py`：验证 SM90 MXFP4 默认开启及显式 `True/False` 开关。
- `tests/kernels/test_fused_indexer_q_rope_quant.py`：放开 SM90 MXFP4 融合 Q 量化测试门控。
- `.buildkite/test_areas/kernels.yaml`：将新增的两个 SM90 测试文件注册至 Buildkite 核测试组。

---

## 3. 测试环境与正确性回归验证

所有测试均在 8×NVIDIA H200（`job-c95339fc-fc2f-449d-a1a2-e13e44e52e61-worker-0`，Python 3.13 / CUDA 13 / CuTeDSL 4.8.0 / pinned DeepGEMM）实机执行：

| 测试集 | 执行设备 | 结果汇总 | 覆盖要点 |
| --- | --- | --- | --- |
| 核心 4 文件回归（`regress_fp8pool.log`） | H200 GPU 5, 6 | **`175 passed, 24 skipped, 56 warnings in 88.23s`** | 22 项仅 SM100，2 项缺可选 `vllm._deepselect_C`；覆盖 P=16/32/64、8/16 块、next_n=1/2/4/6、非对齐页、`>2^33` B 步长、变参 Graph replay、Prefill 1 次扩宽 / Decode 0 次扩宽断言、持久缓冲零增长 |
| Fused-Q 回归（`fusedq_fp8pool.log`） | H200 GPU 5 | **`80 passed, 38 deselected, 27 warnings in 23.56s`** | SM90 Triton MXFP4 Q RoPE + 量化与非融合参考完全一致 |
| 阶段 1 Live Engine 算子同输入对照（`oracle-live-ab-dec04`） | H200 GPU 5, 6 (TP2) | **103,434 / 103,434 logits 逐比特一致** | 同输入 Q / MXFP4 K / weights 下，旧 nonpaged 与新 `compact_decode` 全部有限且 0 bit 差异；两 rank 合计 **88/88 行** top-k 集合与长度完全一致（后端返回无序 top-k，顺序一致 1/88） |
| 阶段 2 Prefill Consumer 对照（`Prefill-H200.md`） | H200 GPU 5 | **30 / 30 工况 ID 一致** | `context ∈ [8K..128K]` × `q_len ∈ [16, 64, 512]` × `64/128 blocks` |
| 阶段 3 CandidateIndexer Benchmark 内置校验 | H200 GPU 4 | **31 / 31 工况零误差通过** | 16 单请求 Prefill + 3 多请求 Prefill + 12 Decode 计时前逐一校验排序后 top-k ID；平局行校验对应 FP8 reference logits 多重集逐比特相等 |

> **关于整模贪心采样一致性（`order-ablation-dec04` 说明）**：在 5 层截取模型上固定 7 条 prompt × 3 次重复（每次生成 16 token），21 对比较的 16-token 完全匹配数：baseline eager 自身 8/21、Phase 1 eager 自身 7/21、Phase 1 FULL 自身 5/21；即使在诊断树中对两侧返回的 top-k 按逻辑位置排序后，baseline 自身仍仅 4/21、对 FULL 仍 3/21。这说明整模贪心采样波动源于非确定性归约与平局，不能用于替代算子级逐比特对照。

---

## 4. 完整性能测试结果

### 4.1 阶段 1 Decode Microbenchmark（H200 GPU 4，P64，32 heads，top-k 512）

单卡 CUDA event 计时（5 次 warmup，30 次中位数），对比旧 SM90 MXFP4 nonpaged fallback 与新 `compact_decode`（完整来源：`SM90-MXFP4-Decode-H200.md`）：

| B | 压缩长度 L | 仅 Op：Unique 旧 → 新 (加速) | 仅 Op：Shared 旧 → 新 (加速) | 含 Metadata：Unique 旧 → 新 (加速) | 含 Metadata：Shared 旧 → 新 (加速) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2048 | `5.6437 → 0.0513 ms` (**110.06×**) | `5.6194 → 0.0513 ms` (**109.62×**) | `5.7361 → 0.0707 ms` (**81.09×**) | `5.6350 → 0.0708 ms` (**79.55×**) |
| 1 | 8192 | `5.5327 → 0.0551 ms` (**100.49×**) | `5.6682 → 0.0544 ms` (**104.19×**) | `5.6772 → 0.0731 ms` (**77.68×**) | `5.6557 → 0.0729 ms` (**77.57×**) |
| 1 | 16384 | `5.5784 → 0.0589 ms` (**94.74×**) | `5.5575 → 0.0585 ms` (**94.96×**) | `7.4727 → 0.0773 ms` (**96.68×**) | `8.6717 → 0.0783 ms` (**110.77×**) |
| 8 | 2048 | `51.2572 → 0.0548 ms` (**935.35×**) | `49.3645 → 0.0536 ms` (**920.70×**) | `49.3738 → 0.0748 ms` (**660.50×**) | `49.3544 → 0.0730 ms` (**676.01×**) |
| 8 | 8192 | `49.4720 → 0.0681 ms` (**726.33×**) | `51.4681 → 0.0577 ms` (**892.55×**) | `49.4162 → 0.0881 ms` (**560.63×**) | `49.5258 → 0.0775 ms` (**638.75×**) |
| 8 | 16384 | `49.6908 → 0.0849 ms` (**585.20×**) | `49.6522 → 0.0623 ms` (**796.52×**) | `49.6584 → 0.1073 ms` (**462.68×**) | `49.7445 → 0.0822 ms` (**605.22×**) |
| 32 | 2048 | `199.6228 → 0.0661 ms` (**3020.93×**) | `199.7537 → 0.0547 ms` (**3649.40×**) | `199.6849 → 0.0880 ms` (**2268.73×**) | `199.8521 → 0.0756 ms` (**2642.99×**) |
| 32 | 8192 | `199.8096 → 0.1117 ms` (**1788.61×**) | `199.7465 → 0.0608 ms` (**3282.71×**) | `199.9412 → 0.1342 ms` (**1490.14×**) | `200.1266 → 0.0825 ms` (**2426.37×**) |
| 32 | 16384 | `200.4502 → 0.1761 ms` (**1138.09×**) | `200.7515 → 0.0690 ms` (**2908.43×**) | `200.5570 → 0.1993 ms` (**1006.17×**) | `200.6981 → 0.0927 ms` (**2164.56×**) |
| 64 | 2048 | `398.5358 → 0.0819 ms` (**4867.79×**) | `398.2493 → 0.0573 ms` (**6952.68×**) | `399.0891 → 0.1040 ms` (**3835.62×**) | `398.7516 → 0.0779 ms` (**5117.45×**) |
| 64 | 8192 | `399.5106 → 0.1744 ms` (**2290.14×**) | `399.5891 → 0.0662 ms` (**6035.36×**) | `399.8978 → 0.1974 ms` (**2025.58×**) | `399.6197 → 0.0889 ms` (**4492.94×**) |
| 64 | 16384 | `401.3144 → 0.2932 ms` (**1368.96×**) | `401.4299 → 0.0786 ms` (**5109.85×**) | `401.3891 → 0.3188 ms` (**1258.94×**) | `401.6115 → 0.1044 ms` (**3848.62×**) |

- **汇总**：仅 Op 24 工况提速中位数 **`1036.72×`**（`94.74×–6952.68×`）；含 metadata build 几何平均提速 **`741.43×`**；FP8 对照组 24 工况延迟比中位数 **`1.0140×`**（`0.9976×–1.0345×`，无回退）。

### 4.2 阶段 1 5-Layer TP2 服务 A/B（H200 GPUs 5/6，`dsv41-marlin-5layer-20260924/a`）

配置：`TP=2`，`ratio=2`，`block_size=64`（物理页 `P=32`），`max_model_len=8832`，`max_num_batched_tokens=2048`，`max_num_seqs=64`，8 GiB KV/rank，async scheduling，prefix cache 开启。

1. **Phase 1 MXFP4 vs 旧 MXFP4 fallback（192 工况，`serve-ab-dec04/ab-digest.md`）**：
    - 旧 MXFP4 无法捕获 FULL CUDA Graph（最佳旧模式均为 PIECEWISE）；Phase 1 成功捕获全部 7 档 FULL CUDA Graph。
    - 总体输出吞吐中位数 **`10.35×`**（`2.50×–31.13×`），eager/eager 中位数 **`4.37×`**，平均 TPOT 改善中位数 **`12.96×`**。

    | B | 75% Prefix | eager/eager 输出吞吐中位数 | FULL / 最佳旧模式输出吞吐中位数 (min..max) | TTFT 改善中位数 | TPOT 改善中位数 |
    | ---: | --- | ---: | ---: | ---: | ---: |
    | 1 | 无 | `1.39×` | `2.80×` (`2.50..3.07`) | `0.98×` | `3.06×` |
    | 1 | 75% | `1.39×` | `3.02×` (`2.81..3.18`) | `0.90×` | `3.14×` |
    | 8 | 无 | `3.42×` | `7.70×` (`5.46..8.59`) | `1.26×` | `9.52×` |
    | 8 | 75% | `3.65×` | `10.52×` (`8.59..12.83`) | `1.19×` | `12.61×` |
    | 32 | 无 | `7.69×` | `12.43×` (`6.46..20.01`) | `2.11×` | `17.49×` |
    | 32 | 75% | `10.33×` | `21.17×` (`14.33..27.99`) | `1.90×` | `26.52×` |
    | 64 | 无 | `10.37×` | `13.39×` (`8.04..23.02`) | `3.13×` | `18.75×` |
    | 64 | 75% | `16.49×` | `27.44×` (`16.46..31.13`) | `2.91×` | `34.21×` |

2. **Phase 1 MXFP4 vs Stock vLLM FP8（48 工况 ABBA，`stock-dec04-orig/ORIGINAL-vLLM-vs-Phase1.md` & `summary.log`）**：
    - 192 次运行（5,040 请求，1,935,360 输出 token）：Phase 1 MXFP4 / Stock FP8 输出吞吐比中位数 **`1.0092×`**（范围 `0.871×–1.261×`，runwise 中位数 `1.0059×`），TPOT 中位数比 `0.991×`，与 Stock FP8 基本持平。

### 4.3 阶段 1 完整 40-Layer `DeepSeek-V4.1-Flash` 8×H200 TP8 端到端服务 A/B

配置：完整 40 层 checkpoint（48 shards，单卡权重加载 `41.87 GiB`），8×H200 `TP=8`，`FULL_DECODE_ONLY`，`24 GiB` KV/rank，`max_model_len=16384`，`max_num_batched_tokens=2048`，`max_num_seqs=64`，ABBA 顺序（`Phase1 / Stock / Stock / Phase1`），共 24 工况 × 4 轮 = 96 块（2,520 请求，1,505,280 输出 token；来源：`full-tp8-dec04/Full-Flash-TP8-H200.md`、`summary.log`）。

| B | ISL/OSL | 75% Prefix | Stock FP8 (tok/s) | Phase 1 MXFP4 (tok/s) | 吞吐比 | Mean TTFT FP8 / MXFP4 (ms) | Mean TPOT FP8 / MXFP4 (ms) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2048/256 | 0 | 5.5 | 5.4 | 0.980 | 647.81 / 649.44 | 180.01 / 183.72 |
| 1 | 2048/256 | 1 | 5.6 | 5.5 | 0.984 | 555.55 / 517.62 | 176.09 / 179.04 |
| 1 | 4096/512 | 0 | 5.5 | 5.5 | 0.998 | 1032.31 / 1063.17 | 179.71 / 180.02 |
| 1 | 4096/512 | 1 | 5.6 | 5.4 | 0.976 | 573.12 / 621.31 | 179.41 / 183.78 |
| 1 | 8192/1024 | 0 | 5.5 | 5.4 | 0.992 | 2153.68 / 2215.22 | 180.72 / 182.17 |
| 1 | 8192/1024 | 1 | 5.5 | 5.5 | 0.995 | 1038.98 / 1270.12 | 179.78 / 180.51 |
| 8 | 2048/256 | 0 | 39.0 | 39.0 | 0.999 | 3501.29 / 3859.47 | 189.30 / 188.10 |
| 8 | 2048/256 | 1 | 41.1 | 41.8 | 1.017 | 1706.52 / 1609.61 | 187.43 / 184.70 |
| 8 | 4096/512 | 0 | 39.1 | 38.9 | 0.993 | 5936.52 / 5806.73 | 190.88 / 192.36 |
| 8 | 4096/512 | 1 | 41.0 | 41.1 | 1.002 | 2214.70 / 2555.98 | 190.41 / 189.24 |
| 8 | 8192/1024 | 0 | 39.3 | 39.3 | 1.000 | 10664.03 / 10791.82 | 190.85 / 190.59 |
| 8 | 8192/1024 | 1 | 41.4 | 41.6 | 1.005 | 3995.10 / 3557.83 | 189.00 / 188.64 |
| 32 | 2048/256 | 0 | 54.3 | 53.8 | 0.991 | 11907.71 / 11811.12 | 525.81 / 531.19 |
| 32 | 2048/256 | 1 | 59.1 | 58.7 | 0.993 | 4297.42 / 4324.75 | 520.35 / 523.78 |
| 32 | 4096/512 | 0 | 54.6 | 54.4 | 0.997 | 21893.43 / 21693.35 | 525.43 / 527.82 |
| 32 | 4096/512 | 1 | 59.1 | 58.1 | 0.983 | 6946.68 / 7159.79 | 524.07 / 532.45 |
| 32 | 8192/1024 | 0 | 54.7 | 54.4 | 0.994 | 39268.74 / 39558.46 | 528.25 / 531.82 |
| 32 | 8192/1024 | 1 | 58.7 | 58.6 | 0.998 | 12880.93 / 12554.64 | 528.27 / 529.42 |
| 64 | 2048/256 | 0 | 91.3 | 90.0 | 0.985 | 22827.87 / 22551.25 | 564.24 / 573.86 |
| 64 | 2048/256 | 1 | 106.4 | 105.9 | 0.995 | 7767.82 / 7848.68 | 558.76 / 561.51 |
| 64 | 4096/512 | 0 | 91.7 | 90.9 | 0.991 | 43700.56 / 43036.78 | 563.70 / 569.71 |
| 64 | 4096/512 | 1 | 107.6 | 107.0 | 0.995 | 13217.37 / 13442.99 | 555.55 / 558.14 |
| 64 | 8192/1024 | 0 | 93.2 | 91.6 | 0.983 | 81002.42 / 82062.43 | 557.22 / 567.97 |
| 64 | 8192/1024 | 1 | 108.4 | 108.5 | 1.000 | 24433.27 / 24183.49 | 553.18 / 553.34 |

- **吞吐汇总**：24 工况吞吐比范围 **`0.9756×–1.0168×`**，中位数 **`0.9946×`**（`0` 项 `<0.95×`，`0` 项 `>1.05×`），TPOT 中位数比 `1.0058×`（与 Stock FP8 基本持平）。
- **KV 池实测日志差异**：在相同 `24 GiB` KV 预算下，Stock FP8 分配为 `GPU KV cache size: 3,039,452 tokens`（`185.51×`，`kv cache group sizes = (32×7, 64, 8)`），而 MXFP4 分配为 `GPU KV cache size: 3,015,697 tokens`（`184.06×`，`kv cache group sizes = (32×8, 64, 8)`）——因 Full 块缩小引发 SWA 7→8 分组裂变，详见第 5 节。

### 4.4 阶段 2 `SparseAttnIndexer` SM90 MXFP4 Prefill 候选消费者（H200 GPU 5）

120 次/窗口 × 12 交替窗口中位数，不含公共 cache gather（来源：`prefill-tune-dec04/Prefill-H200.md`），30/30 工况 ID 一致且全胜 dense baseline：

| Context | q_len | 64 blocks: Dense → New ms (加速) | 128 blocks: Dense → New ms (加速) |
| ---: | ---: | ---: | ---: |
| 8192 | 16 | `0.4138 → 0.0029` (**143.53×**) | `0.4145 → 0.3283` (**1.26×**) |
| 8192 | 64 | `0.4063 → 0.0031` (**131.63×**) | `0.3968 → 0.3304` (**1.20×**) |
| 8192 | 512 | `0.4030 → 0.3165` (**1.27×**) | `0.4029 → 0.3170` (**1.27×**) |
| 16384 | 16 | `0.4142 → 0.0029` (**143.80×**) | `0.4147 → 0.3264` (**1.27×**) |
| 16384 | 64 | `0.3985 → 0.0031` (**129.65×**) | `0.3983 → 0.3305` (**1.21×**) |
| 16384 | 512 | `0.4324 → 0.3846` (**1.12×**) | `0.4523 → 0.3864` (**1.17×**) |
| 32768 | 16 | `0.5008 → 0.0029` (**173.71×**) | `0.5005 → 0.3751` (**1.33×**) |
| 32768 | 64 | `0.5276 → 0.0031` (**172.38×**) | `0.5277 → 0.4530` (**1.16×**) |
| 32768 | 512 | `0.7331 → 0.6590` (**1.11×**) | `0.7364 → 0.6588` (**1.12×**) |
| 65536 | 16 | `0.8785 → 0.0029` (**304.96×**) | `0.8783 → 0.3745` (**2.34×**) |
| 65536 | 64 | `0.9079 → 0.0031` (**295.50×**) | `0.9077 → 0.3813` (**2.38×**) |
| 65536 | 512 | `1.2314 → 1.1492` (**1.07×**) | `1.2473 → 1.1427` (**1.09×**) |
| 131072 | 16 | `1.5979 → 0.0029` (**554.12×**) | `1.6216 → 0.3746` (**4.33×**) |
| 131072 | 64 | `1.6643 → 0.0030` (**546.69×**) | `1.6657 → 0.3816` (**4.37×**) |
| 131072 | 512 | `2.3520 → 2.1776` (**1.08×**) | `2.3507 → 2.1775` (**1.08×**) |

### 4.5 阶段 3 `CandidateIndexer`（L24/28/32/36）演进对照（H200 GPU 4）

测试方法：每步 4 个 consumer（L24/28/32/36）共享 1 次 prepare，CUDA event 中位数除以 4 得单 consumer 耗时（ms/consumer），包含 Q 扩宽、权重乘法、候选打分、top-k 与 remap，Decode 使用 `torch.cuda.CUDAGraph`，Prefill eager（来源：`candidate-dec07/fused_lut_p.csv`、`fp8pool_prefill.csv`、`fp8pool_multi_prefill.csv`、`fp8pool_decode.csv`）。

#### 4.5.1 单请求 Prefill：直读 MXFP4 → 1× FP8 池复用 vs FP8 & Dense

| Q | L | 原生 FP8 (ms) | MXFP4 Dense (ms) | 旧直读 MXFP4 (`fused_lut_p`, ms) | **最终 1× FP8 池 (`fp8pool`, ms)** | Dense / 最终 | **FP8 / 最终** | `fp8_logits` / `fp4_logits` (ms) | `widen_setup` (ms, 总) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 16K | 0.2670 | 0.5939 | 0.5921 (dense) | 0.5895 (dense) | 1.01× | 0.453× | — | — |
| 16 | 32K | 0.1489 | 0.5691 | 0.1887 | **0.2176** | 2.62× | 0.684× | `0.0114 / 0.0113` | 0.0900 |
| 16 | 64K | 0.1472 | 0.5753 | 0.1906 | **0.2169** | 2.65× | 0.679× | `0.0116 / 0.0116` | 0.0895 |
| 16 | 128K | 0.1481 | 0.6966 | 0.1892 | **0.2178** | 3.20× | 0.680× | `0.0118 / 0.0118` | 0.0904 |
| 64 | 16K | 0.2554 | 0.5680 | 0.5809 (dense) | 0.5733 (dense) | 0.99× | 0.445× | — | — |
| 64 | 32K | 0.1492 | 0.5720 | 0.1890 | **0.2176** | 2.63× | 0.686× | `0.0307 / 0.0308` | 0.0892 |
| 64 | 64K | 0.1479 | 0.5796 | 0.1893 | **0.2167** | 2.67× | 0.682× | `0.0317 / 0.0313` | 0.0892 |
| 64 | 128K | 0.1484 | 0.7217 | 0.1894 | **0.2174** | 3.32× | 0.683× | `0.0325 / 0.0324` | 0.0901 |
| 512 | 16K | 0.2668 | 0.5785 | 0.5789 (dense) | 0.5821 (dense) | 0.99× | 0.458× | — | — |
| 512 | 32K | 0.2590 | 0.5876 | 0.5892 (dense) | **0.2829** | 2.08× | **0.916×** | `0.2072 / 0.2081` | 0.0891 |
| 512 | 64K | 0.2629 | 0.6047 | 0.6050 (dense) | **0.2864** | 2.11× | **0.918×** | `0.2109 / 0.2116` | 0.0888 |
| 512 | 128K | 0.2691 | 1.0427 | 0.5410 | **0.2945** | 3.54× | **0.914×** | `0.2159 / 0.2148` | 0.0903 |
| 2048 | 16K | 0.4550 | 0.6042 | 0.6058 (dense) | 0.6054 (dense) | 1.00× | 0.752× | — | — |
| 2048 | 32K | 0.9688 | 1.0096 | 1.0068 (dense) | **0.9975** | 1.01× | **0.971×** | `0.8182 / 0.8196` | 0.0882 |
| 2048 | 64K | 0.9870 | 1.8536 | 1.8620 (dense) | **1.0179** | 1.82× | **0.970×** | `0.8311 / 0.8324` | 0.0902 |
| 2048 | 128K | 0.9999 | 3.6483 | 2.0518 | **1.0252** | 3.56× | **0.975×** | `0.8447 / 0.8364` | 0.0907 |

#### 4.5.2 多请求 Prefill HBM 场景（`B=4`，`fp8pool_multi_prefill.csv`）

| B | L | Q | 原生 FP8 (ms) | MXFP4 Dense (ms) | **最终 1× FP8 池 (ms)** | Dense / 最终 | **FP8 / 最终** | `fp8_logits` / `fp4_logits` (ms) | `widen_setup` (ms, 总) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 64K | 512 | 0.9894 | 1.9959 | **1.0214** | **1.95×** | **0.969×** | `0.8349 / 0.8351` | 0.0958 |
| 4 | 128K | 512 | 1.0031 | 4.0400 | **1.0380** | **3.89×** | **0.966×** | `0.8509 / 0.8469` | 0.1187 |
| 4 | 128K | 2048 | 4.1838 | 14.7780 | **4.2280** | **3.50×** | **0.990×** | `3.6393 / 3.6311` | 0.1189 |

#### 4.5.3 Decode CUDA Graph（直读 MXFP4，`fp8pool_decode.csv` vs `fused_d.csv` / `fused_lut_d.csv`）

| B | L | 原生 FP8 (ms) | MXFP4 Dense (ms) | 算术解包 (`fused_d`, ms) | 查表初版 (`fused_lut_d`, ms) | **最终直读 MXFP4 (`fp8pool_decode`, ms)** | Dense / 最终 | **FP8 / 最终** | 单核 `fp8_logits` / `fp4_logits` (µs) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 8K | 0.0118 | 0.0285 | 0.0143 | 0.0140 | **0.0124** | 2.29× | **0.946×** | `5.23 / 5.11` |
| 1 | 32K | 0.0139 | 0.0355 | 0.0168 | 0.0162 | **0.0148** | 2.39× | **0.935×** | `5.21 / 5.18` |
| 1 | 64K | 0.0139 | 0.0366 | 0.0169 | 0.0163 | **0.0149** | 2.45× | **0.933×** | `5.22 / 5.20` |
| 1 | 128K | 0.0141 | 0.0403 | 0.0171 | 0.0165 | **0.0150** | 2.68× | **0.939×** | `5.13 / 5.13` |
| 16 | 8K | 0.0170 | 0.0345 | 0.0283 | 0.0216 | **0.0208** | 1.66× | **0.819×** | `8.51 / 12.01` |
| 16 | 32K | 0.0245 | 0.0606 | 0.0439 | 0.0311 | **0.0291** | 2.08× | **0.842×** | `12.26 / 18.10` |
| 16 | 64K | 0.0243 | 0.0810 | 0.0442 | 0.0314 | **0.0294** | 2.75× | **0.825×** | `12.47 / 18.11` |
| 16 | 128K | 0.0249 | 0.1231 | 0.0438 | 0.0312 | **0.0292** | 4.22× | **0.853×** | `12.60 / 18.19` |
| 64 | 8K | 0.0347 | 0.0557 | 0.0716 | 0.0484 | **0.0421** | 1.32× | **0.823×** | `24.76 / 32.13` |
| 64 | 32K | 0.0558 | 0.1194 | 0.1290 | 0.0834 | **0.0749** | 1.59× | **0.744×** | `42.93 / 61.04` |
| 64 | 64K | 0.0561 | 0.1961 | 0.1293 | 0.0839 | **0.0754** | 2.60× | **0.744×** | `43.00 / 61.40` |
| 64 | 128K | 0.0568 | 0.3514 | 0.1286 | 0.0840 | **0.0756** | 4.65× | **0.752×** | `43.61 / 61.40` |

---

## 5. 理论 Roofline 与极限显存定量分析

### 5.1 算力与访存 Roofline 剖析

- **Prefill（1× FP8 池复用）**：L24 将活跃物理页扩宽为 132 B FP8 后，L24/28/32/36 四层复用同一份 FP8 池并调用原生 FP8 TMA WGMMA。其单核打分耗时与原生 FP8 完全持平（例如 `Q=2048, L=128K` 单核 `0.836 ms` vs FP8 `0.845 ms`），额外代价仅剩 `widen_setup`（单请求 `~0.090 ms`、4 请求 `~0.119 ms`，均摊 `~0.022–0.030 ms/层`）及每层 Q 扩宽。因此理论上限严格为 `1.00×` FP8，大 `Q` 下已达 `0.97×–0.99×`。
- **Decode（直读 68 B MXFP4）**：单条请求候选打分固定处理 `2048 × 8 = 16,384` 个 KV 位置（FP8 仅 `2.16 MB/req`，MXFP4 仅 `1.11 MB/req`），且 `B=1/16/64` 时大量数据命中 H200 `50 MB` L2。虽然直读 MXFP4 将每个 tile 的载荷访存减半，但 SM90 无硬件 FP4 解码，1-Warpgroup 主循环中每个 tile 都必须用 CUDA Core 执行 `prmt` 查表与符号合并再写回 SMEM 喂 WGMMA，导致 `B=16/64` 单核耗时比 FP8 慢 `~40%–45%`（`18.1 vs 12.5 µs`、`61.4 vs 43.6 µs`）。若要掩盖解包延迟，需拆成 2-Warpgroup Warp-Specialized 异步流水线，但即便做到极致也仅在超大并发 HBM-bound 区间有微弱带宽优势，工程 ROI 过低。

### 5.2 单 Token 精确 KV Cache 账本

`DeepSeek-V4.1-Flash`（40 层，`kv_source_layer_ids = [2, 8, 14, 20]`，`compress_ratios = [2, 2, 2, 1]`，`max_tp_shards = 1` 每 TP rank 全量复制）长上下文等效状态数为 `3 × 0.5 + 1 × 1 = 2.5 states/token`：

| 长上下文 Full-KV 组件（单卡） | H200 (SM90) `fp8_ds_mla` | B200 (SM100) `fp8_ds_mla` | B200 (SM100) `nvfp4_ds_mla` | 对比：DeepSeek-V3.2（61 层不共享） |
| --- | ---: | ---: | ---: | ---: |
| 主压缩 MLA KV | `1,460 B` (`584×2.5`) | `1,320 B` (`528×2.5`) | `720 B` (`288×2.5`) | `40,016 B` (`656×61`) |
| Indexer FP8（`132 B/state`） | `330 B`（对齐 `351 B`） | `330 B`（对齐 `336 B`） | `330 B`（对齐 `336 B`） | `8,052 B` |
| Indexer MXFP4（`68 B/state`） | `170 B`（对齐 `180 B`） | `170 B`（对齐 `176 B`） | `170 B`（对齐 `176 B`） | `4,148 B` |
| 单 token 节省（Indexer 降幅） | `160 B`（对齐 `171 B`，**-48.5%**） | `160 B`（**-48.5%**） | `160 B`（**-48.5%**） | `3,904 B`（**-48.5%**） |
| FP8 Indexer 占总 Full-KV 比例 | **18.4%**（对齐 **19.2%**） | **20.0%** | **31.4%** | **16.8%** |
| 改 MXFP4 总 Full-KV 理论容量增益 | **+10.3%**（理论省 8.9%–9.4%） | **+10.7%**（理论省 9.7%） | **+18.0%**（理论省 15.2%） | **+8.8%**（理论省 8.1%） |

### 5.3 极限场景理论占用与节省（纯 KV Pool，未扣 SM90 Workspace）

8×H200 TP=8 下单卡权重 `41.87 GiB`，`gpu_memory_utilization=0.90` 后可用 KV 池约 **`80 GiB/卡`**（8 卡物理 HBM 合计 `640 GiB`，但因 TP 复制，token 容量受单卡限制）：

| 场景（`DeepSeek-V4.1-Flash`） | 总 Token 数 | Indexer FP8（单卡） | Indexer MXFP4（单卡） | 理论节省（单卡 / 8 卡合计） | 总 Full-KV FP8（单卡） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 单请求 128K | `128K` | `0.04 GiB` | `0.02 GiB` | `0.02 GiB` / `0.2 GiB` | `0.22 GiB` |
| 单请求 1M（`max_position_embeddings`） | `1M` | `0.32 GiB` | `0.17 GiB` | `0.16 GiB` / `1.2 GiB` | `1.75 GiB` |
| 高并发 `B=64 × 128K` | `8M` | `2.58 GiB` | `1.33 GiB` | `1.25 GiB` / `10.0 GiB` | `13.98 GiB` |
| 超高并发 `B=128 × 128K` | `16M` | `5.16 GiB` | `2.66 GiB` | `2.50 GiB` / `20.0 GiB` | `27.97 GiB` |
| 极限 `B=32 × 1M` 或 `B=256 × 128K` | `32M` | `10.31 GiB` | `5.31 GiB` | `5.00 GiB` / `40.0 GiB` | `55.94 GiB` |
| 打满单卡 80 GiB H200 KV 池（物理极限） | `~47.0M` | `14.45 GiB`（对齐 `15.37 GiB`） | `7.44 GiB`（对齐 `7.88 GiB`） | **`7.01 GiB`（对齐 `7.49 GiB`） / `56–60 GiB`** | `~80 GiB` |

### 5.4 SM90 真实净收益（扣除 `compact_pages` 与 SWA 分组效应）

在 80 GiB H200 KV 池（`async_scheduling=True`，`max_num_batched_tokens=2048`）下，结合 `_reserve_compact_indexer_workspace`（`cr=2` `4,228 B` + `cr=1` `8,452 B` = `12,680 B/64-tok block` = **`198 B/tok`**）及 SWA 7→8 分组裂变，精确净容量对比如下：

| H200 80 GiB 配置场景 | `compact_pages` 预留 | 纯 Full-KV 池容量（FP8 → MXFP4 净值） | vLLM 实际 `max_conc`（含 SWA） |
| --- | ---: | ---: | ---: |
| 超大 Prefix Cache（`L=128K, max_seqs=64`，活跃上限 `8.4M`） | `1.56 GiB` | `47.02M → 50.86M`（**`+8.2%`**，净省 `~6.0 GiB`） | `246.5× → 255.3×`（**`+3.6%`**） |
| 超长 Prefix + 低并发（`L=1M, max_seqs=8`，活跃上限 `8.4M`） | `1.56 GiB` | `47.02M → 50.86M`（**`+8.2%`**，净省 `~6.0 GiB`） | `42.4× → 45.5×`（**`+7.3%`**） |
| 高并发（`L=128K, max_seqs=256`，活跃上限 `33.6M`） | `6.21 GiB` | `47.02M → 47.85M`（`+1.8%`） | `246.5× → 240.2×`（`-2.6%`） |
| 极限高并发打满（`L=1M, max_seqs=64`，活跃上限 `67.1M`） | **`8.57 GiB`** | `47.02M → 46.32M`（**`-1.5%`**，净亏 `~1.1 GiB`） | `42.4× → 41.5×`（`-2.2%`） |
| 对照：B200 SM100 120 GiB（`fp8_ds_mla`，无 `compact_pages`） | `0 GiB` | `77.70M → 86.05M`（**`+10.7%`**） | `L=1M`: `59.2× → 65.5×`（**`+10.7%`**） |
| 对照：B200 SM100 120 GiB（`nvfp4_ds_mla`，无 `compact_pages`） | `0 GiB` | `121.07M → 140.70M`（**`+16.2%`**） | `L=1M`: `87.8× → 93.1×`（**`+6.0%`**） |

---

## 6. 与 SGLang 上游实现对照

基于上游 `sgl-project/sglang`（`main` 分支）核对：

| 对比维度（Hopper / H200 跑 `DeepSeek-V4.1-Flash`） | SGLang | vLLM |
| --- | --- | --- |
| 主压缩 MLA KV + 40 层 SWA KV | **FP8 (`584 B`, `KVLayout.V4`)**；`V41_FP4`（`288 B`）仅限 SM100/SM103 与 gfx950，Hopper 强制回退或报错 | **FP8 (`584 B`, `fp8_ds_mla`)**；`nvfp4_ds_mla` 仅限 SM100（及 SM80 软解路径），Hopper 拒绝 |
| Indexer K Cache 存储格式 | **全平台写死 MXFP4 (`68 B`, `force_fp4=True`)**，优先对齐训练精度与跨平台格式 | **默认 FP8 (`132 B`)**，同时通过 `indexer_kv_dtype="mxfp4"` 提供可选 68 B MXFP4 |
| Hopper 上 MXFP4 Indexer 处理策略 | PR `#50719`（Full Top-K / Publisher）+ PR `#52841`（Consumer，OPEN）：将 MXFP4 扩宽为 FP8 缓存并路由至 DeepGEMM，核心动机是摆脱极慢的 Torch BF16 fallback（1M 上下文临时显存 3.4 GB → 1.18 GB，端到端延迟降 7.6%–17.5%） | 默认走原生 FP8；显式启用 `mxfp4` 时，本分支实现 Dense Decode `compact_decode` + Candidate Decode 直读 MXFP4 + Candidate Prefill 1× FP8 池复用（保持 8-token 候选粒度），将 MXFP4 性能拉至接近 FP8 持平 |

---

## 7. 原始日志索引与复现指引

### 归档数据目录

- **本地归档**：`/home/tttony/workspace/benchmark-results/sm90-decode-phase1-0c244/`
    - `SM90-MXFP4-Decode-H200.md`：阶段 1 Decode microbenchmark（仅 op & 含 metadata）与 5-layer TP2 192 工况服务 A/B。
    - `stock-dec04-orig/ORIGINAL-vLLM-vs-Phase1.md` & `summary.log`：5-layer TP2 Phase 1 MXFP4 vs Stock vLLM FP8（48 工况 ABBA）。
    - `full-tp8-dec04/Full-Flash-TP8-H200.md`、`Paired-Client-Metrics.md` & `summary.log`：完整 40 层 8×H200 TP8 端到端 A/B（24 工况 ABBA）。
    - `prefill-tune-dec04/Prefill-H200.md` & `pytest_final.log`：阶段 2 `SparseAttnIndexer` Prefill 候选消费者 30/30 压测。
    - `candidate-dec07/REPORT.md`、`fused_d.csv`、`fused_p.csv`、`fused_lut_d.csv`、`fused_lut_p.csv`、`fp8pool_prefill.csv`、`fp8pool_multi_prefill.csv`、`fp8pool_decode.csv`、`regress_fp8pool.log`、`fusedq_fp8pool.log`：阶段 3 `CandidateIndexer` 全套演进数据与最终回归日志。
- **远端 H200 目录**：`qz_dev:/inspire/hdd/global_user/wangtongyu-25057/sm90-decode-phase1-0c244/`（包含上述脚本、server/client 完整日志、`oracle-live-ab-dec04/` 与 `order-ablation-dec04/`）。

### H200 回归复现命令

```bash
# 在 H200 worker 上执行核心 4 文件回归（预期 175 passed, 24 skipped）
CUDA_VISIBLE_DEVICES=5,6 .venv/bin/python -m pytest \
    tests/models/deepseek_v41/nvidia/test_candidate_indexer.py \
    tests/model_executor/layers/test_mla_short_prefill_indexer.py \
    tests/kernels/attention/test_sm90_fp4_indexer.py \
    tests/kernels/attention/test_fp4_to_fp8.py \
    -q --tb=short -rs

# Fused-Q MXFP4 SM90 回归（预期 80 passed, 38 deselected）
CUDA_VISIBLE_DEVICES=5 .venv/bin/python -m pytest \
    tests/kernels/test_fused_indexer_q_rope_quant.py \
    -k test_fused_indexer_q_rope_quant_matches_unfused \
    -q --tb=short -rs
```
