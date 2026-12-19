# Zero-to-SGLang 黑客松实战总方案（方向二推理优化主攻 + 穿帮检测案例落地）

> **适用赛事**：Datawhale × SGLang「Build on SGLang」线上黑客松（`2027.01.11 – 01.17`，`01.15 24:00` 封版提交）  
> **硬件资源**：每队独占 **1 张 AMD Radeon PRO W7900D（48GB GDDR6，RDNA3 `gfx1100`，ROCm）** + 100GB RAM + ~300GB 本地盘 + 25GB 持久盘  
> **核心定位**：**以方向二（SGLang 框架/Kernel 推理性能优化 + 社区 PR/Issue）为核心技术主线**，锁定镜像自带 `Qwen4-35B Q4` 冲击**最佳推理优化奖与方向二满分**；同时以**视频穿帮检测智能体（`SpotGoof-Agent`）**作为**方向一必交应用案例**，用同一套自优 SGLang 底座完成“**底层 Benchmark 提速 + 真实多模态 Agent 业务加速**”双闭环。

---

## 1. 官方赛事规则与双线协同战略

根据官方规则（`datawhalechina.github.io/zero-to-sglang/ch/hackathon/rules`），所有队伍都必须提交方向一（离线一键启动应用），方向二为硬核实测冲奖赛道：

| 赛道 | 官方权重 / 奖项 | 硬性规则与评测标准 | 我们的打法与工程交付物 |
|---|---|---|---|
| **方向二（核心主攻）**<br>改 SGLang 框架与 Kernel 做推理优化 | **15% 加分 + 「最佳推理优化奖」** | 1. **模型与量化不可更换**：严格使用镜像自带 **`Qwen4-35B Q4` (4-bit)**<br>2. **客观实测计分**：`bench_serving`（吞吐 + TTFT/TPOT/ITL 延迟）+ `sgl-eval`（1000 题精度）<br>3. **精度红线**：**掉点 > 2 分扣 50%，掉点 > 5 分直接计 0 分**<br>4. **交付要求**：`Dockerfile` 必须基于 AMD 官方基础镜像并明确写出 `digest`，鼓励向 SGLang 社区提有效 Issue/PR | • `track2/` 全套体检、压测矩阵、精度守门、`gfx1100` MoE 调优与 Dockerfile 模板<br>• 围绕 `gfx1100` (Wave32) 做 5 层无损优化（调度/HIPGraph → MTP 投机解码 → `fused_moe` Triton Config → Attention/Kernel → 社区 PR） |
| **方向一（必交应用案例）**<br>基于自优 SGLang 构建垂类 Agent | **85% 基础分**<br>（用户价值 35% + 完成度 30% + 创意 20%） | 基于自建 SGLang 服务构建 Agent/垂类应用，`01.16` 断网离线检查 + `01.17` 离线一键启动演示 | • 复用同一个自优 `Qwen4-35B Q4` SGLang 实例承载 **`SpotGoof-Agent`（视频穿帮检测智能体）**<br>• 展示“方向二优化前 vs 优化后”在真实多模态长上下文并发 Agent 场景下的端到端提速 + 开源 Bench 证明 `Agent > 单模型` + 小红书实测案例 |

> **一句话协同逻辑**：**只维护一套自优 SGLang (`Qwen4-35B Q4`) 服务**——向上无缝支撑方向一 `SpotGoof-Agent` 穿帮检测应用案例，向下直接用官方 `bench_serving` + `sgl-eval` 跑出方向二硬核加速比，绝不浪费算力维护两套模型！

---

## 2. 方向二核心技术方案：`Qwen4-35B Q4` on AMD W7900D (`gfx1100`) 五层无损加速路线

### 2.1 硬件与模型瓶颈剖析（优化之前先看清瓶颈）
- **模型特征**：`Qwen4-35B-A3B`（Q4 量化，约 20–24GB 权重）是典型的 **稀疏 MoE + 多模态 + 原生 MTP（Multi-Token Prediction）头**架构，每 Token 仅激活约 3B 参数。
- **硬件特征**：AMD Radeon PRO W7900D 属于 **RDNA3 消费/工作站架构（`gfx1100`，Wave32）**，而非数据中心 CDNA（MI300X `gfx942`，Wave64），拥有 48GB GDDR6 显存（约 864 GB/s 显存带宽）。
- **三大真实性能瓶颈**：
  1. **Decode 阶段严重受限于显存带宽（Memory-Bandwidth Bound）**：低/中并发下每次仅解码 1 个 Token 却要搬运全部激活专家权重，算力单元严重空转；
  2. **RDNA3 `gfx1100` 缺少专属算子调优配置**：SGLang 上游 Triton `fused_moe` 配置和 `sgl-kernel` 主要为 NVIDIA 与 CDNA (`gfx942`) 编写，在 `gfx1100` (Wave32) 上容易触发次优默认 Tile、LDS 溢出或 Python 发射开销偏高；
  3. **并发调度与 Prefill/Decode 抢占**：默认 `--mem-fraction-static`、`--chunked-prefill-size`、`--max-running-requests` 与 HIPGraph 捕获档位未针对 48GB 单卡 + `bench_serving` 并发分布做细调。

### 2.2 五层递进优化路线（每一步必须过 `sgl-eval` 精度守门）

| 层级 | 优化手段 | 作用瓶颈 | 预期收益 | 精度风险 | 实施优先级 |
|---|---|---|---|---|---|
| **Tier 0** | **基线锁定与 Profiling** | 摸清 `bench_serving`（`C=1/8/16/32/64`）与 `sgl-eval` 1000 题原始分数，并用 PyTorch/ROCm Profiler 抓算子耗时 Top-5（`fused_moe` / `attention` / `gemm` / `launch overhead`） | 建立可信基准，找准真正的热点算子 | 无（基准） | **Day 1 上午必做** |
| **Tier 1** | **Serving 调度、显存池与 HIPGraph 调优** | • 精调 `--mem-fraction-static`（0.82–0.88，给 KV Cache 腾出最大槽位）<br>• 精调 `--chunked-prefill-size`（2048/4096/8192）与 `--schedule-conservativeness`<br>• 开启 HIP Graph（消除 RDNA3 算子 launch 开销）与 Overlap Scheduler<br>• 确保 RadixAttention 前缀缓存开启 | 吞吐 +10%~25%，低并发 TPOT/ITL 明显下降 | **0 掉点**（纯工程调度） | **Day 1 下午（稳赚）** |
| **Tier 2** | **开启并调优原生 MTP 投机解码** | `Qwen4-35B-A3B` 原生具备 MTP 头，在 SGLang 中开启 `--speculative-algorithm NEXTN`（或 EAGLE 兼容路径），调优 `--speculative-num-steps`（2–4）、`--speculative-eagle-topk`、`--speculative-num-draft-tokens`，单次前向并行验证多步草稿 | **单并发/中并发输出吞吐 +40%~100%，TPOT/ITL 减半** | **数学无损（0 掉点）** | **Day 2 核心大招** |
| **Tier 3** | **`gfx1100` (Wave32) `fused_moe` Triton Kernel 专属调优与代码优化** | • 用 `track2/tune_moe_gfx1100.sh` 针对 `Qwen4-35B-A3B` 实际 `(E, N, K, topk, Q4)` 维度在 W7900D 上搜索专属 `BLOCK_SIZE_M/N/K`、`num_warps`、`num_stages`、`waves_per_eu`<br>• 将生成的最优配置 JSON 写入 SGLang `fused_moe` 配置目录并打进 Dockerfile<br>• 排查并优化 Q4 反量化 + MoE 路由/归约中的多余内存拷贝或 Wave64 假设 | **高并发与全负载吞吐 +15%~40%**（核心 Kernel 硬核亮点） | **0 掉点**（算子等价） | **Day 2–3 核心硬核项** |
| **Tier 4** | **Attention 后端 / `sgl-kernel` `gfx1100` 适配与审慎 KV Cache 优化** | • 对比 `triton` vs 其他 ROCm Attention 后端在 `gfx1100` 上的 TTFT 与显存占用<br>• 尝试补丁放开 `sgl-kernel` 对 `gfx1100` 的 allowlist 限制，编译验证 RMSNorm / SiLU-Mul / RoPE / TopK 融合算子<br>• 若测试 FP8 KV Cache，**必须严格过 `track2/accuracy_gate.py`，掉点 ≥ 1.0 立即回滚** | 长序列与高并发进一步提速 | 低–中（**守门脚本强拦截**） | **Day 3–4 冲刺项** |
| **Tier 5** | **SGLang 社区有效 Issue / PR** | 把实测沉淀的 **RDNA3 `gfx1100` `fused_moe` 调优配置、MTP + HIPGraph 兼容修复、或 ROCm 多模态 RadixAttention 问题**整理成最小复现 + Patch，提交 SGLang 官方仓库 | 方向二直接加分 + 路演硬核背书 | 无 | **Day 3–4 同步推进** |

### 2.3 方向二实验铁律（防踩坑与防扣分）
1. **红线 1（绝不换模型/量化）**：所有方向二测试和最终 Dockerfile 必须 100% 指向镜像自带的 `Qwen4-35B Q4` 权重，禁止私自换权重或二次重压成低精度模型。
2. **红线 2（每次改动必跑双闸门）**：任何框架/Kernel 修改合入前，必须依次执行：
   - `bash track2/bench_matrix.sh`（固定 `--flush-cache`、`--seed 42`，记录所有并发档位 JSON）
   - `sgl-eval` 1000 题精度测试 + `python3 track2/accuracy_gate.py --baseline ... --candidate ...`（掉点 `< 1.0` 才放行，严防触碰 2 分扣 50% / 5 分清零红线！）
3. **红线 3（Dockerfile 镜像 Digest 锁死）**：Day 1 上机第一件事用 `track2/check_env_w7900d.sh` 记录官方基础镜像的精确 `REPO@sha256:...` digest，写入 `track2/Dockerfile.template` 并提前做一次完整 `docker build` 复现验证。

---

## 3. 方向一应用案例：视频穿帮检测智能体（`SpotGoof-Agent`）

为满足所有队伍必交方向一（85% 基本盘）的规则，同时给方向二的 SGLang 优化提供一个**高视觉 Token、多探员并发、强结构化输出**的真实高难业务验证案例，仓库内已完整实现开赛即用的 `SpotGoof-Agent`：

### 3.1 与方向二的深度联动设计
- **共享同一个优化后的 `Qwen4-35B Q4` SGLang 服务**：
  - 穿帮检测的 **Stage 1（全局建档）+ Stage 2（3 路全局帧专职探员）** 严格复用逐字节一致的 `[System + Standardized Keyframes]` 前缀，直接拉爆 SGLang **RadixAttention 多模态 KV Cache 命中率**；
  - Stage 2 的多时间窗 3×3 高密宫格图（Temporal Zoom）与 2× 局部高清裁剪（Spatial ROI Zoom）通过 `asyncio` 一次性并发扇出，直接打满 **Continuous Batching + 方向二调优后的 `fused_moe` 吞吐**；
  - Stage 1–3 全程开启 **XGrammar `json_schema` 约束解码**，零解析崩溃，同时受益于 **方向二 MTP 投机解码**（JSON 结构化固定字段极易被 MTP 高接受率命中，Decode 速度翻倍！）。
- **四阶架构简图**：
  `Stage 0 (FFmpeg CPU 镜头切分 & 帧差突变提名)` → `Stage 1 (全局巡检 & 跨镜头实体状态账本)` → `Stage 2 (A1/A2/A3 共享前缀探员 + B 时序加密宫格 + C 空间 2× ROI 放大)` → `Stage 3 (反事实对抗质检裁判去误报)` → `红框追踪 2× 放大镜视频 + 小红书 3:4 竖版报告卡`。
- **完整应用方案与数据集细节**：保留在 [Zero-to-sglang.md](../Zero-to-sglang.md) 中，包括四层穿帮定义（L1–L4）、开源 Bench 梯队（`ImplausiBench`、`VideoHallu`、`VF-Eval`、`Artifact-Bench`、`GeneVA`、`BrokenVideos`）、自建 `ViralGoof-Gold` 与小红书推广打法。

---

## 4. 赛前（无 W7900D）到赛中（W7900D）执行蓝图

### 4.1 赛前 3 周准备（`2026.12.19 – 2027.01.10`，本地 RTX 4070 8GB 环境）
虽然当前没有 AMD W7900D，但可以把**80% 的脏活累活和源码研读**全部前置做完，保证 `01.11` 领卡当天 1 小时内直接开跑优化：
- **方向二前置（最关键）**：
  - [ ] 拉取最新 SGLang 源码，精读 `python/sglang/srt/layers/moe/fused_moe_triton/`、`speculative/`（MTP / EAGLE）、`managers/scheduler.py`、`mem_cache/radix_cache.py` 与 `sgl-kernel` ROCm 编译脚本
  - [ ] 提前整理 `gfx1100` (Wave32) 与 `gfx942` (Wave64) 的硬件架构参数表（CU 数=96、LDS=64KB、Wave32、显存带宽 864GB/s）及待测 Triton Tile 搜索空间
  - [ ] 熟悉 `sglang.bench_serving` 参数与 `sgl-eval` 评测流程，把 `track2/` 下所有自动化脚本在本机演练跑通
- **方向一穿帮检测案例前置**：
  - [ ] 拉取轻量开源 Bench（`ImplausiBench` 300 条、`VideoHallu` 抽样、`GeneVA` 标注 JSON），整理并冻结自建 `ViralGoof-Gold`（精选 AI 短剧 + 《甄嬛传》等经典穿帮 30–50 条）
  - [ ] 用本地 `--mock` 或临时 OpenAI 兼容 API 调通 `SpotGoof-Agent` 的 4 套 Prompt 与小红书报告卡/红框视频视觉效果

### 4.2 线上正式赛 7 天逐日作战表（`2027.01.11 – 01.17`，独占 AMD W7900D）

| 日期 | 方向二主线（SGLang 推理优化，冲最佳推理优化奖） | 方向一案例线（`SpotGoof-Agent` 穿帮检测，保 85% 基本盘） | 当日必达交付物 |
|---|---|---|---|
| **Day 1 (01.11)** | 1. 领卡跑 `bash track2/check_env_w7900d.sh` 锁死基础镜像 `digest` 与自带 `Qwen4-35B Q4` 路径<br>2. 跑通官方原始基线 `bench_serving`（`C=1/8/16/32/64`）与 `sgl-eval` 1000 题，锁定 Baseline 成绩<br>3. 抓 PyTorch/ROCm Profiler 热点算子分布，完成 **Tier 1 调度/显存/HIPGraph 调优** | 1. 同步轻量评测子集（`ImplausiBench` / `GeneVA` 抽样 / `ViralGoof-Gold`，总盘 < 20GB）到比赛机<br>2. 用同一个 `Qwen4-35B Q4` SGLang 服务跑通 `SpotGoof-Agent` 单视频与离线 Web 质检台 | Baseline 性能+精度基准账本 + Tier 1 提速记录 |
| **Day 2 (01.12)** | 1. 攻克 **Tier 2：原生 MTP 投机解码**在 W7900D ROCm 上的开启与步长调优，过 `accuracy_gate.py`<br>2. 启动 **Tier 3：`track2/tune_moe_gfx1100.sh`** 针对 `Qwen4-35B Q4` 实际维度搜索 `gfx1100` 最优 Triton MoE Config | 1. 跑 `scripts/run_ablation.py` 拿到第一版 `Exp-0`（单模型）vs `Exp-3/4`（Agent）消融成绩<br>2. 根据 Top-20 Badcase 优化 Prompt 与 Stage 3 对抗裁判阈值 | Tier 2 MTP 加速比 + `gfx1100` MoE 调优 JSON + 初版穿帮消融表 |
| **Day 3 (01.13)** | 1. 将 `gfx1100` MoE Config + MTP + Tier 1 组合压测，跑全量 `sgl-eval` 1000 题验精度<br>2. 推进 **Tier 4**（Attention 后端对比 / `sgl-kernel` `gfx1100` 适配）<br>3. 整理已验证的 ROCm/`gfx1100` 优化或 Bug 修复，**向 SGLang 社区提交 PR/Issue** | 1. 实测“**未优化 SGLang vs 我们方向二自优 SGLang**”跑 `SpotGoof-Agent` 的端到端视频质检耗时对比！<br>2. **小红书首发穿帮实测笔记**收集真实互动数据 | 组合版 `bench_serving` + `sgl-eval` 达标报告 + SGLang PR/Issue 链接 |
| **Day 4 (01.14)** | 1. 冻结方向二最优优化分支，生成完整 `track2/compare_benchmarks.py` 演进对比表<br>2. 按官方基础镜像 `digest` 编写并实机 `docker build` 验证最终提交 `Dockerfile`，镜像内复测 `bench_serving` 与 `sgl-eval` | 1. 冻结 `Exp-0 ~ Exp-4` 全量消融数据与对比图<br>2. 打磨离线 Web 质检台，发布小红书第 2 篇（AI 短剧质检工具） | 冻结版方向二 Dockerfile + 全量双线实验数据 |
| **Day 5 (01.15)** | **24:00 前封版提交**：复核方向二 Dockerfile（含精确 `digest`、无替换权重）+ 压测/精度复现脚本 + PR/Issue 汇总 | 执行断网离线一键启动全检（`bash scripts/start_offline_all.sh`）+ 录制 3 分钟备份演示视频 | 全套可离线复现提交包 |
| **Day 6 (01.16)** | 配合官方离线验收复测方向二镜像与性能/精度指标 | 配合官方断网一键启动验收 `SpotGoof-Agent`；汇总小红书互动截图入 PPT | 验收通过 |
| **Day 7 (01.17)** | 线上终审路演答辩：**底层 SGLang W7900D 推理加速硬核拆解 + 穿帮检测端到端加速实机 Demo** | 同左 | 最终答辩 |

---

## 5. 断网离线验收与方向二提交 Checklist（`01.15` 封版必查）

### 方向二提交红线核对
- [ ] **模型与量化 100% 未改动**：镜像内依然使用官方自带 `Qwen4-35B Q4` 权重。
- [ ] **`Dockerfile` 基础镜像含精确 `digest`**：`FROM <amd-sglang-image>@sha256:<exact-digest>`，且已在干净环境重新 `docker build` 验证通过。
- [ ] **`sgl-eval` 1000 题精度守门通过**：`python3 track2/accuracy_gate.py` 输出 `PASS (SAFE)`（强烈建议掉点控制在 `< 1.0` 分，绝对不得超 `2.0` 分）。
- [ ] **`bench_serving` 复现稳定**：全并发档位（`C=1 / 8 / 16 / 32 / 64`）无 OOM、无挂起、JSON 原始日志与 Markdown 汇总表齐全。
- [ ] **SGLang 社区贡献材料**：PR / Issue 链接、最小复现脚本、修复前后 Profile 对比图已归档。

### 方向一（穿帮检测案例）离线验收核对
- [ ] 断网执行 `bash scripts/start_offline_all.sh` 可在 3 分钟内拉起自优 SGLang + 离线 Web 质检台。
- [ ] Web 质检台零外网 CDN 报错，预置至少 6 条本地离线样例（AI 短剧 + 经典影视穿帮 + 正常样本）。
- [ ] 同屏可展示“方向二优化版 SGLang 提速效果”与“单模型 `Exp-0` vs `SpotGoof-Agent` `Exp-4` 穿帮抓包对比”。

---

## 6. 终审路演 8 分钟讲稿大纲（突出方向二硬核 + 案例闭环）

1. **0:00 – 1:00（开场钩子）**：先抛核心结果——我们在单张 AMD W7900D (`gfx1100`) 上对镜像固定 `Qwen4-35B Q4` 做 SGLang 深度优化，实现 **吞吐提升 X%、TPOT 降低 Y%、`sgl-eval` 1000 题掉点仅 0.X（零精度损失）**，并直接赋能多模态视频穿帮检测 Agent 端到端提速 Z 倍！
2. **1:00 – 3:30（方向二硬核拆解：为什么能快这么多？）**：
   - 展示 W7900D (`gfx1100` Wave32) Profiler 热点解剖图；
   - 逐层展示优化收益瀑布图：Baseline → Tier 1 调度/HIPGraph → Tier 2 原生 MTP 投机解码 → Tier 3 `gfx1100` `fused_moe` Triton Config 专属调优 → Tier 4 算子/后端优化；
   - 亮出 `sgl-eval` 1000 题精度守门结果与 SGLang 社区 PR/Issue 贡献。
3. **3:30 – 5:30（方向一落地案例：`SpotGoof-Agent` 穿帮检测）**：
   - 展示视频穿帮检测如何成为检验 SGLang 推理引擎的绝佳多模态高并发负载（RadixAttention 多探员共享视觉前缀 + Continuous Batching 并发扇出 + XGrammar 结构化输出 + MTP 加速）；
   - 展示 `Exp-0 ~ Exp-4` 消融表，证明免微调 `Agent > 单模型`。
4. **5:30 – 7:30（离线实机 Demo + 小红书实战效果）**：
   - 现场演示离线 Web 质检台一键跑通《甄嬛传》/ AI 短剧穿帮检测，生成带 2× 放大镜红框追踪视频与 3:4 小红书报告卡，贴出真实社媒互动数据。
5. **7:30 – 8:00（总结与复现承诺）**：强调 100% 离线一键复现与标准 Dockerfile（含精确 digest）交付，收尾答谢。
