# Zero-to-SGLang 黑客松：AMD W7900D 推理性能优化（方向二）× 视频穿帮检测案例（SpotGoof-Agent）

> **Datawhale × SGLang「Build on SGLang」线上黑客松项目**  
> **核心主攻方向二（推理优化冲奖）**：在单卡 **AMD Radeon PRO W7900D（48GB，RDNA3 `gfx1100`，ROCm）** 上，严格锁定镜像自带 **`Qwen4-35B Q4`**，通过五层无损优化路线冲击 `bench_serving` 极致吞吐/延迟与 `sgl-eval` 零掉点精度守门，并向 SGLang 社区贡献有效 Issue/PR。  
> **方向一应用落地案例（`SpotGoof-Agent`）**：复用同一套自优 SGLang 推理底座构建免微调视频穿帮检测智能体，以高视觉 Token、多探员并发、强 JSON Schema 业务负载验证端到端推理加速与实际用户价值。

---

## 双线协同总览

- **方向二（核心主攻 · 15% 加分 + 最佳推理优化奖）**：详见 **[docs/COMPETITION_PLAYBOOK.md](docs/COMPETITION_PLAYBOOK.md)** 与 `track2/` 工具链
  - 锁定镜像自带 `Qwen4-35B Q4`（不更换模型/量化），围绕 `gfx1100` (Wave32) 推进 **Tier 1 调度/显存/HIPGraph → Tier 2 原生 MTP 投机解码 → Tier 3 `fused_moe` Triton Config 专属调优 → Tier 4 Attention/Kernel 适配 → Tier 5 社区 PR/Issue**；
  - 每次优化强制经 `track2/bench_matrix.sh` 压测 + `track2/accuracy_gate.py` 精度守门（严防 `sgl-eval` 1000 题掉点触发 2 分扣 50% / 5 分清零红线）；
  - 提交严格基于 AMD 官方基础镜像精确 `digest` 的 `Dockerfile`（`track2/Dockerfile.template`）。
- **方向一（必交应用案例 · 85% 基本盘）**：`SpotGoof-Agent`（基于同一自优 SGLang 服务）

### 应用案例简介（SpotGoof-Agent）

随着 Sora、Kling、Vidu、通义万相等视频生成模型的爆发，AI 短剧与漫剧进入批量生产阶段，但**肢体畸变、物体穿模、反物理运动、切镜头换脸换装**等“穿帮”问题依然频发，创作者人工逐帧审片成本极高；与此同时，在《甄嬛传》等经典真人影视剧中，“显微镜找穿帮”也是极具传播力的大众娱乐话题。

本项目构建 **SpotGoof-Agent**——一套基于 **SGLang 高性能多模态推理引擎** 的**免微调（Zero-Shot）视频穿帮检测智能体**：
- **不微调模型权重**：直接复用开源多模态视觉基座（如 `DaisyRose-27B` / `Qwen4-35B-A3B` / `Qwen2.5-VL`），在多个开源视频异常与伪影 Benchmark 上验证 **Multi-Stage Agent 显著强于单模型直接推理**；
- **定位到秒与框**：不仅判断“有没有穿帮”，还能输出**精确起止时间戳 `[t_start, t_end]`、空间边界框 `BBox`、穿帮类别与可解释证据链**；
- **SGLang 极致加速**：在单张 **AMD Radeon PRO W7900D (48GB, ROCm)** 上深度利用 **RadixAttention 多模态前缀缓存**、**Continuous Batching 并发扇出** 与 **XGrammar 结构化解码**，让多步 Agent 兼具高精度与低延迟；
- **双场景落地**：面向创作者提供 **AI 短剧出片自动化质检台（QC）**，面向社交平台一键生成带**动态追踪红框 + 2x 局部放大镜 + 毒舌/专业双模式字幕**的《AI 穿帮鉴定报告》。

---

## 为什么需要 Agent？（单模型 vs. SpotGoof-Agent）

在免微调设定下，将整段视频均匀抽帧直接送入单个多模态大模型（Direct VLM）面临三大硬伤：

| 核心痛点 | 单模型直接推理（Direct VLM）局限 | SpotGoof-Agent 解决机制 |
|---|---|---|
| **帧率与分辨率死锁** | 稀疏均匀抽帧易漏掉持续 0.2s 的瞬时穿模/闪烁；压缩分辨率又看不清六指、远景现代物品等微小细节 | **时空自适应变焦**：先粗筛锁定可疑窗口，再做局部 `16–24 fps` 宫格加密抽帧 + 人脸/手部/交互区原图高清 ROI 裁剪 |
| **语言先验“强行圆谎”** | 面对反物理画面易顺着常规世界知识脑补正常（漏检高）；强行提示找茬又会把正常运动模糊全报成穿帮（误报高） | **专职探员分治 + 反事实对抗裁判**：拆分专项检查维度，并引入“辩护人视角”反问排除遮挡、透视与运镜模糊假阳性 |
| **跨镜头状态失忆** | 多镜头短剧中，镜头 1 与镜头 6 之间的耳环、手持物、服饰与站位对应关系在单次全局感知中极易丢失 | **跨镜头实体状态账本**：按分镜结构化记录角色妆造、配饰与核心道具，跨切点做并排拼图比对 |

---

## 系统架构与 SGLang 核心优化

```mermaid
flowchart TD
    V["输入视频 (AI生成视频 / AI短剧 / 真人影视片段)"] --> S0["Stage 0: 轻量视觉预处理 (镜头切分 / 光流闪烁提名 / 模糊帧过滤)"]
    S0 --> S1["Stage 1: 全局分镜巡检与跨镜头实体状态建档 (Global Scout)"]
    S1 --> P1["探员 A: 跨镜头连续性探员 (状态账本比对 + 前后镜头并排拼图)"]
    S1 --> P2["探员 B: 时序加密宫格探员 (可疑窗口 16-24fps 时空宫格图)"]
    S1 --> P3["探员 C: 空间高清放大探员 (手部 / 人脸 / 交互接触面 ROI 裁剪)"]
    P1 & P2 & P3 --> S3["Stage 3: 反事实对抗质检裁判 (剔除遮挡/透视/模糊误报并校准置信度)"]
    S3 --> OUT["输出结构化 JSON 质检报告 + 红框追踪放大视频 + 穿帮鉴定卡片"]
```

### SGLang 引擎深度赋能
1. **RadixAttention 多模态视觉前缀缓存复用**：同一批关键帧在「状态建档」「单帧解剖」「物理常识」等多角色检查间严格对齐前缀序列，视觉编码与视觉 Token KV Cache **一次计算、多探员共享命中**，显著降低首字延迟（TTFT）。
2. **Continuous Batching 异步并发扇出**：多时间窗、多镜头对与多 ROI 裁剪块并发提交至 SGLang 推理队列，充分压榨单卡 48GB 显存批处理吞吐。
3. **XGrammar / FSM 零开销结构化输出（`json_schema`）**：强制约束时间戳区间、归一化坐标框 `[x1, y1, x2, y2]`、穿帮枚举标签与置信度格式，100% 杜绝多跳解析崩溃并缩短冗余输出 Token。

---

## 穿帮场景分层体系（Adaptive Taxonomy）

项目采用**“核心高优必检 + 按数据自适应插拔”**的四层穿帮定义：

| 层级 | 穿帮类型 | 发生区间 | 典型场景举例 | 优先级 |
|---|---|---|---|---|
| **L1** | **单帧空间与常识合理性** | 单帧 | 六指/肢体扭曲、物体无支撑悬空、光影冲突、古装剧出现矿泉水瓶/插座电线、AI 背景伪文字乱码 | **高** |
| **L2** | **镜头内跨帧物理与运动连续性** | 镜头内跨帧 | 物体/肢体凭空出现或消失、刚体穿模软化、反重力运动、局部高频纹理闪烁 | **高** |
| **L3** | **跨镜头人物与道具一致性** | 跨镜头切换 | 切镜头后主角换脸换装、耳环/发饰忽有忽无、酒杯水量或手持物左右手突变、替身穿帮 | **高** |
| **L4** | **音画与口型同步** | 跨帧多模态 | 角色台词语音与口型开合错位（可选扩展插件） | 低 |

---

## 评测基准与数据规划

结合**免微调零样本复现**与**精细时空定位**双重目标，构建四级评测矩阵：

1. **第一梯队（原生零样本 MLLM 基线复现）**
   - **VideoHallu (2025)**：3,000+ 合成视频物理规律、常识推理与跨帧一致性异常问答；
   - **VF-Eval (2025)**：AIGC 视频错误感知（Error Awareness）与错误类型识别（Error Type Detection）；
   - **Artifact-Bench (2025)**：覆盖**写实、动漫、CG**三域的细粒度伪影识别（高度契合 AI 漫剧）；
   - **ImplausiBench (2025)**：300 段实拍合理 vs. 反物理穿帮成对视频（用于敏捷开发与误报率校准）。
2. **第二梯队（时空区间与坐标框定位评测）**
   - **GeneVA (WACV)**：带逐帧伪影 BBox、6 大类时空伪影标签与文本解释的大规模生成视频集；
   - **BrokenVideos**：覆盖 12 种主流国内外生成模型（Luma / Kling / 通义 / 清影 / Vidu / OpenSora 等）的损坏区域标注集（掩膜转外接框用于免微调定位评测）。
3. **第三梯队（实拍反常识与转场补充）**
   - **FunQA**（实拍反直觉瞬间时间戳定位）& **VidHalluc (CVPR 2025)**（动作/时序/场景转场幻觉评测）。
4. **自建实战特色集（`ViralGoof-Gold`）**
   - 精选 50–80 条高中差质量 **爆款 AI 短剧/漫剧** 与 **《甄嬛传》等国民影视经典穿帮片段**，人工双盲精标 `[起止秒数, 穿帮层级, 关键帧 BBox, 人类解说词]`，填补跨镜头影视穿帮公开评测空白。

---

## 仓库目录结构

```text
zero_to_SGLang_competition/
├── README.md                              # 项目主页说明
├── Zero-to-sglang.md                      # 赛事调研、数据集详情、架构设计与传播规划原始主文档
├── docs/
│   └── COMPETITION_PLAYBOOK.md            # ★ 方向二主攻实战总方案、五层优化路线、逐日作战表与路演大纲
├── track2/                                # ★ 方向二（AMD W7900D / Qwen4-35B Q4）推理优化工具链
│   ├── check_env_w7900d.sh                # Day 1 一分钟环境体检（gfx1100 / 镜像 digest / 自带权重定位）
│   ├── bench_matrix.sh                    # sglang.bench_serving 多并发标准压测矩阵（C=1/8/16/32）
│   ├── accuracy_gate.py                   # sgl-eval 1000 题防掉点自动守门（严防 2 分/5 分扣分红线）
│   ├── compare_benchmarks.py              # 自动汇总各优化版本吞吐加速比、延迟降幅与精度 Markdown 表
│   ├── tune_moe_gfx1100.sh                # RDNA3 gfx1100 (Wave32) Triton fused_moe 无损调优脚本
│   └── Dockerfile.template                # 含官方基础镜像精确 digest 规范的方向二提交 Dockerfile 模板
├── configs/
│   ├── model_sglang_w7900d.yaml           # 比赛 AMD W7900D (48GB, ROCm) 离线 SGLang 配置
│   ├── model_local_dev.yaml               # 赛前本地 8GB / 临时 API / Mock 联调配置
│   └── taxonomy.yaml                      # L1–L4 自适应穿帮定义体系与开源 Bench 类别映射
├── spotgoof/                              # ★ 开赛即用 SpotGoof-Agent 核心工程包
│   ├── config.py                          # 配置加载与 Exp-0~Exp-4 消融预设管理
│   ├── schemas.py                         # 统一数据契约与 SGLang XGrammar JSON Schema
│   ├── prompts.py                         # Exp-0 Baseline 与 Stage 1–3 全套 Prompt 模板
│   ├── stage0_preprocess.py               # Stage 0 CPU 视觉先验（FFmpeg 镜头切分/帧差异常/宫格/ROI 裁剪）
│   ├── sglang_client.py                   # 异步 OpenAI 兼容客户端（RadixAttention 前缀对齐 + 并发 + Mock）
│   ├── pipeline.py                        # Exp-0 ~ Exp-4 可插拔流水线与单视频 CLI
│   ├── evaluator.py                       # 统一离线评测引擎（Acc/F1/FPR/tIoU/Box IoU/CacheHit + Markdown 表）
│   ├── visualizer.py                      # 动态红框追踪 + 2× 放大镜视频合成 & 小红书 3:4 竖版报告卡
│   └── app_demo.py                        # 零外网依赖离线 Web 穿帮质检台（支持单模型 vs Agent 对比）
├── scripts/
│   ├── start_sglang_w7900d.sh             # AMD W7900D (ROCm) 离线 SGLang 一键启动脚本
│   ├── start_offline_all.sh               # 1.16/1.17 断网评审一键启动（SGLang + 离线 Web 质检台）
│   ├── run_ablation.py                    # 一键运行 Exp-0 ~ Exp-4 消融实验并导出对比表
│   ├── convert_brokenvideos_masks.py      # BrokenVideos .npy 掩膜离线转轻量 JSON 外接框（省 300+GB）
│   └── prepare_geneva_subset.py           # GeneVA 按 6 类分层抽样与统一 Schema 转换脚本
├── datasets/
│   └── mini_gold_sample.json              # 本地示例视频联调真值模板
├── requirements.txt                       # 可选增强依赖清单（核心链路仅需 Python 3.10+ / PyYAML / FFmpeg）
└── 图片和附件/                             # GeneVA 下载脚本 + 12 个本地示例 .mp4 样片
```

---

## 快速上手（赛前联调 & 赛时 W7900D 开箱即用）

### 1. 赛前零大卡快速联调（本机 Mock 干跑）
```bash
# 单视频全链路（Stage 0-3 + 生成红框追踪 2x 放大视频 + 小红书 3:4 报告卡）
python3 -m spotgoof.pipeline \
  --video "图片和附件/Easyanimatev4_00013.mp4" \
  --exp exp4_sglang_opt --mock --visualize

# 运行 Exp-0 ~ Exp-4 五组消融实验并导出 Markdown 对比表
python3 scripts/run_ablation.py --dataset datasets/mini_gold_sample.json --mock

# 启动零外网依赖离线 Web 质检台（浏览器打开 http://127.0.0.1:7860）
DEMO_MOCK=1 bash scripts/start_offline_all.sh
```

### 2. 比赛机 AMD W7900D (48GB, ROCm) 方向二优化与案例验证流程
```bash
# Step 1 (Day 1 上机): 1 分钟环境体检，锁定基础镜像 digest 与自带 Qwen4-35B Q4 路径
bash track2/check_env_w7900d.sh

# Step 2 (方向二基线 vs 优化): 启动 SGLang（OPT_PROFILE 可切换 baseline / tier1 / tier2_mtp / full_opt）
OPT_PROFILE=baseline MODEL_PATH=/workspace/models/Qwen4-35B-Q4 bash scripts/start_sglang_w7900d.sh
TAG=baseline MODEL_PATH=/workspace/models/Qwen4-35B-Q4 bash track2/bench_matrix.sh

# Step 3 (方向二 Tier 3 无损算子调优): 搜索 gfx1100 专属 fused_moe Triton 配置
MODEL_PATH=/workspace/models/Qwen4-35B-Q4 bash track2/tune_moe_gfx1100.sh

# Step 4 (精度守门 & 演进汇总表): 严防 sgl-eval 1000 题掉点超红线
python3 track2/accuracy_gate.py --baseline 76.4 --candidate 76.2 --tag full_opt \
  --out outputs/track2/bench/full_opt/accuracy_gate.json
python3 track2/compare_benchmarks.py --bench-root outputs/track2/bench

# Step 5 (方向一穿帮检测案例离线一键验收): 复用同一自优 Qwen4-35B Q4 SGLang 服务
OPT_PROFILE=full_opt MODEL_PATH=/workspace/models/Qwen4-35B-Q4 bash scripts/start_offline_all.sh
```

> 完整的比赛战略、算力显存预算、逐日作战表（赛前 3 周 + 线上 7 天）、断网验收 Checklist 与 8 分钟路演大纲，请直接查阅 **[docs/COMPETITION_PLAYBOOK.md](docs/COMPETITION_PLAYBOOK.md)** 与 **[Zero-to-sglang.md](Zero-to-sglang.md)**。

---

## 开发路线图（Roadmap）

- [x] **Phase 1**：赛事算力/规则对齐、开源穿帮 Benchmark 调研与本地样片归档（[Zero-to-sglang.md](Zero-to-sglang.md)）
- [ ] **Phase 2**：第一梯队开源 Bench 子集拉取与单模型 Zero-Shot Baseline 复现
- [ ] **Phase 3**：自建 `ViralGoof-Gold`（AI 短剧 + 经典影视穿帮）精标集冻结
- [ ] **Phase 4**：基于 SGLang 的 `SpotGoof-Agent` 四阶流水线实现与消融实验对比
- [ ] **Phase 5**：AMD Radeon PRO W7900D (ROCm) 离线一键启动适配、可视化 Web 质检台与小红书实测推广（`2027.01.11 – 01.15`）

---

## 参考链接

- [Datawhale `zero-to-sglang` 开源教程](https://datawhalechina.github.io/zero-to-sglang/)
- [Build on SGLang 黑客松赛事规则](https://datawhalechina.github.io/zero-to-sglang/ch/hackathon/rules)
- [Build on SGLang 算力说明](https://datawhalechina.github.io/zero-to-sglang/ch/hackathon/compute)
