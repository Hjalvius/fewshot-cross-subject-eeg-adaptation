# Few-Shot Cross-Subject EEG Adaptation

**面向极少目标样本（`K = 0..20`）的跨被试/跨患者 EEG 自适应：准确率–校准权衡、多源 `OOF-CE` 专家剪枝与经验贝叶斯收缩原型**  
*Leak-free Few-Shot Cross-Subject EEG Adaptation: Accuracy–Calibration Trade-offs, Multi-Source OOF-CE Expert Pruning, and Empirical-Bayes Shrinkage Prototypes*

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/pytest-anti--leakage%20%26%20redaction-success.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 核心问题与一屏结论 | TL;DR

**中文**：新被试/新患者仅提供极少标注校准样本（每类 `K = 1..20` 试次或 4 秒窗口）时，复杂生成式增强（扩散、有界残差编辑）、显式分布对齐（`CORAL`、`MK-MMD`、`FiLM`）和动态路由器在严格等预算对照下**普遍失效**。真正决定成败的是**目标信息介入模型的位置**：
1. **源预训练 + 受控微调**跨 3 类独立队列稳定提升准确率，但暴露出**极少样本全微调过置信导致概率校准恶化**的权衡。
2. **独立多源专家池 + 校准集折外交叉熵（`OOF CE`）赋权/剪枝**在 `K = 1` 下跨 4 主干稳健超越单模型与随机筛选，同时以患者级置信区间与受损尾部确立了**无条件叠加生理先验引发负迁移**的边界。
3. **冻结多源特征 + 经验贝叶斯收缩原型（`K = 1–2`）→ 校准多源线性读出（`K = 10–20`）**在不改骨干的前提下打通 `K = 0..20` 全连续谱，解决纯目标原型的 `K = 1` 高方差塌缩并实现多个 `K` 下 **`9/9` 全员正收益**。

**English**: Under extreme target scarcity (`K = 0..20` labeled trials/windows per class), complex generators (flow diffusion, residual editing), explicit alignment (`CORAL`, `MK-MMD`, `FiLM`), and learned dynamic routers **fail to beat matched-budget baselines**. What actually works is *where* target calibration enters the pipeline:
1. **Controlled-step fine-tuning** consistently boosts Balanced Accuracy (BA) across 3 independent cohorts, while exposing a sharp **accuracy vs. probability-calibration (CE/Brier) trade-off**.
2. **Independent multi-source expert pools with calibration out-of-fold CE (`OOF CE`) weighting and top-1/4 pruning** beat single-model and random-pruning controls even at `K = 1` across 4 backbones—while patient-level tail audits refute unconditional 1:1 fusion of an unsupervised physiological prior.
3. **Frozen multi-source representations with Empirical-Bayes shrinkage prototypes (`K = 1–2`) transitioning to calibrated expert probes (`K = 10–20`)** bridge the full `K = 0..20` continuum without modifying backbones, fixing `K = 1` variance collapse and delivering **`9/9` unanimous subject gains** at `K = 2, 10, 20` vs. native uniform fusion.

---

## 三条已验证研究路径总表 | Three Verified Research Paths

| 路径 / Path | 核心机制 / Mechanism | 跨队列验证规模 / Verified Cohorts | 关键量化结果 / Key Quantitative Result |
|---|---|---|---|
| **路径一**<br>Path 1 | 源预训练 + 受控步数微调<br>*Pretrain + Controlled FT & Calibration Trade-off* | 自采 3 分类 MI（28 人 / 27 人确认集）<br>`BNCI2014001`（9 人 × 3 seeds，81/81 早停）<br>`CHSZ`（13–15 人）/ `NICU`（22–23 人）`FT20` | • 自采 27 人确认集：`48.72% → 53.91%–56.71%`（28 人全集 `K=10` `+8.17 pp`）<br>• `BNCI pooled8 DBConformer`：跨 K **`+4.74 pp`**（`7/9` 获益），但全微调过置信致 `CE: 1.609→1.889, Brier: 0.784→0.793`；仅调分类头获最优校准（**`CE=1.373, Brier=0.717`**）<br>• `CHSZ/NICU` 补足有效 epoch 后 `FT20` 达 **`87.75%–94.47%`** / **`66.54%–76.61%`** |
| **路径二**<br>Path 2 | 独立多源专家池 + `OOF CE` 选源与前 1/4 剪枝<br>*Multi-Source MoE, OOF-CE Pruning & Prior Boundary* | `CHSZ`（27 人）/ `NICU`（39 人）`K=1` × 2 seeds<br>4 主干：`EEGNet / DBConformer / EEGWaveNet / SlimSeiz`<br>13 维生理先验配对审计 + 实验 A/B | • 避开硬删源重训坍缩（实验 B：**`−11.28 ~ −14.90 pp`**）<br>• `DBConformer_SZ`：`CHSZ` `83.69%→86.49%`（前 1/4 **`87.59%`**，超 32 次随机均值 **`+4.21 pp`**）；`NICU` `69.08%→70.32%`（前 1/4 超随机 **`+2.02 pp`**）<br>• 1:1 生理先验边界：`CHSZ −0.75 pp`（尾部 `−8.14 pp`），`NICU +0.56 pp`（中位数 `0.00`，剔除前 3 后 `−0.41 pp`），CI 均跨零 |
| **路径三**<br>Path 3 | 冻结多源表征 + 目标/收缩原型无参读出<br>*Frozen Prototype & EB-Shrinkage Continuum (`K=0..20`)* | `BNCI2014001` 5-seed A–F 全量（9 人）<br>Table-S6 `DBConformer_S6` & `EEGNet`<br>`K = 0, 1, 2, 5, 10, 20` × 3 seeds（3,726 行） | • 5-seed `E` 组 `K=10`：**`59.56%`** vs 原头等权 `53.07%`（**`+6.49 pp`**, `8/9` 获益，最差尾部仅 `−0.31 pp`）<br>• Table-S6 `K=1` 收缩原型：单模型 **`+6.04 pp`**（`40.62% vs 34.59%`），较线性探针 **`+7.64 pp`** 且 **`CE −1.990`**；MoE **`+5.30 pp`**<br>• 机制切换律：`K=1–2` 收缩原型占优 → `K=10–20` 校准多源线性读出主导（**`51.18%→53.90%, CE=1.097`**） |

> **口径防重复声明 / Non-Double-Counting Note**：All summaries above are computed strictly from sanitized files under [`results/`](results/). `CHSZ` and `NICU` epilepsy results are **window-level** few-shot metrics (not event-level alarms/hour). `BNCI2014001` is reused across multiple controlled protocols and is **not** counted as independent cohort replications.

---

## 实验可视化 | Showcase Figures

All 4 figures (300 DPI) are generated reproducibly by [`scripts/generate_showcase_figures.py`](scripts/generate_showcase_figures.py) directly from [`results/`](results/).

### 1. 路径一：跨队列受控微调与“准确率–校准”权衡 / Path 1: Accuracy vs. Calibration Trade-off
![Path 1 Accuracy vs Calibration Trade-off](assets/fig1_path1_acc_vs_calibration.png)

### 2. 路径二：`K=1` `OOF-CE` 剪枝与无监督生理先验尾部异质性 / Path 2: OOF-CE Pruning & Prior Tail Heterogeneity
![Path 2 OOF-CE Pruning and Physiology Prior Tail](assets/fig2_path2_oof_ce_pruning_and_prior.png)

### 3. 路径三：Table-S6 `K = 0..20` 经验贝叶斯收缩原型连续谱与机制切换 / Path 3: Shrinkage Prototype Continuum
![Path 3 K=0..20 Shrinkage Prototype Continuum](assets/fig3_path3_kgrid_shrinkage_continuum.png)

### 4. 严格等预算证伪全景图 / Matched-Budget Falsification Landscape
![Matched-Budget Falsification Landscape](assets/fig4_falsified_hypotheses_landscape.png)

---

## 等预算负例证伪摘要 | Key Falsified Hypotheses (Matched-Budget A/B)

| 编号 / ID | 被检验假设 / Hypothesis Tested | 严格匹配对照 / Matched Control | 实测 ΔBA (pp) | 失败根因归因 / Root-Cause Diagnosis |
|---|---|---|---:|---|
| `F1` | 16 步 Heun 流扩散（240 组 Stage 2） | 重复真实样本（同 `600+600` 步） | `−1.12` | 四种对比约束下全部负收益（`−0.31 ~ −1.30 pp`） |
| `F2` | 28 人有界残差编辑器（1,232 行） | 同预算真实样本续训分类头 | `−0.04` | 去源/错源 112/112 预测完全一致；KKT Oracle 证优化达 `99.32%/99.47%` 上界，根因为**目标失配** |
| `F3` | Direct Latent Transport（27 人） | 潜空间高斯噪声参照（`48.95%`） | `−0.02` | 未超简单噪声；`Matched−Shuffled = −0.02 pp`，落后全微调 `6.20 pp` |
| `F4` | FiLM / `MK-MMD` / `LMMD`（1,456 组） | 无对齐源回放 `replay_ce` | `−0.88` | 全部对齐损失均负向（`−0.14 ~ −2.40 pp`），Holm `p > 0.05` |
| `F5` | 推理期 `CORAL` / `RMS`（540 组） | 不变换 `joint` 父模型（`50.15%`） | `−6.59` | `K=1` 下 4 条样本估计高维协方差方差过大，`DBConformer` `63.12%→39.27%` |
| `F6` | 预训前硬筛 Top-5 源从头重训 | 全 27 源预训练 + 微调 | `−13.32` | 样本骤减致表征坍缩，连事后 `Oracle-5` 亦仅 `39.18%–42.06%` |
| `F7` | 动态学习型 Router（`D` 组 / MLP） | 均匀专家融合 | `−5.24` | 有效专家数坍缩，权重与真实专家边际贡献秩相关仅 `0.064` |
| `F8` | `Ren` 元梯度重加权 | 源+目标混合回放（同目标标签） | `−0.04` | 相对纯源回放 `+1.34 pp`，但对齐目标标签访问后归零 |
| `F9` | 固定 1:1 叠加 13 维生理先验 | 纯 `OOF-CE` 加权 | `−0.75` | `CHSZ` 尾部受损 `−8.14 pp`；`NICU` 中位数 `0.00 pp`，CI 均跨零 |

完整数学定义、逐患者置信区间与失败归因见：
- 中文深度技术与消融报告：[`docs/METHODS_AND_RESULTS_CN.md`](docs/METHODS_AND_RESULTS_CN.md)
- 等预算证伪台账：[`docs/FALSIFIED_HYPOTHESES_LEDGER.md`](docs/FALSIFIED_HYPOTHESES_LEDGER.md)
- 字节实习简历 Bullet 与面试深挖 Q&A：[`docs/BYTEDANCE_RESUME_BULLETS.md`](docs/BYTEDANCE_RESUME_BULLETS.md)

---

## 核心代码与快速复现 | Quickstart & Architecture

```text
fewshot-cross-subject-eeg-adaptation/
├── configs/table_s6_loso.json           # IEEE JBHI Table-S6 DBConformer 精确超参表
├── results/                             # 脱敏实验汇总 JSON/CSV（支撑一键重绘全部图表）
├── assets/                              # 4 张 300 DPI 科研级对比图
├── scripts/generate_showcase_figures.py # 从 results/ 确定性重绘全部图
├── src/fewshot_eeg/
│   ├── s6_config.py                     # Table-S6 配置注册表、显式 patch 裁剪与注意力头修复适配器
│   ├── prototypes.py                    # L2 余弦原型、经验贝叶斯收缩原型与精确 LOO OOF
│   ├── moe_pruning.py                   # 支持集 OOF-CE 赋权、前 1/4 剪枝、逐试次熵加权与保守回退门控
│   └── metrics.py                       # BA / Macro-F1 / CE / Brier、被试级配对 Bootstrap CI 与尾部审计
├── tests/
│   ├── test_prototypes_and_moe.py       # 收缩边界、LOO 自排除、剪枝取整与数学恒等式单测
│   ├── test_leakage_and_tampering.py    # 查询集篡改不变性（比特级）与专家排列等变性防泄漏单测
│   ├── test_s6_config_and_metrics.py    # Table-S6 配置、适配器裁剪与指标/Bootstrap 单测
│   └── test_redaction_and_hygiene.py    # 自动化脱敏/凭证/路径/大文件扫描卫生门禁
└── docs/                                # 深度报告、证伪台账与简历材料
```

Run tests, lint, and figure regeneration (no private datasets required):

```bash
pip install -e ".[dev]"
pytest
ruff check .
python scripts/generate_showcase_figures.py
```

---

## 协议、伦理与脱敏声明 | Hygiene & License

- **No private data / weights**: This repository contains **zero** raw EEG recordings, subject identifiers, model checkpoints, host addresses, credentials, or local paths. Public benchmark names (`BNCI2014001`, `CHSZ`, `NICU`) refer to their published datasets; self-collected results are summarized solely as aggregate statistics.
- **Automated CI-style gate**: `tests/test_redaction_and_hygiene.py` enforces regex-based redaction and binary/size hygiene before every commit.
- **License**: Released under the [MIT License](LICENSE).
