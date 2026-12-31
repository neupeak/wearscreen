# `wearscreen` — 面向长期智能手表数据的个人内关联筛查工具包

[![CI](https://github.com/neupeak/wearscreen/actions/workflows/ci.yml/badge.svg)](https://github.com/neupeak/wearscreen/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24893357.svg)](https://doi.org/10.5281/zenodo.24893357)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

[English](README.md) | **简体中文**

`wearscreen` 是一个轻量级、仅依赖 NumPy / SciPy 的开源 Python 工具包，配套论文：

> **Separating signal from artifact in intensive longitudinal wearable data: a simulation benchmark and empirical validation of the wearscreen screening framework**（使用 wearscreen 分离纵向消费级可穿戴数据中的信号与伪影：模拟与验证研究）  
> 吴霆鑫（Tingxin Wu），肖铁峰（Tiefeng Xiao），祝忠群（Zhongqun Zhu）

直接拿智能手表的每日原始指标两两算相关性，在真实长期记录中会产生极高的假阳性率（50%–80%），罪魁祸首包括季节与体能慢漂移、更换手表/系统升级跳变、多重检验通胀、静止触发式传感器的机会式采样，以及指标定义本身的重合。`wearscreen` 实现了一套快速的**六步个人内筛查流水线**（与论文 **Figure 1E** 严格 1:1 对应）：

1. **滑动个人基线（`rolling_zscore` + `monthly_shift_screen`）**——将每天的数值相对本人前 30 个日历天换算为个人内 z 分数，吸收季节漂移与换表断层；同时配套月度中位数绝对偏差（MAD）偏移检测，避免漏掉真实的数月级生理改善。
2. **秩偏相关与混杂控制（`rank_partial_corr`）**——对秩变换后的配对序列扣除星期几作息、当日步数（`steps`），并在检验次日滞后（$X_d \to Y_{d+1}$）时额外控制结果指标的当日基线（$Y_d$）。
3. **保留自相关的显著性检验（`circular_shift_p` / `phase_surrogate_p`）**——通过 $O(n \log n)$ 快速傅里叶变换（FFT）循环平移或相位随机化傅里叶替代序列计算双侧 *p* 值，在打断日期对应的同时完整保留各自的时间序列自相关结构。
4. **多重检验控制（`benjamini_hochberg`）**——在全部候选配对与滞后上统一实施 Benjamini–Hochberg 误发现率控制（$q = 0.05$，可选更严苛的 Benjamini–Yekutieli 任意依赖校正）。
5. **效应量与时间稳定性把关**——要求偏相关 $|\rho| \ge 0.10$，且在有效重叠天的前半段与后半段方向一致、幅度均不低于 $|\rho| \ge 0.05$。
6. **机制分类过滤与机会式采样审计（`presets` + `audit_reading_context`）**——利用设备规则字典区分同领域联动、算法定义重合、日常场景共现与真正待解释的跨领域候选信号；并对静止触发型传感器（如 Apple Watch HRV）开展按天整群自助法与逻辑回归审计，核查前 5 分钟与完整前 60 分钟步数的混杂衰减。

在普通笔记本单核 CPU（Apple Silicon / Python / NumPy）上，`wearscreen` 每项检验仅需 **~0.3–0.7 毫秒**，跑完 19 项指标约 500 项精确 FFT 循环平移检验仅需 **126 毫秒**（1 年记录，峰值内存 0.43 MB）至 **362 毫秒**（7.5 年记录，峰值内存 1.73 MB）。

---

## 安装

```bash
pip install -e .
# 或直接从 GitHub 安装：
pip install git+https://github.com/neupeak/wearscreen.git
```

核心包仅依赖 `numpy>=1.24` 和 `scipy>=1.10`（无需强制安装 `pandas`，若环境中已安装 `pandas` / `polars` 亦可通过 `screen_dataframe` 直接传入）。

---

## 10 秒快速验证（零个人数据）

以下命令全部仅使用内置合成智能手表数据，不含任何个人隐私信息，克隆仓库即可一键复核：

```bash
# 一键验证：全部单元测试 + 漂移零假设误报校准 + 单核耗时与峰值内存基准
wearscreen verify

# 如未 pip 安装，也可直接运行：
python3 -m wearscreen verify
```

也可以分项体验：

```bash
wearscreen demo                                                        # 5 秒合成数据演示（原始相关误报 vs wearscreen + 月度偏移）
wearscreen run examples/sample_daily_watch.csv --preset apple_watch    # 筛查自带的 4 年合成 CSV（自动补齐缺失日历日）
python3 examples/benchmark_latency.py                                  # 单核 FFT 耗时与内存基准
python3 -m unittest discover -s tests -v                               # 运行全部 14 项单元测试
```

---

## 筛查你自己的每日汇总 CSV（命令行）

任何包含 `YYYY-MM-DD` 日期列和若干数值指标列的每日汇总 CSV 均可直接筛查。漏戴产生的日期断档会**自动填补为 `NaN`**，确保 30 天滑动基线始终严格对齐前 30 个真实日历天：

```bash
wearscreen run path/to/daily_metrics.csv \
  --date-col date \
  --preset apple_watch \
  --out report.json \
  --csv-out survivors.csv
```

内置设备预设：`apple_watch`、`fitbit_pmdata`（若分析通用表格可省略 `--preset`）。

---

## Python API 速查

### 1. 直接筛查 CSV 或 DataFrame
```python
from wearscreen import format_summary, screen_csv, screen_dataframe

res = screen_csv("examples/sample_daily_watch.csv", preset="apple_watch")
print(format_summary(res))

# 同样支持任意 pandas / polars DataFrame（无需额外依赖）：
# res = screen_dataframe(df, date_col="date", preset="apple_watch")
```

### 2. 多人短周期队列合并筛查（如 PMData Fitbit 队列）
```python
from wearscreen import get_preset, screen_pooled

preset = get_preset("fitbit_pmdata")
pooled = screen_pooled(
    records=[(raw_p1, weekdays_p1), (raw_p2, weekdays_p2), ...],
    metric_names=metric_names,
    families=preset["families"],
    definitional_rules=preset["definitional_rules"],
    contextual_rules=preset["contextual_rules"],
    min_days=40,
    min_participants=5,
)
```

### 3. 配套月度长程生理偏移检测
```python
from wearscreen import monthly_shift_screen

events = monthly_shift_screen(dates, daily_rhr_values)
# 连续 >= 3 个月触发稳健 z 偏移阈值可作为持续生理变化信号
```

### 4. 第 6 步：单次读数级机会式采样上下文审计（对应论文 Figure 5）
```python
from wearscreen import audit_reading_context

audit = audit_reading_context(
    day_ids=reading_dates,
    is_low=sdnn_z_below_minus_0_5,
    exposure=prior_60min_noise_dba,
    prior_activity_short=prior_5min_steps,
    prior_activity_full=prior_60min_steps,
    time_of_day=hour_bin,
    exposure_unit=10.0,
)
print(audit["logistic_models"]["plus_short_activity"]["share_of_log_or_removed"])
print(audit["logistic_models"]["plus_full_activity"]["share_of_log_or_removed"])
```

---

## 复现论文分析

仓库 `code/` 目录下保留了与论文严格对应的固定随机种子复现脚本：

| 研究支柱 | 对应脚本 | 输入数据与耗时 | 产出图表 |
| :--- | :--- | :--- | :--- |
| **1. 工具包自验与耗时基准** | `tests/`、`examples/` | 零个人数据（约 5 秒） | 单元测试、合成演示、单核耗时与内存 |
| **2. 核心与扩展模拟（ADEMP）** | `code/simulation.py`、`simulation_benchmark.py`、`simulation_extensions.py`、`sensitivity_checks.py` | 零个人数据（约 5 分钟） | **Fig. 1**、**Fig. 2**、**Tables 1–2**、Additional file 1 Section 1（**Fig. S1**） |
| **2b. REML 混合效应模型验证（可选）** | `code/lmm_reml_validation.py`（需 `statsmodels>=0.14`） | 零个人数据（约 2.5 分钟） | 在完全相同的模拟队列上用 REML 重拟合扩展 1B 混合模型对照（Additional file 1 **Table S5b**） |
| **3. 双公开 Fitbit 队列验证（N=87）** | `code/pmdata_replication.py`、`lifesnaps_replication.py` | 公开数据集 PMData（`https://osf.io/vx4bk`）与 LifeSnaps（`10.5281/zenodo.7229547`，共约 11 秒） | **Fig. 3**、**Table 3**、Additional file 1 Section 2 与 **Fig. S6** |
| **4. 7.5 年 Apple Watch 开发记录** | `code/extract.py`、`analysis.py`、`sensitivity_checks.py`、`fig_manuscript.py`、`figures.py`、`tables.py` | 本地 Apple Health `export.xml` + Open-Meteo ERA5（约 90 秒；原始个人数据不对外分发） | **Figs. 4–5**、**Tables 4–5**、Additional file 1 Sections 3–4（**Figs. S2–S5**、**Tables S9–S12**） |

---

## 引用方式

如在研究中使用了 `wearscreen`，请引用配套论文及软件存档版本（详见 [`CITATION.cff`](CITATION.cff)）：

> Wu, T., Xiao, T., Chen, H., Zhu, Z. & Zhang, H. Separating signal from artifact in intensive longitudinal wearable data: a simulation benchmark and empirical validation of the wearscreen screening framework. Manuscript submitted (2026).

## 开源许可

MIT 许可协议（详见 [`LICENSE`](LICENSE)）。
