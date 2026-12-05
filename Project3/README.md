# Project 3 · 一维热方程基线与无粘 Burgers 有限体积扩展（第三版）

本仓库严格按照《Project 3 代码实现与实验设计任务清单》实现并验证一维齐次 Dirichlet 热方程（FTCS / BE / CN，实验 H1–H4）及一维无粘 Burgers 方程有限体积法（Godunov / 固定全局波速 GLF，实验 B1–B5），并附带扩展验证（H5 有限网格阈值、B6 双向 Riemann 与熵反例、Thomas/LAPACK 双后端对照）。

---

## 1. 标准目录结构

```text
Project3/
├── project3/                   # 统一 CLI 包入口（支持 `python -m project3 all`）
├── src/                        # 核心代码（求解器与参考解严格隔离）
│   ├── heat.py                 # 纯热方程求解器（apply_D、FTCS/BE/CN、单次分解复用、安全熔断；零导入参考解）
│   ├── burgers.py              # 纯 Burgers 有限体积求解器（网格、周期/ghost 边界、Godunov/GLF、守恒更新、RK4 参考、非守恒对照；零导入参考解）
│   ├── references.py           # 独立解析/半离散参考解模块（热方程正弦解、Burgers S/J/R 精确单元平均与自检）
│   ├── diagnostics.py          # 全套诊断（L1/L2h/Linf、三对角后向残差 rho、模态投影与舍入停用比值、质量/TV/Kruzhkov 熵/激波厚度）
│   ├── timing.py               # 统一公平计时框架（单线程强制、预热、>=7 轮交错、单批 >=0.1s、中位数/IQR）
│   ├── tridiagonal.py          # 自研 O(n) 对称正定三对角 Thomas (LDL^T) 分解与复用
│   ├── heat_experiments.py     # H1–H4 实验脚本
│   ├── burgers_experiments.py  # B1–B5 实验脚本
│   ├── figures.py              # 仅从落盘 CSV 渲染图像
│   ├── verification.py         # 无求解器导入的独立数值验收（生成 acceptance.csv）
│   ├── evidence_audit.py       # 无求解器导入的原始数据复算审计（覆核 H4 与 B3–B5，生成 raw_audit.csv）
│   ├── compare_runs.py         # 跨机器/跨环境复现对比工具
│   └── ...                     # 扩展研究与演示脚本（extensions.py, demo.py, course_crosscheck.py）
├── configs/
│   ├── heat.json               # 锁定配置：H1, H2a, H2b, H3a, H3b, H4
│   └── burgers.json            # 锁定配置：S/J/R 算例及 B1, B2, B3, B4, B5
├── tests/                      # 强制单元测试与隔离门禁（pytest 全绿后才允许跑实验）
├── results/                    # 随包发布的完整原始 CSV、图形、日志、SHA-256 清单与速览 HTML
├── qa/                         # 篡改注入挑战测试与 AI 复核记录
├── pyproject.toml
├── requirements.txt
└── run.py                      # 兼容入口（转发至 `python -m project3`）
```

---

## 2. 自研与调库边界声明（Brief 硬要求）

| 部件 | 实现方式 | 详细说明（库名 / 例程 / 参数 / 容差与误差量级证明） |
|---|---|---|
| 空间离散算子、通量函数、边界处理、守恒步进、参考解与诊断 | **100% 自研** | `src/heat.py`、`src/burgers.py`、`src/references.py`、`src/diagnostics.py`、`src/timing.py`、`src/tridiagonal.py` 全部基于 NumPy `float64` 原生数组运算自研实现，主求解器严禁导入 `references.py`（由 `tests/test_isolation_and_governance.py` 静态 AST 强制校验）。 |
| 隐式三对角线性求解（可选自研后端） | **自研 Thomas ($LDL^\top$)** | `src/tridiagonal.py`（`backend="thomas"`）：直接分解对称正定三对角矩阵并在时间循环中复用，无迭代容差；48 组制造系统最大相对后向残差 $\rho \le 10^{-15}$。 |
| 隐式三对角线性求解（主计时后端） | **SciPy LAPACK 直接求解** | `src/heat.py::factor_tridiagonal`（`backend="lapack"`）：<br>• 库与例程：`scipy.linalg.lapack.dpttrf`（单次 $LDL^\top$ 分解）与 `scipy.linalg.lapack.dpttrs`（循环内复用回代）；<br>• 参数：主对角 `d = np.full(size, 1 + 2*c, float64)`，次对角 `e = np.full(size - 1, -c, float64)`，右端项 `rhs[:, None]`；<br>• 容差与误差隔离证明：该例程为直接求解器（无迭代停止容差）；实测相对后向残差 $\rho = \|AU - b\|_\infty / (\|A\|_\infty\|U\|_\infty + \|b\|_\infty) \lesssim 10^{-15} \le 10^{-12}$，且与自研 Thomas 后端全轨迹最大差 $< 10^{-14}$，比热方程 PDE 离散误差（$10^{-5}\text{–}10^{-3}$）低至少 10 个量级。 |

---

## 3. 依赖版本与洁净环境安装

已验证依赖版本（见 `requirements.txt`）：
- Python `>= 3.11`（已验证 `3.14.6` / `3.14.x`，64-bit）
- `numpy==2.5.5`
- `scipy==1.18.1`
- `matplotlib==3.11.2`
- `pytest==9.2.0`

### macOS / Linux（bash / zsh）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m project3 all --out reproduced
python -m project3 compare results reproduced
```

### Windows（PowerShell）

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m project3 all --out reproduced
python -m project3 compare results reproduced
```

---

## 4. 统一 CLI 命令与预期输出

支持一键全量运行或分模块运行（每次运行均先执行 `pytest tests/` 作为强制前置门禁）：

```bash
python -m project3 all --out reproduced         # 全量运行：pytest -> H1-H4 -> B1-B5 -> H5/B6 -> 绘图 -> 验收 -> 审计 -> 摘要
python -m project3 test --out run_test          # 仅执行全部单元测试并留存日志
python -m project3 heat --out run_heat          # 仅执行热方程 H1-H4 与绘图
python -m project3 burgers --out run_burgers    # 仅执行 Burgers B1-B5 与绘图
python -m project3 extensions --out run_ext     # 仅执行 Thomas 对照与 H5/B6 扩展
python -m project3 compare results reproduced   # 核对两次完整复现的所有非计时数值字段
```

### 预期输出目录（以 `--out reproduced` 为例）
- `environment.json`：硬件、Python/NumPy/SciPy/Matplotlib/pytest 版本、`float64`、单线程环境变量及源码/配置联合 SHA-256；
- `tests.txt`：完整 `pytest` 单元测试日志；
- `data/*.csv`：H1–H4、B1–B5 与扩展实验原始 CSV 数据表（包含 `heat_h3a.csv` 舍入停用标记、`b2_rk4_reference.csv` 独立 RK4 标记、`heat_h4_batches.csv` / `b5_batches.csv` 原始批计时）；
- `figures/*.png`：10 张完全由落盘 CSV 渲染的图表；
- `acceptance.csv` & `supplement_acceptance.csv`：全部基线与扩展数值验收记录；
- `raw_audit.csv`：不导入求解器独立重算的 H4、B3、B4、B5 原始证据审计记录；
- `manifest.csv`：全部产出文件大小与 SHA-256 清单；
- `结果速览.html`：便携式中文汇总报告。
