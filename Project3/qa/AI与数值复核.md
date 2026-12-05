# AI 辅助与数值复核记录

本包依据《Project 3 代码实现与实验设计任务清单》与课程材料完成结构化重构与独立验证，以下记录对应实际执行的核验项目与证据入口：

| 检查的说法 | AI 参与和可能错误 | 独立检查及实测 | 结论和证据 |
|---|---|---|---|
| 主求解器未混入解析参考函数，且热方程三法满足边界与终点要求。 | 重构模块拆分时容易残留跨模块导入或错误端点索引。 | `tests/test_isolation_and_governance.py` 通过 AST 静态检查确认 `src/heat.py` 与 `src/burgers.py` 零导入 `references`；`tests/test_heat.py` 核验 $N=2$ 手算值、$N=4$ 稠密矩阵与双后端（LAPACK/Thomas）后向残差 $\le 10^{-12}$。 | 严格通过隔离门禁与 4 项热方程强制单测。见 `tests/test_isolation_and_governance.py`、`tests/test_heat.py`。 |
| 调大扩散数后，FTCS 最低频衰减而最高频交替爆炸；CN 高频交替衰减；BE 高频落入舍入噪声后停用相邻振幅比。 | 若高频模态衰减至机器精度仍继续算 $a_n / a_{n-1}$，会得到受舍入噪声污染的伪放大因子。 | `src/diagnostics.py` 实现 `modal_step_ratio(..., floor=1e-12)`，在 `heat_h3a.csv` 显式标记 `roundoff_disabled` 并将比值置为 `NaN`；`verification.py` 自动核验 BE `r=5, m=63` 正确触发停用且一步实测增益与理论差 $\le 10^{-10}$。 | 接受该结论；所有 H3a/H3b 判据均由 `results/acceptance.csv` 独立核验。 |
| 1→0 阶跃按速度 0.5 运动，两种单调守恒通量满足质量预算与 Kruzhkov 离散熵不等式，非守恒负对照冻结在原点。 | 共享通量、鬼单元边界或熵通量符号出错会导致质量漂移或非物理稀疏激波。 | `tests/test_burgers.py` 核验 B1 全部手算分支与一步邻格值；`evidence_audit.py` 不导入求解器，独立从原始 CSV 重算 H4 计时、B3 激波速度、B4 质量预算与 B5 计时中位数/IQR。 | 全部 79+ 项基线检查与 H4/B3–B5 原始数据审计通过。见 `results/acceptance.csv`、`results/raw_audit.csv`。 |
