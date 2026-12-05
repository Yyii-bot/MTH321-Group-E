"""Build a portable Chinese HTML summary report from a completed numerical run."""
import base64
import csv
import html
import json

from verification import read


def table(headers, records):
    head = "".join(f"<th>{html.escape(str(x))}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in row) + "</tr>" for row in records)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def fmt(row, key):
    return f"{float(row[key]):.5g}"


def write_summary(output):
    data = output / "data"
    env = json.loads((output / "environment.json").read_text(encoding="utf-8"))

    def picture(name, caption):
        raw = (output / "figures" / name).read_bytes()
        encoded = base64.b64encode(raw).decode("ascii")
        return f'<figure><img alt="{caption}" src="data:image/png;base64,{encoded}"><figcaption>{caption}</figcaption></figure>'

    with (output / "acceptance.csv").open(encoding="utf-8-sig") as file:
        count = sum(1 for _ in csv.DictReader(file))
    test_log = (output / "tests.txt").read_text(encoding="utf-8").strip().splitlines()[-1]
    with (output / "raw_audit.csv").open(encoding="utf-8-sig") as f:
        audits_count = sum(1 for _ in csv.DictReader(f))
    with (output / "supplement_acceptance.csv").open(encoding="utf-8-sig") as f:
        extended = sum(1 for _ in csv.DictReader(f))

    body = [
        f"""<header><small>PROJECT 3　/　ALGORITHM IMPLEMENTATION</small>
    <h1>一维热方程与无粘 Burgers 方程</h1>
    <p>第三版 · 符合代码实现与实验设计任务清单的完整复现</p></header>
    <p>本轮单元测试记录为 <b>{html.escape(test_log)}</b>。基线与扩展通过 {count} 和 {extended} 项数值验收，
    原始数据另通过 {audits_count} 项交叉复算（含 H4 与 B3–B5）。一键重算命令：<code>python -m project3 all</code>。</p>"""
    ]

    thresholds = read(data, "heat_threshold")
    systems = read(data, "linear_manufactured")
    trajectories = read(data, "linear_trajectories")
    maximum_residual = max(float(r["backward_error"]) for r in systems)
    backend_gap = max(float(r["backend_linf"]) for r in trajectories)
    body += [
        "<h2>三对角求解与有限网格临界值</h2>",
        f"<p>自研对称三对角求解器（<code>src/tridiagonal.py</code>）将隐式矩阵分解为 LDLᵀ 并复用；"
        f"{len(systems)} 组已知解系统的最大相对后向残差为 {maximum_residual:.3g}。"
        f"BE 与 CN 的 {len(trajectories)} 个轨迹采样点与 LAPACK <code>dpttrf/dpttrs</code> 最大差为 {backend_gap:.3g}。</p>",
        table(
            ("区间数 N", "二分实测稳定界", "全矩阵谱界", "实测保正界"),
            [(r["N"], fmt(r, "r_modal_measured"), fmt(r, "r_spectral_matrix"), fmt(r, "r_positivity_measured")) for r in thresholds],
        ),
    ]

    wave_rows = []
    for case in ("shock_left", "shock_right", "shock_stationary", "fan_transonic"):
        (g,) = read(data, "riemann_suite", N=256, case_id=case, flux="Godunov")
        (l,) = read(data, "riemann_suite", N=256, case_id=case, flux="GLF")
        wave_rows.append((case, fmt(g, "feature_speed_exact"), fmt(g, "feature_speed_fit"), fmt(l, "feature_speed_fit")))
    body += [
        "<h2>双向 Riemann 验证与熵条件</h2>",
        table(("波形，N=256", "理论速度", "Godunov 拟合", "GLF 拟合"), wave_rows),
        picture("H5_B6_validation.png", "H5 与 B6：有限网格稳定界与镜像激波双向验证。"),
        "<h2>热方程 H1–H2｜分离时空加密</h2>",
    ]
    heat_rows = []
    for method in ("FTCS", "BE", "CN"):
        (r,) = read(data, "heat_h1", step=256, scheme=method)
        (t,) = read(data, "heat_h2", case_id="H2a", scheme=method, norm="L2h", M=1024)
        (s,) = read(data, "heat_h2", case_id="H2b", scheme=method, norm="L2h", N=64)
        heat_rows.append((method, fmt(r, "l2"), fmt(r, "linf"), fmt(t, "order"), fmt(s, "order")))
    body += [
        table(("方法", "H1 终点 L²ₕ", "H1 终点 L∞", "H2a 时间阶", "H2b 空间阶"), heat_rows),
        picture("H2_convergence.png", "H2a/H2b 分离时间与空间加密收敛图（原始数据见 heat_h2.csv）。"),
        "<h2>热方程 H3｜高频稳定界、CN 交替衰减与保正性</h2>",
    ]
    gains = []
    for method, mode, r0 in [("FTCS", 1, 0.51), ("FTCS", 63, 0.51), ("BE", 63, 5.0), ("CN", 63, 5.0)]:
        (row,) = [r for r in read(data, "heat_h3a", scheme=method, mode=mode, step=1) if float(r["r"]) == r0]
        gains.append((method, mode, r0, fmt(row, "amplitude"), fmt(row, "theoretical_g")))
    body += [
        table(("方法", "模态", "扩散数 r", "实测一步系数", "理论系数"), gains),
        "<h2>Burgers B2–B4｜光滑波、激波与跨零稀疏波</h2>",
    ]
    waves = []
    for flux in ("Godunov", "GLF"):
        (t,) = read(data, "b2_temporal", flux=flux, M=1024)
        (s,) = read(data, "b2_spatial", flux=flux, N=512)
        (j,) = read(data, "b3_fits", flux=flux, N=256)
        (shock,) = [r for r in read(data, "b3_shocks", flux=flux, N=256) if int(r["step"]) == int(r["M"])]
        waves.append((flux, fmt(t, "p_time"), fmt(s, "p_space"), fmt(j, "speed"), fmt(shock, "width_cells")))
    body += [
        table(("通量", "S 时间阶", "S 空间阶", "J 拟合速度 (N=256)", "J 终点厚度（格）"), waves),
        picture("B3_shock.png", "B3 激波速度、位置追踪与非守恒负对照。"),
        picture("B4_rarefaction.png", "B4 跨零稀疏波剖面与 L¹ 收敛。"),
        "<h2>H4 与 B5｜同误差目标公平计时</h2>",
    ]
    costs_h4 = [
        (r["scheme"], r["N"], r["M"], fmt(r, "max_relative_error"), f'{1000 * float(r["median_s"]):.3f}', f'{1000 * float(r["iqr_s"]):.3f}')
        for r in read(data, "heat_h4")
    ]
    body.append(table(("热方法", "N", "M", "最大相对误差", "中位数 ms", "IQR ms"), costs_h4))
    costs_b5 = [
        (r["target"], r["flux"], r["N"], r["M"], fmt(r, "max_l1"), f'{1000 * float(r["median_seconds"]):.3f}', f'{1000 * float(r["iqr_seconds"]):.3f}')
        for r in read(data, "b5_selected")
    ]
    body.append(table(("激波 L¹ 上限", "通量", "首个达标 N", "M", "最大 L¹", "中位数 ms", "IQR ms"), costs_b5))
    body.append(
        f"<footer>Python {env['python']} · float64 · 单线程数学库 · 源码 SHA-256 <code>{env['source_sha256'][:16]}…</code></footer>"
    )
    css = "body{margin:0;background:#f3f5f4;color:#182826;font:16px/1.7 system-ui,sans-serif}main{max-width:960px;margin:36px auto;background:white;padding:36px 44px}header{border-top:5px solid #14756c;border-bottom:1px solid #bdcec9;padding:22px 0 12px}table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:7px 10px;text-align:left;border-bottom:1px solid #dce5e1}th{background:#e6f0ed}figure{margin:20px 0}img{width:100%;height:auto}footer{margin-top:36px;color:#506661;font-size:13px}"
    (output / "结果速览.html").write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Project 3 算法实现与复核</title><style>{css}</style><main>{''.join(body)}</main></html>",
        encoding="utf-8",
    )
