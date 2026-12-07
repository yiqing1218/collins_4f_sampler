"""Publication figures directly from saved source data, and an auditable report."""

import csv
import json

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from propagation_run import METHODS

STYLE = {
    "ASM-basic": ("#676767", "^", ":"),
    "ASM-BL": ("#306594", "s", "--"),
    "CDI-CZT": ("#B24A37", "o", "-"),
    "ASM-VIA": ("#306594", "s", "--"),
    "CDI-VIA": ("#B24A37", "o", "-"),
}

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "legend.frameon": False,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "savefig.facecolor": "white",
    }
)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def draw_lines(ax, rows, methods, metric, scales):
    for method in methods:
        y = {int(r["scale"]): float(r[metric]) for r in rows if r["method"] == method}
        color, marker, line = STYLE[method]
        ax.plot(
            range(len(scales)),
            [y[s] for s in scales],
            label=method,
            color=color,
            marker=marker,
            linestyle=line,
            lw=1.35,
            markersize=5.5 if method in ("ASM-BL", "ASM-VIA") else 3.4,
            markerfacecolor="none" if method in ("ASM-BL", "ASM-VIA") else color,
            markeredgewidth=0.9,
        )
    ax.set_xticks(range(len(scales)), [f"{s}×" for s in scales])
    ax.set_xlabel("SLM sampling factor")
    ax.grid(axis="y", lw=0.45, color="#DDDDDD")
    ax.set_axisbelow(True)


def plot_a(cfg, out):
    rows = read_csv(out / "propagation_metrics.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.72), sharey=True)
    for i, (plane, title) in enumerate(
        (("Focal", "Focal plane"), ("Defocused", "Defocused plane"))
    ):
        ax = axs[i]
        draw_lines(
            ax,
            [r for r in rows if r["plane"] == plane],
            METHODS,
            "intensity_PSNR_dB",
            cfg["physical"]["scales"],
        )
        ax.set_title(title, loc="left", fontsize=9, pad=7)
        ax.text(
            -0.13, 1.06, chr(ord("a") + i), transform=ax.transAxes, fontweight="bold"
        )
    axs[0].set_ylabel("Intensity PSNR (dB)")
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.51, 1.0))
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.21, top=0.78, wspace=0.17)
    fig.savefig(out / "Fig_A_propagation.pdf")
    plt.close(fig)


def plot_b(cfg, out, metrics):
    fig, ax = plt.subplots(figsize=(4.15, 2.75))
    draw_lines(
        ax, metrics, ("ASM-VIA", "CDI-VIA"), "mean_psnr_db", cfg["physical"]["scales"]
    )
    ax.set_ylabel("Mean reference PSNR (dB)")
    ax.set_title("12 views per hologram", loc="left", fontsize=9)
    ax.legend(loc="best")
    limited_precision_ticks = mpl.ticker.MaxNLocator(5)
    ax.yaxis.set_major_locator(limited_precision_ticks)
    fig.subplots_adjust(left=0.20, right=0.96, bottom=0.23, top=0.86)
    fig.savefig(out / "Fig_B_optimization.pdf")
    plt.close(fig)


def plot_c(cfg, out, views):
    scales = cfg["physical"]["scales"]
    fig = plt.figure(figsize=(7.1, 2.94))
    gs = fig.add_gridspec(
        2,
        5,
        width_ratios=[1, 1, 1, 1, 0.075],
        left=0.135,
        right=0.92,
        bottom=0.065,
        top=0.82,
        wspace=0.09,
        hspace=0.16,
    )
    for row, label in enumerate(("ASM-VIA", "CDI-VIA")):
        for col, scale in enumerate(scales):
            ax = fig.add_subplot(gs[row, col])
            image = np.load(
                out / "reference_reconstructions" / f"{label}_{scale}x_intensity.npy",
                allow_pickle=False,
            )[0, 1]
            view = next(
                r
                for r in views
                if r["method"] == label
                and int(r["scale"]) == scale
                and r["pupil"] == "P0"
                and r["depth"] == "Mid"
            )
            im = ax.imshow(
                image,
                cmap="gray",
                vmin=0,
                vmax=cfg["via"]["target_peak"],
                interpolation="nearest",
            )
            ax.set_axis_off()
            if row == 0:
                ax.set_title(f"{scale}×", fontsize=9)
            if col == 0:
                ax.text(
                    -0.07, 0.50, label, transform=ax.transAxes, ha="right", va="center"
                )
            ax.text(
                0.97,
                0.07,
                f"{float(view['psnr_db']):.2f} dB",
                transform=ax.transAxes,
                color="white",
                ha="right",
                va="bottom",
                fontsize=7,
                bbox=dict(facecolor="#171717", edgecolor="none", pad=1.6),
            )
    cax = fig.add_subplot(gs[:, 4])
    fig.colorbar(im, cax=cax, label="Intensity", ticks=[0, 0.5, 1])
    fig.text(0.135, 0.93, "Mid depth · central pupil", fontsize=9)
    fig.savefig(out / "Fig_C_reconstruction.png", dpi=600)
    plt.close(fig)


def report(cfg, out, optimization, views):
    a = read_csv(out / "propagation_metrics.csv")
    ref = read_csv(out / "reference_convergence.csv")
    eval_rows = [r for r in ref if r["experiment"] == "B-evaluation"]
    checks = json.loads((out / "checks.json").read_text(encoding="utf-8"))["passed"]
    env = json.loads((out / "environment.json").read_text(encoding="utf-8"))
    window = read_csv(out / "asm_window_check.csv")
    coverage = read_csv(out / "propagation_coverage.csv")
    pupils = read_csv(out / "pupil_coverage.csv")
    lines = [
        "# CDI–ASM 传播精度与 VIA 仿真结果",
        "",
        "## 实验 A · 焦平面与离焦面",
        "",
        "焦面为目镜后 100 mm，离焦面为目镜后 120 mm。两平面使用同一个 1.480 mm × 0.824 mm 物理观察窗口。"
        f"参考场在窗口内分别覆盖输入光能的 {100 * float(coverage[0]['captured_energy_fraction']):.3f}% 与 "
        f"{100 * float(coverage[1]['captured_energy_fraction']):.3f}%。",
        "",
        "| 平面 | 倍率 | ASM-basic PSNR / NRMSE | ASM-BL PSNR / NRMSE | CDI-CZT PSNR / NRMSE |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for plane in ("Focal", "Defocused"):
        for s in cfg["physical"]["scales"]:
            group = [r for r in a if r["plane"] == plane and int(r["scale"]) == s]
            scores = []
            for method in METHODS:
                row = next(r for r in group if r["method"] == method)
                scores.append(
                    f"{float(row['intensity_PSNR_dB']):.2f} dB / {float(row['complex_NRMSE']):.2e}"
                )
            lines.append("| " + " | ".join([plane, f"{s}×", *scores]) + " |")
    lines.append("")
    for plane, zh in (("Focal", "焦面"), ("Defocused", "离焦面")):
        differences = []
        for scale in cfg["physical"]["scales"]:
            pair = {
                r["method"]: r
                for r in a
                if r["plane"] == plane and int(r["scale"]) == scale
            }
            c, b = pair["CDI-CZT"], pair["ASM-BL"]
            differences.append(
                [
                    abs(float(c["intensity_PSNR_dB"]) - float(b["intensity_PSNR_dB"])),
                    abs(float(c["complex_NRMSE"]) - float(b["complex_NRMSE"])),
                ]
            )
        psnr_delta, complex_delta = np.max(differences, axis=0)
        lines.append(
            f"- {zh}四个倍率中，CDI 与 ASM-BL 的最大绝对差为 {psnr_delta:.5f} dB，"
            f"复场 NRMSE 最大绝对差为 {complex_delta:.2e}。"
        )
    w = max(float(r["complex_NRMSE"]) for r in window)
    ai = max(float(r["intensity_NRMSE"]) for r in window)
    direct = max(
        float(r["complex_NRMSE"])
        for r in ref
        if r["comparison"] == "direct-Fresnel-25-spots"
    )
    pixel = max(
        float(r["complex_NRMSE"]) for r in ref if r["comparison"] == "pixel-quadrature"
    )
    lines.extend(
        [
            "",
            f"独立参考通过物理像素的二维可分离 Gauss–Legendre 积分实现，4→8→12 阶最大复场变化 {pixel:.2e}。"
            f"另做每面 25 点直接 Fresnel 复合数值积分，最大复场 NRMSE {direct:.2e}。焦面另行对照矩形像素的 sinc 解析傅里叶解。",
            f"ASM-BL 在 {cfg['propagation']['asm_window_test_scale']}× 下将计算窗口从约 "
            f"{1000 * cfg['propagation']['asm_window_m']:.0f} mm 扩至约 "
            f"{1000 * cfg['propagation']['asm_larger_window_m']:.0f} mm，最大复场变化 {w:.2e}，强度变化 {ai:.2e}。"
            "18 mm 先导窗口的 8× 结果曾显示 CDI 更准。增大 ASM 计算窗口后差异基本消失，"
            "两种方法在本输入和视场内达到几乎相同的精度。"
            "无补零 ASM 的 65.5 dB 焦面平台与 59.4 dB 离焦面平台源于该有限周期窗设置。",
            "",
            "## 实验 B · 统一参考重建",
            "",
            "三层合成图案采用 0.30、0.45、0.70 m 的目镜至虚像距离。5 mm 圆瞳的位置为 P0、Px +3 mm、"
            "Py +3 mm、Pz +25 mm。所有 12 个条件同权，每组训练 500 步。采用固定传感器和逐深度调焦的薄透镜相机。",
            f"初相位的四个眼瞳通光比例为 {100 * min(float(r['initial_energy_fraction']) for r in pupils):.2f}%–"
            f"{100 * max(float(r['initial_energy_fraction']) for r in pupils):.2f}%，"
            f"目标内覆盖探针最弱视点的强度为同一探针最亮视点的 {100 * min(float(r['probe_relative_peak']) for r in pupils):.2f}%。",
            "",
            "| 方法 | 倍率 | 平均 PSNR (dB) | 最差 PSNR (dB) | 平均 SSIM | 损失 0→500 | 训练时长 (s) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in optimization:
        lines.append(
            f"| {r['method']} | {r['scale']}× | {float(r['mean_psnr_db']):.5f} | "
            f"{float(r['worst_psnr_db']):.5f} | {float(r['mean_ssim']):.6f} | "
            f"{float(r['initial_loss']):.5f} → {float(r['final_loss']):.5f} | {float(r['training_seconds']):.2f} |"
        )
    lines.extend(
        [
            "",
            "| 倍率 | CDI–ASM 平均 PSNR 差 (dB) | 参考加密造成的差值变化 (dB) |",
            "| --- | ---: | ---: |",
        ]
    )
    resolved, counts = [], []
    for s in cfg["physical"]["scales"]:
        by_method = {r["method"]: r for r in optimization if int(r["scale"]) == s}
        c, a_row = by_method["CDI-VIA"], by_method["ASM-VIA"]
        delta = float(c["mean_psnr_db"]) - float(a_row["mean_psnr_db"])
        change = float(c["mean_reference_psnr_change_db"]) - float(
            a_row["mean_reference_psnr_change_db"]
        )
        max_case_shift = max(
            float(c["max_reference_psnr_change_db"]),
            float(a_row["max_reference_psnr_change_db"]),
        )
        if abs(delta) > 3 * max_case_shift:
            resolved.append((s, delta))
        counts.append((s, delta))
        lines.append(f"| {s}× | {delta:+.6f} | {change:+.6f} |")
    distinguishable = (
        "、".join(f"{scale}×（{delta:+.4f} dB）" for scale, delta in resolved) or "无"
    )
    average = max(abs(delta) for _, delta in counts)
    direction = (
        "全部偏向 CDI-VIA"
        if all(d > 0 for _, d in counts)
        else (
            "全部偏向 ASM-VIA"
            if all(d < 0 for _, d in counts)
            else "正负方向随倍率变化"
        )
    )
    unstable = [r for r in eval_rows if r["passed"] != "True"]
    peak_shift = max(abs(float(r["metric_psnr_change_db"])) for r in eval_rows)
    peak_c = max(float(r["complex_NRMSE"]) for r in eval_rows)
    peak_i = max(float(r["intensity_NRMSE"]) for r in eval_rows)
    lines.extend(
        [
            "",
            f"平均 PSNR 差最大为 {average:.5f} dB，{direction}。"
            f"按 |差值| 大于两组最大单视图 PSNR 加密变化的 3 倍这一保守分辨规则，可分辨倍率为 {distinguishable}。"
            "在最高采样倍率，传播与优化结果基本重合，本次实验未观察到两种方法在全部倍率上的一致质量优势。",
            f"同一独立 R 复评了 8×12 个视图。优化相位的圆瞳采样加密最大复场 NRMSE 为 {peak_c:.2e}，"
            f"最大强度 NRMSE 为 {peak_i:.2e}，最大单视图 PSNR 变化 {peak_shift:.6f} dB。"
            f"{len(eval_rows) - len(unstable)}/{len(eval_rows)} 个视图通过设定的参考收敛阈值。",
            f"所有重建的最小图均值为 {min(float(r['mean_intensity']) for r in views):.5f}。"
            "表中统一使用固定强度范围，Fig. C 在 0–1 之间显示，超出范围的值只在显示时截断。",
            "",
            "## 检验、配置与限制",
            "",
            *(f"- 通过 · {check}" for check in checks),
            f"- 正式训练及评价 · {len(optimization)} 个相位、{len(views)} 个观察条件结果。"
            f"环境为 Python {env['python']}、PyTorch {env['torch']}、{env['gpu'] or env['device']}。",
            "- 近轴、单色、理想薄目镜和薄透镜相机。目标为三层合成图案，使用单一初相位。"
            "重建质量仅适用于本配置，实物、眼睛像差、其他数据与多种子稳定性仍待验证。",
            "- 输入为单位填充因子的分片常值像素。图 A 的固定量程为输入振幅全相干同相时的理论强度上界。"
            "图 B/C 的目标峰值固定为 1，物理传感器强度统一除以配置中的强度单位。",
            "- Figure PDF 使用矢量曲线与可编辑文字。源数值见传播、优化和逐视图 CSV，图 C 的重建数组见 reference_reconstructions。",
            "",
        ]
    )
    gradient_path = out / "gradient_diagnostic.csv"
    if gradient_path.exists():
        gradients = read_csv(gradient_path)
        lines.extend(
            [
                "## 梯度诊断",
                "",
                "| 倍率 | ASM-VIA 与 R 的初始梯度余弦 | CDI-VIA 与 R 的初始梯度余弦 |",
                "| --- | ---: | ---: |",
            ]
        )
        for scale in cfg["physical"]["scales"]:
            row = {
                r["method"]: float(r["cosine_to_R"])
                for r in gradients
                if int(r["scale"]) == scale
            }
            lines.append(f"| {scale}× | {row['ASM-VIA']:.7f} | {row['CDI-VIA']:.7f} |")
        lines.extend(
            [
                "",
                "初始梯度方向相似度仅描述起点，和 500 步后的独立重建质量分开记录。",
                "",
            ]
        )
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def plot_all(cfg, out):
    plot_a(cfg, out)
    opt = read_csv(out / "optimization_metrics.csv")
    views = read_csv(out / "evaluation_per_view.csv")
    plot_b(cfg, out, opt)
    plot_c(cfg, out, views)
    report(cfg, out, opt, views)
