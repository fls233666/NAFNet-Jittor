"""画完整 GoPro 训练的曲线、真实耗时与资源占用。"""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from artifact_io import read_json
from compare_alignment import read_csv
from plot_benchmark import FRAMEWORKS, storage_figure

SPLIT_METRICS = {
    "train_loss": ("loss", "GoPro training loss", "PSNR loss"),
    "val_psnr": ("psnr_db", "Validation PSNR", "PSNR (dB)"),
    "val_ssim": ("ssim", "Validation SSIM", "SSIM"),
    "learning_rate": ("lr", "Cosine learning rate", "Learning rate"),
}
SPLIT_FIGURES = {f"{name}_{framework}.png": (name, framework)
                 for name in SPLIT_METRICS for framework in ("pytorch", "jittor")}

TRAINING_FIGURES = {
    "train_loss.png": ("train_comparison.csv",),
    **{filename: ("validation_comparison.csv" if name.startswith("val_") else "train_comparison.csv",)
       for filename, (name, _) in SPLIT_FIGURES.items()},
    "training_loss_difference.png": ("train_comparison.csv",),
    "val_psnr.png": ("validation_comparison.csv",),
    "val_ssim.png": ("validation_comparison.csv",),
    "learning_rate.png": ("train_comparison.csv",),
    "training_run_time.png": (),
    "training_run_memory.png": (),
    "model_storage.png": ("model_storage.csv",),
    "restoration_comparison.png": tuple(f"restoration/{role}.png" for role in ("blur", "sharp", "pytorch", "jittor")),
}


def training_sources(results):
    """为当前训练图提供可追溯的配置、结果和出图文件。"""
    return {name: [results / "summary.json", *(results / path for path in sources)]
            for name, sources in TRAINING_FIGURES.items()}


def rolling_mean(values, width=100):
    """使用包含当前步的后向平均，从第 width 步起绘制。"""
    cumulative = np.cumsum(np.r_[0.0, values], dtype=np.float64)
    return (cumulative[width:] - cumulative[:-width]) / width


def loss_trend(steps, values, framework, label, color, description, epoch_steps):
    """将长期趋势和原始 Loss 分上下两栏，使用双框架共用的横纵轴范围。"""
    figure, (trend, raw) = plt.subplots(
        2, 1, figsize=(8.5, 5.3), sharex=True, layout="constrained",
        gridspec_kw={"height_ratios": [2, 1]},
    )
    window = min(1000, len(steps))
    complete_steps = len(steps) // epoch_steps * epoch_steps
    rolling = {key: rolling_mean(series, window) for key, series in values.items()}
    epochs = {key: series[:complete_steps].reshape(-1, epoch_steps).mean(axis=1)
              for key, series in values.items()}

    trend.plot(steps[window - 1:], rolling[framework], color=color, linewidth=1.7,
               label=f"{window:,}-update trailing mean")
    trend.scatter(steps[epoch_steps - 1:complete_steps:epoch_steps], epochs[framework],
                  color=color, edgecolor="white", linewidth=0.8, s=42, zorder=3,
                  label="Complete-epoch mean")
    trend_values = (*rolling.values(), *epochs.values())
    low = min(series.min() for series in trend_values)
    high = max(series.max() for series in trend_values)
    margin = max((high - low) * 0.12, 0.1)
    trend.set_ylim(low - margin, high + margin)
    trend.set_title(f"{label} · GoPro training loss · {description}", loc="left", fontsize=10)
    trend.set_ylabel("Mean PSNR loss")
    trend.legend(ncols=2, fontsize=8, loc="upper right")

    raw.plot(steps, values[framework], color=color, linewidth=0.45, alpha=0.25)
    low = min(series.min() for series in values.values())
    high = max(series.max() for series in values.values())
    margin = max((high - low) * 0.05, 0.1)
    raw.set_ylim(low - margin, high + margin)
    raw.set_xlim(0, steps[-1])
    raw.set_title("Raw loss per update", loc="left", fontsize=9)
    raw.set_ylabel("PSNR loss")
    raw.set_xlabel("Optimizer update")
    for axis in (trend, raw):
        axis.grid(alpha=0.22)
    return figure


def split_curve(rows, name, framework, description, styles, column=None, smoothing=100, epoch_steps=None):
    """绘制单框架曲线，坐标由同一实验的两套指标共同确定。"""
    metric, title, unit = SPLIT_METRICS[name]
    steps = np.array([int(row["step"]) for row in rows])
    if len(steps) < 2 or not np.all(np.diff(steps) > 0):
        raise ValueError("曲线需要至少两个严格递增的记录步")
    values = {key: np.array([float(row[f"{key}_{column or metric}"]) for row in rows])
              for key, *_ in styles}
    if not all(np.isfinite(series).all() for series in values.values()):
        raise ValueError(f"{description}: {metric} 含非有限值")

    (_, label, color, _), = [style for style in styles if style[0] == framework]
    if metric == "loss" and epoch_steps and len(steps) >= 2 * epoch_steps:
        return loss_trend(steps, values, framework, label, color, description, epoch_steps)

    figure, axis = plt.subplots(figsize=(8.5, 3.9), layout="constrained")
    series = values[framework]
    if metric == "loss" and smoothing and len(series) >= smoothing:
        axis.plot(steps, series, color=color, linewidth=0.6, alpha=0.20, label="Per update")
        axis.plot(steps[smoothing - 1:], rolling_mean(series, smoothing), color=color,
                  linewidth=1.6, label=f"{smoothing}-update mean")
    else:
        axis.plot(steps, series, color=color, linewidth=1.6,
                  marker="o" if name.startswith("val_") else None, label=label)
    minimum = min(series.min() for series in values.values())
    maximum = max(series.max() for series in values.values())
    floor = 1e-9 if metric == "lr" else 1e-4 if metric == "ssim" else 0.1
    margin = max((maximum - minimum) * 0.05, floor)
    axis.set_ylim(minimum - margin, maximum + margin)
    axis.set_xlim(steps[0] if name.startswith("val_") else 0, steps[-1])
    axis.set_title(f"{label} · {title} · {description}", loc="left", fontsize=10)
    axis.set_ylabel(unit)
    axis.set_xlabel("Optimizer update")
    axis.grid(alpha=0.22)
    axis.legend(ncols=2, fontsize=8)
    return figure


def curves(filename, source, report, styles):
    """显示相同 update 上的原始记录，并在 Loss 图加 100 步移动平均。"""
    rows = read_csv(source)
    steps = np.array([int(row["step"]) for row in rows])
    total = report["steps"]
    if filename.startswith("val_"):
        valid_steps = len(steps) >= 2 and steps[0] == 0 and steps[-1] == total and np.all(np.diff(steps) > 0)
    else:
        valid_steps = np.array_equal(steps, np.arange(1, total + 1))
    if not valid_steps:
        raise ValueError(f"{source}: 步数与已核查训练记录不一致")
    figure, axis = plt.subplots(figsize=(8.5, 3.9), layout="constrained")
    desc = f"{report['patch']}×{report['patch']}, batch {report['batch_size']}, {total:,} updates"
    if filename == "training_loss_difference.png":
        error = np.array([float(row["loss_abs_error"]) for row in rows])
        if not np.isfinite(error).all() or np.any(error < 0):
            raise ValueError(f"{source}: 训练 Loss 差无效")
        axis.plot(steps, error, color="#6A3991", linewidth=0.65, alpha=0.33, label="Per update")
        axis.plot(steps[99:], rolling_mean(error), color="#6A3991", linewidth=1.65, label="100-update mean")
        axis.set_yscale("symlog", linthresh=1e-6)
        axis.set_ylabel("Absolute PSNR loss difference")
        axis.set_title(f"GoPro training loss difference · {desc}", loc="left")
    else:
        metric, title, unit = {
            "train_loss.png": ("loss", f"GoPro training loss · {desc}", "PSNR loss"),
            "learning_rate.png": ("lr", f"Cosine learning rate · {desc}", "Learning rate"),
            "val_psnr.png": ("psnr_db", "Validation PSNR", "PSNR (dB)"),
            "val_ssim.png": ("ssim", "Validation SSIM", "SSIM"),
        }[filename]
        for key, label, color, linestyle in styles:
            series = np.array([float(row[f"{key}_{metric}"]) for row in rows])
            if not np.isfinite(series).all():
                raise ValueError(f"{source}/{key}: 非有限数值")
            if metric == "loss":
                axis.plot(steps, series, color=color, linewidth=0.6, alpha=0.16)
                axis.plot(steps[99:], rolling_mean(series), color=color, linestyle=linestyle,
                          linewidth=1.6, label=f"{label} · 100-update mean")
            else:
                axis.plot(steps, series, color=color, linestyle=linestyle, linewidth=1.2,
                          marker="o" if filename.startswith("val_") else None, markersize=3, label=label)
        if filename.startswith("val_"):
            title += f" · fixed {len(report['validation_ids'])}-image subset"
        axis.set_title(title, loc="left")
        axis.set_ylabel(unit)
    axis.set_xlabel("Optimizer update")
    axis.grid(alpha=0.22)
    axis.legend(ncols=2, fontsize=8)
    return figure


def run_resources(filename, report):
    """画一轮完整训练的端到端时间或采样峰值。"""
    is_time = filename == "training_run_time.png"
    keys = ("training_wall_s", "update_s", "data_s", "validation_s") if is_time else ("gpu_peak_mib", "cpu_peak_mib")
    labels = ("Total wall time", "Optimizer updates", "Data loading", "Validation") if is_time else (
        "Whole-GPU peak", "Main-process RSS peak")
    figure, axis = plt.subplots(figsize=(7.8, 4.2), layout="constrained")
    for offset, (key, label, color, hatch) in zip((-0.18, 0.18), FRAMEWORKS, strict=True):
        item = report["frameworks"][key]
        values = [item[metric] / 60 if is_time else item[metric] for metric in keys]
        x = np.arange(len(values)) + offset
        bars = axis.bar(x, values, width=0.32, color=color, hatch=hatch, edgecolor=color, label=label)
        axis.bar_label(bars, fmt="%.1f" if is_time else "%.0f", fontsize=8, padding=3)
        if not is_time:
            axis.scatter([x[0]] * len(item["gpu_baseline_mib"]), item["gpu_baseline_mib"], color="#17202A",
                         marker="_", s=110, zorder=5)
    axis.set_xticks(range(len(keys)), labels)
    axis.set_ylim(bottom=0, top=axis.get_ylim()[1] * 1.13)
    axis.set_ylabel("Minutes" if is_time else "MiB")
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.22)
    axis.set_title(f"GoPro training · batch {report['batch_size']}, {report['steps']:,} updates", loc="left")
    handles, names = axis.get_legend_handles_labels()
    if not is_time:
        handles.append(Line2D([], [], color="#17202A", linestyle="none", marker="_", markersize=10))
        names.append("Segment-start GPU baseline")
    axis.legend(handles, names, fontsize=8, ncols=3)
    return figure


def training_figure(filename, sources, output, styles, restoration):
    report = read_json(sources[0])
    if report["status"] != "PASS":
        raise ValueError(f"{sources[0]}: 训练记录未完成核查")
    if filename in ("training_run_time.png", "training_run_memory.png"):
        return run_resources(filename, report)
    if filename == "model_storage.png":
        return storage_figure(read_csv(sources[1]))
    if filename == "restoration_comparison.png":
        return restoration(sources[1:], output, updates=report["steps"])
    if filename in SPLIT_FIGURES:
        name, framework = SPLIT_FIGURES[filename]
        total = report["steps"]
        description = f"{report['patch']}×{report['patch']}, batch {report['batch_size']}, {total:,} updates"
        if name.startswith("val_"):
            description = f"{len(report['validation_ids'])} fixed images, {total:,} updates"
        rows = read_csv(sources[1])
        first = 0 if name.startswith("val_") else 1
        if not rows or (int(rows[0]["step"]), int(rows[-1]["step"])) != (first, total):
            raise ValueError(f"{sources[1]}: 训练首末步不符")
        if first and len(rows) != total:
            raise ValueError(f"{sources[1]}: 训练逐步记录缺失")
        epoch_steps = None
        if name == "train_loss" and report.get("train_crops", 0):
            train_crops = report["train_crops"]
            samples_per_update = report["sample_count"] // total
            if samples_per_update > 0 and train_crops % samples_per_update == 0:
                epoch_steps = train_crops // samples_per_update
        return split_curve(rows, name, framework, description, styles, epoch_steps=epoch_steps)
    return curves(filename, sources[1], report, styles)
