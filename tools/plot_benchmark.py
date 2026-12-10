"""按独立进程统计基准测试图中的误差条和资源基线。"""

from collections import defaultdict
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

FRAMEWORKS = (("pytorch", "PyTorch", "#2166AC", ""), ("jittor", "Jittor", "#C34A13", "//"))


def case_key(row):
    return tuple(int(row[name]) for name in ("input_h", "input_w", "batch_size"))


def benchmark_figure(filename, rows, config):
    """画独立进程均值和样本 SD，缺测项保留状态文字。"""
    panels = {
        "inference_time.png": [("inference", "mean_ms", "Inference latency", "Latency (ms)")],
        "training_time.png": [("training", "mean_ms", "Training update latency", "Latency (ms)")],
        "throughput.png": [(mode, "throughput_img_s", f"{mode.capitalize()} throughput", "Images/s")
                           for mode in ("inference", "training")],
        "inference_gpu_memory.png": [("inference", "gpu_peak_mib", "Inference · sampled whole-GPU use", "MiB")],
        "training_gpu_memory.png": [("training", "gpu_peak_mib", "Training · sampled whole-GPU use", "MiB")],
        "cpu_memory.png": [(mode, "cpu_peak_mib", f"{mode.capitalize()} · main-process peak RSS", "MiB")
                           for mode in ("inference", "training")],
        "cold_start.png": [("inference", "startup_s", "Inference process setup", "Time (s)"),
                           ("inference", "first_execution_s", "First inference execution", "Time (s)"),
                           ("training", "startup_s", "Training process setup", "Time (s)"),
                           ("training", "first_execution_s", "First training update", "Time (s)")],
    }[filename]
    grouped = defaultdict(list)
    for row in rows:
        if row["kind"] == "matrix":
            grouped[row["mode"], case_key(row), row["framework"]].append(row)
    figure, axes = plt.subplots(len(panels), 1, figsize=(10.5, 1 + 2.8 * len(panels)), layout="constrained")
    for axis, (mode, metric, title, unit) in zip(np.atleast_1d(axes), panels, strict=True):
        cases = config[f"{mode}_cases"] + (config["optional_inference_cases"] if mode == "inference" else [])
        is_gpu = metric == "gpu_peak_mib"
        for offset, (key, label, color, hatch) in zip((-0.18, 0.18), FRAMEWORKS, strict=True):
            positions, means, spreads, baseline = [], [], [], []
            for position, case in enumerate(cases):
                recorded = grouped[mode, tuple(case), key]
                status = sorted({row["status"] for row in recorded})
                scope_key = "memory_scope" if is_gpu else "cpu_memory_scope"
                scope = {"gpu_peak_mib": "device_sampled_peak", "cpu_peak_mib": "main_process_sampled_rss"}.get(metric)
                if scope and any(row[scope_key] != scope for row in recorded if row["status"] == "SUCCESS"):
                    raise ValueError(f"{mode}/{case}: {metric} 采样口径不一致")
                values = [float(row[metric]) for row in recorded if row["status"] == "SUCCESS" and row[metric]]
                if len(values) != config["repeats"]:
                    note = "/".join(item for item in status if item != "SUCCESS") or "N/A"
                    axis.text(position + offset, 0.025, note, fontsize=7,
                              ha="center", va="bottom", rotation=90, transform=axis.get_xaxis_transform())
                    continue
                if not np.isfinite(values).all():
                    raise ValueError(f"{mode}/{case}/{key}/{metric} 非有限")
                positions.append(position + offset)
                means.append(mean(values))
                spreads.append(stdev(values))
                if is_gpu:
                    baseline.append(mean(float(row["gpu_baseline_mib"]) for row in recorded))
            axis.bar(positions, means, width=0.32, yerr=spreads, capsize=3,
                     color=color, edgecolor=color, hatch=hatch, alpha=0.88, label=label)
            if is_gpu:
                axis.scatter(positions, baseline, marker="_", s=125, color="#17202A", zorder=5)
        axis.set_xticks(range(len(cases)), [f"{h}×{w}\nbatch {batch}" for h, w, batch in cases])
        axis.set_xlim(-0.57, len(cases) - 0.43)
        axis.set_title(title, loc="left")
        axis.set_ylabel(unit)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.22)
        handles, labels = axis.get_legend_handles_labels()
        if is_gpu:
            handles.append(Line2D([], [], color="#17202A", linestyle="none", marker="_", markersize=10))
            labels.append("Start baseline")
        axis.legend(handles, labels, ncols=3, fontsize=8, loc="upper right")
    note = f"Bars show mean ± SD across {config['repeats']} independent processes"
    if "gpu_memory" in filename:
        note += " · device-wide usage includes other processes"
    if filename == "cold_start.png":
        note += " · cache warm/unknown, first execution may include JIT"
    figure.suptitle(note, fontsize=10)
    return figure


def storage_figure(rows):
    """并列显示理论参数存储、权重 checkpoint 和训练状态的实际大小。"""
    metrics = ("theoretical_fp32_bytes", "weight_checkpoint_bytes", "training_checkpoint_bytes")
    figure, axis = plt.subplots(figsize=(7.5, 4), layout="constrained")
    for offset, (framework, label, color, hatch) in zip((-0.18, 0.18), FRAMEWORKS, strict=True):
        row, = [item for item in rows if item["framework"] == framework]
        axis.bar(np.arange(len(metrics)) + offset, [int(row[key]) / 2**20 for key in metrics],
                 width=0.32, color=color, edgecolor=color, hatch=hatch, label=label)
    axis.set_xticks(range(len(metrics)), ["FP32 parameters\n(theoretical)", "Weights checkpoint\n(actual file)",
                                        "Training checkpoint\n(actual file)"])
    axis.set_ylabel("Size (MiB)")
    axis.set_title("Model and checkpoint storage", loc="left")
    axis.grid(axis="y", alpha=0.22)
    axis.set_axisbelow(True)
    axis.legend()
    return figure
