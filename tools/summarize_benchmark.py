"""从独立进程的原始延迟、吞吐和资源 CSV 复算 Benchmark。"""

import argparse
from collections import defaultdict
from datetime import datetime
import csv
import math
from pathlib import Path
from statistics import mean, median, quantiles, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.artifact_io import read_json, sha256, write_json


def read_csv(path):
    """读取有表头的 CSV。"""
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream, skipinitialspace=True))


def write_csv(path, records):
    """在指定结果目录发布新表。"""
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def timings(values):
    """计算样本延迟统计，采用线性插值的 P95 和样本标准差。"""
    return dict(mean_ms=mean(values), std_ms=stdev(values), p50_ms=median(values),
                p95_ms=quantiles(values, n=100, method="inclusive")[94])


def process_run(root, row):
    """回核一个独立进程的配置、数据完整性与采样峰值。"""
    status, path = row["status"], row["run_dir"]
    count = dict(kind=row["kind"], framework=row["framework"], mode=row["mode"],
                 model_width=32, input_h=int(row["input_h"]), input_w=int(row["input_w"]),
                 batch_size=int(row["batch_size"]), precision="fp32", repeat=int(row["repeat"]))
    stats = dict(warmup_steps=None, measured_steps=None, cache_state=None, mean_ms=None, std_ms=None,
                 p50_ms=None, p95_ms=None, throughput_img_s=None, startup_s=None, first_execution_s=None,
                 process_elapsed_s=None, gpu_baseline_mib=None, gpu_peak_mib=None, gpu_peak_minus_baseline_mib=None,
                 gpu_total_mib=None, baseline_utilization_pct=None, baseline_temperature_c=None, cpu_peak_mib=None,
                 memory_scope=None, cpu_memory_scope=None, sample_interval_ms=None, gpu_samples=None)
    values, identity, params = [], None, None
    if path:
        folder = root / path
        process = read_json(folder / "process_summary.json")
        if process["exit_code"] != int(row["exit_code"]):
            raise ValueError(f"{folder}: 进程退出码不符")
        gpu = read_csv(folder / "resource_samples.csv")
        rss = read_csv(folder / "rss_samples.csv")
        peak = max((int(sample["memory_used_mib"]) for sample in gpu), default=None)
        cpu = max((float(sample["rss_mib"]) for sample in rss), default=None)
        timestamps = [datetime.fromisoformat(sample["timestamp"].replace("/", "-")) for sample in gpu]
        interval = mean((after - before).total_seconds() * 1000
                        for before, after in zip(timestamps, timestamps[1:])) if len(timestamps) > 1 else None
        if ((interval is None) != (process["mean_interval_ms"] is None)
                or (interval is not None and not math.isclose(interval, process["mean_interval_ms"], rel_tol=1e-9))
                or peak != process["peak_mib"] or cpu != process["cpu_peak_mib"]
                or len(gpu) != process["sample_count"]):
            raise ValueError(f"{folder}: 采样峰值无法复算")
        baseline = process["baseline_mib"]
        stats.update(process_elapsed_s=process["elapsed_s"], gpu_baseline_mib=baseline,
                     gpu_peak_mib=peak, gpu_peak_minus_baseline_mib=peak - baseline if peak is not None else None,
                     gpu_total_mib=process["total_mib"], baseline_utilization_pct=process["baseline_utilization_pct"],
                     baseline_temperature_c=process["baseline_temperature_c"], cpu_peak_mib=cpu,
                     memory_scope=process["memory_scope"], cpu_memory_scope=process["cpu_memory_scope"],
                     sample_interval_ms=process["mean_interval_ms"], gpu_samples=len(gpu))
    if status == "SUCCESS":
        info = read_json(folder / "timing.json")
        if any(info[key] != value for key, value in count.items() if key != "kind"):
            raise ValueError(f"{folder}: 框架、模式、shape 或重复号不符")
        rows = read_csv(folder / "latency.csv")
        if ([int(item["iteration"]) for item in rows] != list(range(1, info["measured_steps"] + 1))
                or {int(item["repeat"]) for item in rows} != {count["repeat"]}):
            raise ValueError(f"{folder}: 逐次延迟记录缺少迭代或重复号不符")
        values = [float(item["latency_ms"]) for item in rows]
        intervals = [*values, info["throughput_s"], info["startup_s"], info["first_execution_s"]]
        if not all(math.isfinite(item) and item > 0 for item in intervals) or peak is None or cpu is None:
            raise ValueError(f"{folder}: 时长或资源采样无效")
        stats.update(warmup_steps=info["warmup_steps"], measured_steps=len(values), cache_state=info["cache_state"],
                     throughput_img_s=info["throughput_steps"] * count["batch_size"] / info["throughput_s"],
                     startup_s=info["startup_s"], first_execution_s=info["first_execution_s"], **timings(values))
        identity = tuple(info[k] for k in ("input_sha256", "target_sha256", "weight_source_sha256", "config_sha256",
                                          "warmup_steps", "measured_steps", "local_train_size", "throughput_steps"))
        params = tuple(info["runtime"][k] for k in ("parameter_count", "parameter_bytes"))
    return dict(run_id=path, **count, **stats, status=status, exit_code=row["exit_code"], notes=row["notes"]), values, identity, params


def training_times(directories):
    """复算正式训练段已有的墙钟、数据与计算记录。"""
    records = []
    for directory in directories:
        updates = read_csv(directory / "train_metrics.csv")
        process = read_json(directory / "process_summary.json")
        steps = [int(row["step"]) for row in updates]
        if not steps or steps != list(range(steps[0], steps[-1] + 1)) or process["exit_code"] != 0:
            raise ValueError(f"{directory}: 正式训练步不完整")
        records.append(dict(framework=updates[0]["framework"], run_dir=str(directory),
                            start_step=steps[0], end_step=steps[-1], updates=len(steps),
                            process_wall_s=process["elapsed_s"],
                            recorded_data_s=sum(float(row["data_time_s"]) for row in updates),
                            recorded_compute_s=sum(float(row["step_time_s"]) for row in updates)))
    return records


def summarize(root, output, training_runs=()):

    """写逐进程汇总、相同条件下的双框架比较及实际文件大小。"""
    config = read_json(root / "config_resolved.json")
    data = read_csv(root / "run_status.csv")
    runs, groups, storage = [], defaultdict(list), {}
    for row in data:
        record, values, identity, params = process_run(root, row)
        runs.append(record)
        if record["kind"] == "matrix":
            key = tuple(record[key] for key in ("mode", "input_h", "input_w", "batch_size"))
            groups[key].append((record, values, identity))
        if params is not None:
            previous = storage.setdefault(row["framework"], params)
            if previous != params:
                raise ValueError("参数量或理论字节数在重复实验之间发生变化")
    followup_path = root / "capacity_followup.json"
    followup = read_json(followup_path) if followup_path.is_file() else {}
    for framework, trial in followup.items():
        for batch, test in trial["tests"].items():
            status = test["status"]
            record, _, _, _ = process_run(root, dict(
                kind="capacity_followup", framework=framework, mode="training", input_h=256, input_w=256,
                batch_size=batch, repeat=1, status="FAIL" if status == "TIMEOUT" else status,
                exit_code=test["exit_code"], run_dir=test["path"],
                notes=f"timeout after {trial['per_attempt_timeout_s']} s" if status == "TIMEOUT" else ""))
            runs.append(record)

    if len(storage) != 2 or len(set(storage.values())) != 1:
        raise ValueError("两框架参数量或理论字节数不一致")
    expected_cases = {("inference", *case) for case in config["inference_cases"] + config["optional_inference_cases"]}
    expected_cases.update(("training", *case) for case in config["training_cases"])
    if set(groups) != expected_cases:
        raise ValueError("Benchmark 结果缺少预定用例")

    comparisons = []
    for case, entries in groups.items():
        result = dict(zip(("mode", "input_h", "input_w", "batch_size"), case, strict=True))
        common = None
        for framework in ("pytorch", "jittor"):
            selected = [item for item in entries if item[0]["framework"] == framework]
            if [item[0]["repeat"] for item in selected] != list(range(1, config["repeats"] + 1)):
                raise ValueError(f"{case}/{framework}: 重复次数或顺序错误")
            statuses = [item[0]["status"] for item in selected]
            successful = [item for item in selected if item[0]["status"] == "SUCCESS"]
            result[f"{framework}_status"] = statuses[0] if len(set(statuses)) == 1 else "/".join(statuses)
            result[f"{framework}_successful_repeats"] = len(successful)
            for record, _, signature in successful:
                if common is None:
                    common = signature
                if (common != signature or signature[4] != config["warmup"]
                        or signature[5] != config[f"{case[0]}_steps"]):
                    raise ValueError(f"{case}/{framework}: 用例输入、权重来源、预热或测量次数不一致")
            scalars = {key: None for key in ("mean_ms", "std_ms", "p50_ms", "p95_ms", "repeat_mean_ms_sd",
                                             "throughput_img_s", "throughput_repeat_sd", "startup_s", "first_execution_s",
                                             "gpu_baseline_mib", "gpu_peak_mib", "gpu_peak_minus_baseline_mib", "cpu_peak_mib")}
            if successful:
                collected = [value for _, batch_values, _ in successful for value in batch_values]
                scalars.update(timings(collected))
                for key in ("throughput_img_s", "startup_s", "first_execution_s", "gpu_baseline_mib", "gpu_peak_mib",
                            "gpu_peak_minus_baseline_mib", "cpu_peak_mib"):
                    samples = [record[key] for record, _, _ in successful]
                    scalars[key] = median(samples)
                if len(successful) > 1:
                    scalars["repeat_mean_ms_sd"] = stdev(record["mean_ms"] for record, _, _ in successful)
                    scalars["throughput_repeat_sd"] = stdev(record["throughput_img_s"] for record, _, _ in successful)
            for key, value in scalars.items():
                result[f"{framework}_{key}"] = value

        if result["pytorch_status"] == result["jittor_status"] == "SUCCESS":
            result["latency_speedup"] = result["pytorch_p50_ms"] / result["jittor_p50_ms"]
        else:
            result["latency_speedup"] = None
        comparisons.append(result)
    storage_rows = []
    for framework, (count, size) in storage.items():
        paths = config["storage"][framework]
        storage_rows.append(dict(framework=framework, parameter_count=count, theoretical_fp32_bytes=size,
                                 weight_checkpoint_bytes=Path(paths["weights"]).stat().st_size,
                                 training_checkpoint_bytes=Path(paths["training_state"]).stat().st_size,
                                 weight_checkpoint_sha256=sha256(paths["weights"]),
                                 training_checkpoint_sha256=sha256(paths["training_state"]),
                                 controlled_jit_cache_bytes="N/A"))

    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "benchmark_summary.csv", runs)
    write_csv(output / "benchmark_comparison.csv", comparisons)
    write_csv(output / "model_storage.csv", storage_rows)
    if training_runs:
        write_csv(output / "training_run_times.csv", training_times(training_runs))
    matrix = [row for row in runs if row["kind"] == "matrix"]
    required = [row for row in matrix if (row["mode"], row["input_h"], row["input_w"], row["batch_size"]) in
                {("inference", *shape) for shape in config["inference_cases"][:4]}
                | {("training", *shape) for shape in config["training_cases"][:1]}]
    report = dict(priority_cases_pass=all(row["status"] == "SUCCESS" for row in required),
                  matrix_runs={status: sum(row["status"] == status for row in matrix)
                               for status in ("SUCCESS", "OOM", "FAIL", "NOT_RUN")},
                  capacity=read_json(root / "capacity_summary.json"), gpu_scope="device_sampled_peak",
                  cpu_scope="main_process_sampled_rss")
    if followup:
        report["capacity_followup"] = followup
    write_json(output / "summary.json", report)
    print(report, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training-runs", type=Path, nargs="+", default=(),
                        help="顺带汇总已有正式训练段的墙钟、数据和计算耗时")
    args = parser.parse_args()
    summarize(args.input, args.output, args.training_runs)


if __name__ == "__main__":
    main()
