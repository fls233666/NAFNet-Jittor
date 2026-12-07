"""运行有界实验并采样整卡显存，记录命令、退出码与实际用时。"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
import shlex
import subprocess
import time

from artifact_io import write_json

FIELDS = ("timestamp", "memory_used_mib", "memory_total_mib", "utilization_pct", "temperature_c")
QUERY = ["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu,temperature.gpu",
         "--format=csv,noheader,nounits", "--id=0"]


def monitor(output, command, interval_ms):
    """监控单个子进程，整卡采样可能漏掉短暂峰值。"""
    output.mkdir(parents=True, exist_ok=False)
    before = subprocess.check_output(QUERY, text=True).strip().split(",")
    (output / "command.txt").write_text(shlex.join(command) + "\n")
    started = time.perf_counter()
    with ((output / "resource_samples.csv").open("x", encoding="utf-8", newline="") as samples,
          (output / "train.log").open("x", encoding="utf-8") as log,
          (output / "monitor.log").open("x", encoding="utf-8") as monitor_log):
        csv.writer(samples).writerow(FIELDS)
        samples.flush()
        sampler = subprocess.Popen([*QUERY, f"--loop-ms={interval_ms}"], stdout=samples, stderr=monitor_log)
        try:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        finally:
            if sampler.poll() is None:
                sampler.terminate()
            sampler.wait()
    with (output / "resource_samples.csv").open() as samples:
        rows = list(csv.DictReader(samples, skipinitialspace=True))
    elapsed = time.perf_counter() - started
    stamps = [datetime.fromisoformat(row["timestamp"].replace("/", "-")) for row in rows]
    intervals = [(right - left).total_seconds() * 1000 for left, right in zip(stamps, stamps[1:])]
    write_json(output / "process_summary.json", dict(
        exit_code=result.returncode, elapsed_s=elapsed, memory_scope="device_sampled_peak",
        baseline_mib=int(before[1]), total_mib=int(before[2]),
        peak_mib=max((int(row["memory_used_mib"]) for row in rows), default=None),
        sample_count=len(rows), requested_interval_ms=interval_ms,
        mean_interval_ms=sum(intervals) / len(intervals) if intervals else None))
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.interval_ms < 1:
        parser.error("需要命令与正的采样间隔")
    raise SystemExit(monitor(args.output, command, args.interval_ms))


if __name__ == "__main__":
    main()
