"""运行有界实验并采样整卡显存，记录命令、退出码与实际用时。"""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import os
import shlex
import signal
import subprocess
import time

from artifact_io import write_json

FIELDS = ("timestamp", "memory_used_mib", "memory_total_mib", "utilization_pct", "temperature_c")
QUERY = ["nvidia-smi", "--query-gpu=timestamp,memory.used,memory.total,utilization.gpu,temperature.gpu",
         "--format=csv,noheader,nounits", "--id=0"]


def sample_process_rss(process, output, interval_s, timeout_s):
    """在 WSL 采样主进程 VmRSS，编译器等子进程不计入 RSS。"""
    status = Path("/proc") / str(process.pid) / "status"
    started = time.perf_counter()
    peak = None
    with (output / "rss_samples.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("timestamp_utc", "pid", "rss_mib"))
        while process.poll() is None:
            if timeout_s and time.perf_counter() - started >= timeout_s:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                return peak, 124
            try:
                fields = status.read_text().splitlines()
            except (FileNotFoundError, ProcessLookupError):
                break
            rss = next((int(line.split()[1]) for line in fields if line.startswith("VmRSS:")), None)
            if rss is not None:
                rss_mib = rss / 1024
                peak = rss_mib if peak is None else max(peak, rss_mib)
                writer.writerow((datetime.now(timezone.utc).isoformat(), process.pid, rss_mib))
                stream.flush()
            time.sleep(interval_s)
    return peak, process.wait()


def monitor(output, command, interval_ms, *, sample_rss=False, log_name="train.log", timeout_s=None):
    """监控单个子进程，整卡采样可能漏掉短暂峰值。"""
    output.mkdir(parents=True, exist_ok=False)
    before = subprocess.check_output(QUERY, text=True).strip().split(",")
    (output / "command.txt").write_text(shlex.join(command) + "\n")
    started = time.perf_counter()
    with ((output / "resource_samples.csv").open("x", encoding="utf-8", newline="") as samples,
          (output / log_name).open("x", encoding="utf-8") as log,
          (output / "monitor.log").open("x", encoding="utf-8") as monitor_log):
        csv.writer(samples).writerow(FIELDS)
        samples.flush()
        sampler = subprocess.Popen([*QUERY, f"--loop-ms={interval_ms}"], stdout=samples, stderr=monitor_log)
        try:
            if sample_rss:
                with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True) as process:
                    rss_peak, code = sample_process_rss(process, output, interval_ms / 1000, timeout_s)
            else:
                code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
                rss_peak = None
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
        exit_code=code, elapsed_s=elapsed, memory_scope="device_sampled_peak",
        baseline_utilization_pct=int(before[3]), baseline_temperature_c=float(before[4]),
        cpu_peak_mib=rss_peak, cpu_memory_scope="main_process_sampled_rss" if sample_rss else None,
        baseline_mib=int(before[1]), total_mib=int(before[2]),
        peak_mib=max((int(row["memory_used_mib"]) for row in rows), default=None),
        sample_count=len(rows), requested_interval_ms=interval_ms,
        mean_interval_ms=sum(intervals) / len(intervals) if intervals else None))
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--interval-ms", type=int, default=100)
    parser.add_argument("--sample-rss", action="store_true", help="按相同间隔采样主进程 RSS")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.interval_ms < 1:
        parser.error("需要命令与正的采样间隔")
    raise SystemExit(monitor(args.output, command, args.interval_ms, sample_rss=args.sample_rss))


if __name__ == "__main__":
    main()
