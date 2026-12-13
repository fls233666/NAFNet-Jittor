"""顺序执行 GoPro 长跑。每段保留退出码，失败时从上一个完整分段重试。"""

import argparse
from pathlib import Path
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from artifact_io import read_json, sha256, write_json
from monitor_resources import monitor
from summarize_gopro_training import checkpoint_paths

SAMPLE = "GOPR0384_11_00-000001"


def run_recorded(evidence, label, command, log_name="train.log"):
    """保留原始日志和资源采样，返回进程退出码。"""
    print(f"[START] {label}", flush=True)
    code = monitor(evidence / label, [str(arg) for arg in command], 100, sample_rss=True, log_name=log_name)
    with (evidence / "exit_codes.log").open("a", encoding="utf-8") as stream:
        print(label, code, file=stream)
    print(f"[END] {label} code={code}", flush=True)
    return code


def paths(config_path, runs):
    """解析 YAML 相对路径，并把新实验的运行目录指向独立位置。"""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    for group, key in (("data", "manifest"), ("data", "root"), ("train", "initial_weights")):
        config[group][key] = str((config_path.parent / config[group][key]).resolve())
    config["logging"]["run_root"] = str(runs)
    return config


def wait_for_plan(path, seconds):
    """等待独立准备进程产出完整计划，生成中出现的不完整 JSON 会继续等待。"""
    deadline = time.monotonic() + seconds
    while True:
        if path.is_file():
            try:
                return read_json(path)
            except ValueError:
                pass
        if time.monotonic() >= deadline:
            raise TimeoutError(f"样本计划未准备完成 {path}")
        time.sleep(15)


def train_pair(args, config, resolved_path, plan):
    """按固定步数分段训练，两边都加载相同初值并使用同一计划。"""
    dataset = Path(config["data"]["root"])
    manifest = config["data"]["manifest"]
    train, logs = config["train"], config["logging"]
    total = train["total_steps"]
    checkpoints = range(args.segment_steps, total + 1, args.segment_steps)
    for framework, interpreter in (("pytorch", args.pytorch), ("jittor", args.jittor)):
        history_path = args.evidence / f"{framework}_segments.json"
        history = read_json(history_path) if history_path.is_file() else []
        for end in checkpoints:
            if any(item["end_step"] == end for item in history):
                continue
            resume = None
            if history:
                previous = history[-1]
                resume, _ = checkpoint_paths(framework, args.runs / previous["run_id"], previous["end_step"])
            for _ in range(2):
                label = f"{framework}_updates_{end:06d}"
                for attempt in range(1, 100):
                    run_id = f"{label}_attempt_{attempt}"
                    if not (args.evidence / run_id).exists() and not (args.runs / run_id).exists():
                        break
                else:
                    raise RuntimeError(f"{label}: 尝试次数超出")
                output = args.runs / run_id
                if framework == "pytorch":
                    command = [
                        interpreter, "-u", "tools/pytorch_reference/train_reference.py",
                        "--sample-plan", plan, "--train-input", dataset / "train/blur_crops.lmdb",
                        "--train-target", dataset / "train/sharp_crops.lmdb",
                        "--initial-weights", args.torch_initial, "--steps", total, "--schedule-steps", train["t_max"],
                        "--max-steps", end, "--snapshot-step", 0, "--checkpoint-every", logs["checkpoint_every"],
                        "--validation-root", dataset / "test", "--manifest", manifest,
                        "--validation-images", config["data"]["validation_images"],
                        "--validation-every", logs["validation_every"], "--validate-start", "--output", output,
                    ]
                else:
                    command = [
                        interpreter, "-u", "jittor/train.py", "--config", resolved_path, "--sample-plan", plan,
                        "--run-id", run_id, "--max-steps", end,
                    ]
                if resume:
                    command.extend(("--resume", resume))
                if run_recorded(args.evidence, run_id, command) == 0:
                    state, weights = checkpoint_paths(framework, output, end)
                    if not state.is_file() or not weights.is_file() or not state.stat().st_size or not weights.stat().st_size:
                        raise ValueError(f"{framework} 第 {end} 步的 checkpoint 不完整")
                    history.append(dict(run_id=run_id, monitor=run_id, end_step=end))
                    staging = history_path.with_suffix(".pending")
                    if staging.exists():
                        raise FileExistsError(staging)
                    write_json(staging, history)
                    staging.replace(history_path)
                    break
                time.sleep(45)
            else:
                raise RuntimeError(f"{framework} 第 {end} 步分段失败，见 {args.evidence}/exit_codes.log")

        if (args.evidence / f"{framework}_evaluation_completed.json").exists():
            continue
        _, weights = checkpoint_paths(framework, args.runs / history[-1]["run_id"], total)
        evaluation = args.evidence / f"{framework}_evaluation"
        name = f"{framework}_evaluation_resources"
        for attempt in range(1, 100):
            if not evaluation.exists() and not (args.evidence / name).exists():
                break
            evaluation = args.evidence / f"{framework}_evaluation_retry_{attempt}"
            name = f"{framework}_evaluation_resources_retry_{attempt}"
        else:
            raise RuntimeError(f"{framework}: 没有可用的评估输出目录")
        command = [interpreter, "-u"]
        if framework == "pytorch":
            command += ["tools/pytorch_reference/evaluate.py", "--checkpoint", weights,
                        "--input-dir", dataset / "test/input.lmdb", "--target-dir", dataset / "test/target.lmdb",
                        "--backend", "lmdb", "--scope", "gopro_full", "--common-metrics"]
        else:
            command += ["jittor/evaluate.py", "--weights", weights, "--dataset", dataset / "test",
                        "--manifest", manifest]
        command += ["--save-image-id", SAMPLE, "--output", evaluation]
        if run_recorded(args.evidence, name, command):
            raise RuntimeError(f"{framework}: 评估失败，见 {args.evidence / name}")
        write_json(args.evidence / f"{framework}_evaluation_completed.json", dict(
            directory=evaluation.name, weights_sha256=sha256(weights)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "evidence", "runs", "pytorch", "jittor"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--torch-initial", type=Path, default=Path("artifacts/baseline/initial_weights.npz"))
    parser.add_argument("--segment-steps", type=int, default=3000)
    args = parser.parse_args()
    for key in ("config", "evidence", "runs", "pytorch", "jittor", "torch_initial"):
        setattr(args, key, getattr(args, key).absolute())
    config = paths(args.config, args.runs)
    total = config["train"]["total_steps"]
    if (args.segment_steps < 1 or total % args.segment_steps
            or args.segment_steps % config["logging"]["validation_every"]):
        parser.error("分段步数须整除总步数，并与验证间隔对齐")
    args.evidence.mkdir(parents=True, exist_ok=True)
    plan = args.evidence / "sample_plan.json"
    planned = wait_for_plan(plan, 10800)
    if len(planned["updates"]) != total or planned["patch_size"] != config["data"]["patch_size"]:
        raise ValueError("样本计划步数或裁剪大小与配置不符")
    del planned
    resolved = args.evidence / "config_resolved.yml"
    if resolved.is_file():
        if yaml.safe_load(resolved.read_text(encoding="utf-8")) != config:
            raise ValueError("再次运行时的解析配置发生变更")
    else:
        with resolved.open("x", encoding="utf-8") as stream:
            yaml.safe_dump(config, stream, sort_keys=False)
        write_json(args.evidence / "inputs.json", dict(config_sha256=sha256(args.config), plan_sha256=sha256(plan)))
    train_pair(args, config, resolved, plan)


if __name__ == "__main__":
    main()
