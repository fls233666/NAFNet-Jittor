"""复算 Phase 5 的逐张量误差、逐步 Loss 和学习率验收。"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import yaml

from artifact_io import read_json, sha256, write_json


def write_csv(path, rows):
    """写入新的 CSV，保留先前验收结果。"""
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: value if value is not None else "N/A" for key, value in row.items()})


def read_csv(path):
    """读取已有的训练记录。"""
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def stats(reference, candidate):
    """使用 float64 计算误差，零范数时返回无定义余弦。"""
    if (reference.shape != candidate.shape or reference.dtype != candidate.dtype
            or not np.isfinite(reference).all() or not np.isfinite(candidate).all()):
        raise ValueError("参考与候选张量的 shape、dtype 或有限性不一致")
    a = reference.astype(np.float64).ravel()
    b = candidate.astype(np.float64).ravel()
    difference = b - a
    aa = float(np.sum(a * a))
    bb = float(np.sum(b * b))
    cosine = float(np.sum(a * b)) / math.sqrt(aa * bb) if aa and bb else None
    return dict(mae=float(np.abs(difference).mean()), max_abs=float(np.abs(difference).max()),
                relative_l2=float(np.sqrt(np.sum(difference * difference))) / max(math.sqrt(aa), 1e-12),
                cosine=cosine, reference_max_abs=float(np.abs(a).max()))


def threshold_for(stage, reference, candidate, measured, config):
    """按预先配置的规则判定单个比较项。"""
    maximum, relative, cosine = (measured[key] for key in ("max_abs", "relative_l2", "cosine"))
    if stage == "output":
        limits = config["network_output"]
        return measured["mae"] <= limits["mae"] and maximum <= limits["max_abs"], limits
    if stage in ("grad_before", "grad_after"):
        limits = config["gradient"]
        if measured["reference_max_abs"] <= limits["near_zero_reference_max_abs"]:
            return maximum <= limits["near_zero_error_max_abs"], dict(max_abs=limits["near_zero_error_max_abs"])
        return relative <= limits["relative_l2"] and cosine is not None and cosine >= limits["cosine"], dict(
            relative_l2=limits["relative_l2"], cosine=limits["cosine"])
    if stage == "delta":
        limits = config["update"]
        if measured["reference_max_abs"] <= limits["near_zero_reference_max_abs"]:
            return maximum <= limits["max_abs"], dict(max_abs=limits["max_abs"])
        return maximum <= limits["max_abs"] and relative <= limits["relative_l2"], dict(
            max_abs=limits["max_abs"], relative_l2=limits["relative_l2"])
    if stage in ("m", "v"):
        limits = config["optimizer_moment"]
        return bool(np.allclose(candidate, reference, **limits)), limits
    if stage in ("norm_before", "norm_after", "clip_coefficient"):
        limits = config["operator"]
        return bool(np.allclose(candidate, reference, **limits)), limits
    limits = {"loss": config["loss"]["max_abs"], "lr": config["scheduler"]["max_abs"]}
    tolerance = limits.get(stage, 0)
    return maximum <= tolerance, dict(max_abs=tolerance)


def snapshots(experiment, left, right, config):
    """读取同一个实验的第 1、10 步，保留全部参数条目及失败的第一个张量。"""
    results = []
    for step in (1, 10):
        name = f"update_{step:04d}.npz"
        with (np.load(left / name, allow_pickle=False) as a, np.load(right / name, allow_pickle=False) as b):
            if set(a.files) != set(b.files):
                raise ValueError(f"{experiment} step {step}: missing={set(a.files) - set(b.files)}, "
                                 f"extra={set(b.files) - set(a.files)}")
            for key in a.files:
                stage, _, parameter = key.partition(".")
                reference, candidate = a[key], b[key]
                measured = stats(reference, candidate)
                passed, threshold = threshold_for(stage, reference, candidate, measured, config)
                notes = "reference gradient is zero" if stage.startswith("grad_") and not measured["reference_max_abs"] else ""
                results.append(dict(test_id=f"{experiment}:{step}:{key}", stage=stage, case_id=experiment,
                                    step=step, tensor_name=parameter or key, shape=reference.shape,
                                    dtype=str(reference.dtype), **measured, threshold=threshold,
                                    status="PASS" if passed else "FAIL", notes=notes))
    return results


def record_short(proof, root, config, initial):
    """核对已完成的步序和验证集，并按每一步保存跨框架误差。"""
    losses, rates, validations, summary = [], [], [], {}
    for name, steps in (("fixed", 100), ("gopro", 1000)):
        torch_run = root / f"phase5_torch_{name}"
        jittor_run = root / f"phase5_jittor_{name}"
        torch_meta = read_json(torch_run / "metadata.json")
        jittor_meta = read_json(jittor_run / "metadata.json")
        jittor_config = yaml.safe_load((jittor_run / "config_resolved.yml").read_text())
        train = jittor_config["train"]
        if (initial["status"] != "PASS" or initial["kind"] != "random_initialization"
                or initial["npz_sha256"] != torch_meta["initial_weights_sha256"]
                or initial["pkl_sha256"] != jittor_meta["initial_model_sha256"]):
            raise ValueError(f"{name}: 初始权重与已核对的转换清单不一致")
        if (torch_meta["dtype"] != "float32" or jittor_meta["precision"] != "fp32"
                or torch_meta["batch_size"] != jittor_config["data"]["batch_size"]
                or torch_meta["patch_size"] != jittor_config["data"]["patch_size"]
                or torch_meta["accumulation_steps"] != train["accumulation_steps"]
                or torch_meta["steps"] != train["total_steps"]
                or torch_meta["seed"] != jittor_config["experiment"]["seed"]
                or torch_meta["grad_clip_norm"] != train["grad_clip_norm"]
                or torch_meta["optimizer"] != dict(lr=train["learning_rate"], eps=train["epsilon"],
                                                    betas=train["betas"], weight_decay=train["weight_decay"])
                or torch_meta["scheduler"] != dict(T_max=train["t_max"], eta_min=train["eta_min"])):
            raise ValueError(f"{name}: 双框架训练配置不一致")
        plan_path = jittor_run / "sample_plan.json"
        if (sha256(plan_path) != torch_meta["sample_plan_sha256"]
                or torch_meta["validation_ids"] != jittor_meta["validation_ids"]):
            raise ValueError(f"{name}: 两框架使用了不同的样本计划或验证子集")
        plan = read_json(plan_path)
        torch_rows = read_csv(torch_run / "train_metrics.csv")
        jittor_rows = read_csv(jittor_run / "train_metrics.csv")
        expected_steps = list(range(1, steps + 1))
        if any([int(row["step"]) for row in rows] != expected_steps for rows in (torch_rows, jittor_rows)):
            raise ValueError(f"{name}: 训练步数不一致，预期 {steps}")
        absolute = []
        for a, b, update in zip(torch_rows, jittor_rows, plan["updates"], strict=True):
            expected_id = update["microbatches"][0][0]["image_id"]
            if a["sample_id"] != expected_id:
                raise ValueError(f"{name} step {a['step']}: PyTorch 样本 ID 与计划不符")
            torch_loss, jittor_loss, torch_lr, jittor_lr = map(float, (a["loss"], b["loss"], a["lr"], b["lr"]))
            if not all(map(math.isfinite, (torch_loss, jittor_loss, torch_lr, jittor_lr))):
                raise ValueError(f"{name} step {a['step']}: Loss 或 LR 非有限")
            loss_gap = abs(jittor_loss - torch_loss)
            lr_gap = abs(jittor_lr - torch_lr)
            absolute.append(loss_gap)
            losses.append(dict(case_id=name, step=a["step"], sample_id=expected_id, pytorch_loss=torch_loss,
                               jittor_loss=jittor_loss, abs_error=loss_gap))
            rates.append(dict(case_id=name, step=a["step"], pytorch_lr=torch_lr, jittor_lr=jittor_lr,
                              abs_error=lr_gap, status="PASS" if lr_gap <= config["scheduler"]["max_abs"] else "FAIL"))

        val_torch, val_jittor = (read_csv(path / "val_metrics.csv") for path in (torch_run, jittor_run))
        final_psnr_gap = None
        if name == "gopro":
            expected = [(500, 20), (1000, 20)]
            for table in (val_torch, val_jittor):
                if [(int(row["step"]), int(row["images"])) for row in table] != expected:
                    raise ValueError(f"{name}: 验证步数、样本数或范围不符")
        for a, b in zip(val_torch, val_jittor, strict=True):
            torch_psnr, jittor_psnr, torch_ssim, jittor_ssim = map(
                float, (a["psnr_db"], b["psnr_db"], a["ssim"], b["ssim"]))
            if (a["status"] != "SUCCESS" or b["status"] != "SUCCESS"
                    or a["split"] != b["split"] or a["subset_id"] != b["subset_id"]
                    or not all(map(math.isfinite, (torch_psnr, jittor_psnr, torch_ssim, jittor_ssim)))):
                raise ValueError(f"{name} step {a['step']}: 验证元数据或指标无效")
            final_psnr_gap = abs(jittor_psnr - torch_psnr)
            validations.append(dict(step=a["step"], images=a["images"], pytorch_psnr=torch_psnr,
                                    jittor_psnr=jittor_psnr, psnr_abs_error=final_psnr_gap,
                                    pytorch_ssim=torch_ssim, jittor_ssim=jittor_ssim,
                                    ssim_abs_error=abs(jittor_ssim - torch_ssim)))
        window = min(config["short_train"]["final_window"], steps)
        final_mean = float(np.mean(absolute[-window:]))
        summary[name] = dict(steps=steps, plan_sha256=sha256(plan_path),
                             loss_mean_abs=float(np.mean(absolute)), loss_max_abs=max(absolute),
                             loss_max_abs_step=int(np.argmax(absolute)) + 1,
                             final_window=window, final_window_mean_abs=final_mean,
                             final_psnr_abs=final_psnr_gap)
        if name == "gopro":
            summary[name]["observation_target_met"] = (final_mean <= config["short_train"]["loss_mean_abs_target"]
                                                        and final_psnr_gap <= config["short_train"]["psnr_abs_target"])
    write_csv(proof / "loss_alignment.csv", losses)
    write_csv(proof / "scheduler_alignment.csv", rates)
    write_csv(proof / "validation_alignment.csv", validations)
    return summary, all(row["status"] == "PASS" for row in rates)


def compare_resume(framework, run, resumed, continuous_state, resumed_state, config):
    """核对独立进程从 step 50 恢复之后的状态和每一步记录。"""
    start, end = 50, 100
    before = [row for row in read_csv(run / "train_metrics.csv") if int(row["step"]) > start]
    after = read_csv(resumed / "train_metrics.csv")
    expected = list(range(start + 1, end + 1))
    if any([int(row["step"]) for row in rows] != expected for rows in (before, after)):
        raise ValueError(f"{framework}: 续训步序不连续")
    if continuous_state["step"] != end or resumed_state["step"] != end:
        raise ValueError(f"{framework}: 末尾断点步数错误")
    for key in ("schedule", "cursor", "random"):
        if continuous_state[key] != resumed_state[key]:
            raise ValueError(f"{framework}: 续训后的 {key} 不一致")
    losses = [(float(a["loss"]), float(b["loss"])) for a, b in zip(before, after, strict=True)]
    rates = [(float(a["lr"]), float(b["lr"])) for a, b in zip(before, after, strict=True)]
    if not np.isfinite(losses).all() or not np.isfinite(rates).all():
        raise ValueError(f"{framework}: 续训后的 Loss 或 LR 非有限")
    loss_gap, lr_gap = [float(np.abs(np.diff(series, axis=1)).max()) for series in (losses, rates)]
    maxima, worst = {}, {}
    for group in ("parameters", "m", "v"):
        left, right = continuous_state[group], resumed_state[group]
        if left.keys() != right.keys() or len(left) != 664:
            raise ValueError(f"{framework}: 续训后 {group} 的参数清单不一致")
        gaps = {name: stats(value, right[name])["max_abs"] for name, value in left.items()}
        worst[group] = max(gaps, key=gaps.get)
        maxima[group] = gaps[worst[group]]
    actual_steps = continuous_state["parameter_steps"]
    if (actual_steps.keys() != continuous_state["parameters"].keys() or
            actual_steps != resumed_state["parameter_steps"] or set(actual_steps.values()) != {end}):
        raise ValueError(f"{framework}: AdamW 参数更新次数不一致")
    bounds = config["resume"]
    passed = (loss_gap <= bounds["loss_max_abs"] and lr_gap <= config["scheduler"]["max_abs"]
              and maxima["parameters"] <= bounds["parameter_max_abs"]
              and max(maxima["m"], maxima["v"]) <= bounds["moment_max_abs"])
    return dict(framework=framework, status="PASS" if passed else "FAIL", start_step=start, end_step=end,
                compared_parameters=len(actual_steps), loss_max_abs=loss_gap, lr_max_abs=lr_gap,
                state_max_abs=maxima, worst_tensor=worst)


def verify_snapshots(experiments):
    """打印和返回各类快照的通过数和首个失败项。"""
    summaries = {}
    for experiment, rows in experiments.items():
        failed = [row for row in rows if row["status"] != "PASS"]
        summary = dict(comparisons=len(rows), failed=len(failed), first_failed=failed[0] if failed else None)
        for stage in ("output", "loss", "grad_before", "grad_after", "delta", "m", "v"):
            matching = [row for row in rows if row["stage"] == stage]
            summary[f"{stage}_max_abs"] = max(row["max_abs"] for row in matching)
        summaries[experiment] = summary
        print(experiment, summary)
    return summaries


def run(args):
    """生成 Phase 5 对照表和验收摘要。"""
    config = yaml.safe_load(args.config.read_text())
    experiments = {
        "block": snapshots("block", args.reference / "torch_block", args.reference / "jittor_block", config),
        "width32": snapshots("width32", args.runs / "phase5_torch_fixed", args.runs / "phase5_jittor_fixed", config),
    }
    if args.jittor_resume_snapshots:
        experiments["width32_resume"] = snapshots("width32_resume", args.runs / "phase5_torch_fixed",
                                                   args.jittor_resume_snapshots, config)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [row for group in experiments.values() for row in group]
    for filename, stages in [
        ("gradient_alignment.csv", {"grad_before", "grad_after", "norm_before", "norm_after", "clip_coefficient"}),
        ("optimizer_alignment.csv", {"delta", "m", "v", "step", "lr"}),
        ("forward_loss_alignment.csv", {"input", "target", "output", "loss"}),
    ]:
        write_csv(args.output / filename, [row for row in rows if row["stage"] in stages])
    for name, stages in [
        ("gradient_alignment.log", {"grad_before", "grad_after", "norm_before", "norm_after", "clip_coefficient"}),
        ("optimizer_alignment.log", {"delta", "m", "v", "step", "lr"}),
        ("loss_alignment.log", {"output", "loss"}),
    ]:
        with (args.output / name).open("x", encoding="utf-8") as stream:
            for experiment, group in experiments.items():
                for stage in sorted(stages):
                    for step in (1, 10):
                        found = [row for row in group if row["stage"] == stage and row["step"] == step]
                        bad = [row for row in found if row["status"] != "PASS"]
                        print(experiment, stage, "step", step, "count", len(found), "failed", len(bad),
                              "max_abs", max(row["max_abs"] for row in found),
                              "first_failed", bad[0]["tensor_name"] if bad else "none", file=stream)
    snapshot_summary = verify_snapshots(experiments)
    short, lr_passed = record_short(args.output, args.runs, config, read_json(args.initial_manifest))
    resume = dict(torch=read_json(args.reference / "torch_resume.json"),
                  jittor=read_json(args.jittor_resume_report or args.reference / "jittor_resume.json"))
    passed = (lr_passed and all(item["failed"] == 0 for item in snapshot_summary.values())
              and short["gopro"]["observation_target_met"]
              and all(item["status"] == "PASS" for item in resume.values()))
    report = dict(status="PASS" if passed else "FAIL", snapshots=snapshot_summary, short_train=short,
                  scheduler_pass=lr_passed, resume=resume, thresholds_sha256=sha256(args.config))
    write_json(args.output / "summary.json", report)
    with (args.output / "short_train_alignment.log").open("x", encoding="utf-8") as stream:
        for name, result in short.items():
            print(name, result, file=stream)
        print("scheduler_pass", lr_passed, file=stream)
        print("resume", resume, file=stream)
        print("overall", report["status"], file=stream)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--config", type=Path, default=Path("configs/alignment.yml"))
    parser.add_argument("--initial-manifest", type=Path,
                        default=Path("artifacts/alignment/phase3/initial_weights.manifest.json"))
    parser.add_argument("--jittor-resume-report", type=Path,
                        help="使用指定的 Jittor 续训复验 JSON")
    parser.add_argument("--jittor-resume-snapshots", type=Path,
                        help="额外核对 Jittor 续训配置下的第 1、10 步")
    parser.add_argument("--output", type=Path, required=True)
    raise SystemExit(0 if run(parser.parse_args()) else 1)


if __name__ == "__main__":
    main()
