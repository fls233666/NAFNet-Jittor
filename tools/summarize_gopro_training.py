"""核对新 GoPro 训练的样本、步数、验证及完整评估，生成配对图表数据。"""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median, quantiles
import sys

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.artifact_io import read_json, sha256, write_json
from tools.gopro_data import PairedLMDB
from tools.summarize_benchmark import read_csv, write_csv

FRAMEWORKS = ("pytorch", "jittor")
SAMPLE = "GOPR0384_11_00-000001"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def checkpoint_paths(framework, folder, step):
    """返回指定框架同一步的状态和模型权重路径。"""
    if framework == "pytorch":
        return folder / f"training_step_{step:06d}.pt", folder / f"weights_step_{step:06d}.pth"
    directory = folder / "checkpoints"
    return directory / f"training_step_{step:06d}.pkl", directory / f"weights_step_{step:06d}.pkl"


def read_training(framework, segments, evidence, config, plan, plan_hash, initial, validation_ids):
    """读完整训练段，检查初值、样本游标、全局步及固定验证集。"""
    total = config["train"]["total_steps"]
    batch = config["data"]["batch_size"]
    val_interval = config["logging"]["validation_every"]
    check(bool(segments), "需要训练分段记录")
    train_rows, val_rows, resources = [], [], []
    previous = None
    for i, (folder, monitor) in enumerate(segments):
        saved = read_json(folder / "metadata.json")
        resolved = yaml.safe_load((folder / "config_resolved.yml").read_text())
        check(saved["validation_ids"] == validation_ids, f"{folder}: 固定验证集不匹配")
        actual_model = resolved["model"]
        for name in ("width", "enc_blk_nums", "middle_blk_num", "dec_blk_nums"):
            check(actual_model[name] == config["model"][name], f"{folder}: NAFNet 模型配置 {name} 不符")
        training = config["train"]
        check(saved["framework"] == framework, f"{folder}: 训练框架不符")
        if framework == "pytorch":
            options = saved["optimizer"]
            check((options["lr"], options["betas"], options["eps"], options["weight_decay"],
                   saved["grad_clip_norm"], saved["scheduler"]["eta_min"], saved["seed"]) ==
                  (training["learning_rate"], training["betas"], training["epsilon"], training["weight_decay"],
                   training["grad_clip_norm"], training["eta_min"], config["experiment"]["seed"]),
                  f"{folder}: 优化器或种子参数不匹配")
            actual_plan = saved["sample_plan_sha256"]
            resume = saved["restore_from"]
            init = saved["initial_weights_sha256"]
            batch_size, accum, patch = (saved[k] for k in ("batch_size", "accumulation_steps", "patch_size"))
            schedule = saved["scheduler"]["T_max"]
        else:
            check(resolved["train"] == {**training, "initial_weights": str(
                  (config["_config_dir"] / training["initial_weights"]).resolve())}
                  and resolved["experiment"] == config["experiment"]
                  and actual_model["train_size"] == config["model"]["train_size"], f"{folder}: Jittor 训练配置变更")
            actual_plan = resolved["data"]["sample_plan_sha256"]
            resume = saved["resume"]
            init = saved.get("initial_model_sha256")
            batch_size, accum, patch = (resolved["data"]["batch_size"], resolved["train"]["accumulation_steps"],
                                        resolved["data"]["patch_size"])
            schedule = resolved["train"]["t_max"]
            check(sha256(folder / "sample_plan.json") == actual_plan, f"{folder}: 训练计划副本变更")
        check((actual_plan, batch_size, accum, patch, schedule) == (plan_hash, batch, 1, 256, total)
              and saved["precision"] == "fp32", f"{folder}: 训练配置或计划哈希不匹配")
        if i == 0:
            key = "npz_sha256" if framework == "pytorch" else "pkl_sha256"
            check(init == initial[key] and saved["start_step"] == 0 and resume is None, f"{folder}: 初值错误")
        else:
            midpoint = len(train_rows)
            check(saved["start_step"] == midpoint and midpoint < saved["end_step"] <= total
                  and Path(resume).resolve() == checkpoint_paths(framework, previous, midpoint)[0].resolve(),
                  f"{folder}: 恢复断点、步数或训练终点不符")
        new_rows = read_csv(folder / "train_metrics.csv")
        check([int(row["step"]) for row in new_rows] == list(range(saved["start_step"] + 1, saved["end_step"] + 1)),
              f"{folder}: 更新步缺失或重复")
        train_rows.extend(new_rows)
        val_rows.extend(read_csv(folder / "val_metrics.csv"))
        process = read_json(evidence / monitor / "process_summary.json")
        check(process["exit_code"] == 0 and process["memory_scope"] == "device_sampled_peak"
              and process["cpu_memory_scope"] == "main_process_sampled_rss", f"{monitor}: 运行或资源采样异常")
        resources.append(process)
        previous = folder

    expected_steps = list(range(1, total + 1))
    check([int(r["step"]) for r in train_rows] == expected_steps, f"{framework}: 未完整训练")
    check([int(r["step"]) for r in val_rows] == list(range(0, total + 1, val_interval)),
          f"{framework}: 固定子集验证未完成")
    for row, update in zip(train_rows, plan["updates"], strict=True):
        step = int(row["step"])
        samples, = update["microbatches"]
        check(update["step"] == step and len(samples) == batch and int(row["samples_seen"]) == step * batch
              and int(row["epoch"]) == samples[-1]["epoch"], f"{framework}: 样本计划步 {step} 不匹配")
        if framework == "pytorch":
            check(row["sample_id"].split(",") == [sample["image_id"] for sample in samples],
                  f"{framework}: 图片顺序不符，step {step}")
        check(all(math.isfinite(float(row[k])) for k in ("loss", "lr", "step_time_s", "data_time_s",
                                                        "grad_norm_before", "grad_norm_after")),
              f"{framework}: 非有限训练记录，step {step}")
    for row in val_rows:
        check(row["status"] == "SUCCESS" and int(row["images"]) == len(validation_ids)
              and all(math.isfinite(float(row[k])) for k in ("psnr_db", "ssim")), f"{framework}: 验证结果异常")
    state, weights = checkpoint_paths(framework, segments[-1][0], total)
    return train_rows, val_rows, dict(
        final_loss=float(train_rows[-1]["loss"]), final_val_psnr_db=float(val_rows[-1]["psnr_db"]),
        final_val_ssim=float(val_rows[-1]["ssim"]), final_lr=float(train_rows[-1]["lr"]),
        training_wall_s=sum(p["elapsed_s"] for p in resources),
        data_s=sum(float(row["data_time_s"]) for row in train_rows),
        update_s=sum(float(row["step_time_s"]) for row in train_rows),
        validation_s=sum(float(row["eval_time_s"]) for row in val_rows),
        gpu_peak_mib=max(p["peak_mib"] for p in resources),
        gpu_baseline_mib=[p["baseline_mib"] for p in resources],
        cpu_peak_mib=max(p["cpu_peak_mib"] for p in resources),
        weights_path=str(weights), weights_bytes=weights.stat().st_size, weights_sha256=sha256(weights),
        state_path=str(state), state_bytes=state.stat().st_size, state_sha256=sha256(state))


def evaluation_folder(evidence, framework):
    """定位通过的全量评估，兼容旧实验和安全重试产生的新目录。"""
    completed = evidence / f"{framework}_evaluation_completed.json"
    if completed.is_file():
        return evidence / read_json(completed)["directory"]
    return evidence / f"{framework}_evaluation"


def evaluation(evidence, artifact, ids, models):
    """复算两份全量逐图指标并核对模型哈希。"""
    tables = {}
    for framework in FRAMEWORKS:
        folder = evaluation_folder(evidence, framework)
        if framework == "pytorch":
            saved = read_json(folder / "pytorch_test_summary.json")
            means = saved["mean_metrics"]
            digest = saved["checkpoint_sha256"]
        else:
            saved = read_json(folder / "metadata.json")
            result = read_json(folder / "summary.json")
            means = dict(psnr=result["mean_psnr"], ssim=result["mean_ssim"])
            digest = saved["weight_sha256"]
        check(saved["scope"] == "gopro_full" and saved["images"] == len(ids)
              and digest == models[framework]["weights_sha256"] and saved["scoring"] == "shared_numpy_opencv",
              f"{folder}: 权重哈希、数据范围或指标口径不符")
        rows = read_csv(folder / f"{framework}_image_metrics.csv")
        indexed = {row["image_id"]: row for row in rows}
        check(len(indexed) == len(rows) == len(ids) and set(indexed) == set(ids),
              f"{folder}: 缺图、重图或 ID 不匹配")
        check(all((r["height"], r["width"], r["inference_mode"]) == ("720", "1280", "whole_image")
                  and all(math.isfinite(float(r[k])) for k in ("psnr", "ssim")) for r in rows),
              f"{folder}: 非整图或非有限指标")
        for key in ("psnr", "ssim"):
            check(abs(mean(float(row[key]) for row in rows) - means[key]) <= 1e-12, f"{folder}: 均值不符")
        models[framework]["evaluation"] = means
        tables[framework] = indexed
    comparison = []
    for image_id in ids:
        record = {"image_id": image_id}
        for key in ("psnr", "ssim"):
            a, b = (float(tables[fw][image_id][key]) for fw in FRAMEWORKS)
            record.update({f"pytorch_{key}": a, f"jittor_{key}": b, f"{key}_abs_error": abs(a-b)})
        comparison.append(record)
    write_csv(artifact / "image_metrics_comparison.csv", comparison)
    report = {}
    for key in ("psnr", "ssim"):
        values = [row[f"{key}_abs_error"] for row in comparison]
        report[key] = dict(mean_abs=mean(values), p95_abs=quantiles(values, n=100, method="inclusive")[94],
                           max_abs=max(values), max_abs_image_id=ids[values.index(max(values))])
    return report


def summarize(config_path, evidence, runs, artifact):
    """发布经检查的 Loss、学习率、验证及资源数据。"""
    config = yaml.safe_load(config_path.read_text())
    total, batch = config["train"]["total_steps"], config["data"]["batch_size"]
    val_count, patch = config["data"]["validation_images"], config["data"]["patch_size"]
    plan_path = evidence / "sample_plan.json"
    plan, plan_hash = read_json(plan_path), sha256(plan_path)
    check(len(plan["updates"]) == total and plan["patch_size"] == patch, "样本计划结构不符")
    base = config_path.resolve().parent
    config["_config_dir"] = base
    manifest = read_json(base / config["data"]["manifest"])
    ids = manifest["splits"]["test_full_lmdb"]["pairs"]
    train_ids = set(manifest["splits"]["train_512_lmdb"]["pairs"])
    check(len(ids) == len(set(ids)) == 1111 and not set(ids) & train_ids, "训练、测试清单不符")
    initial = read_json((base / config["train"]["initial_weights"]).with_suffix(".manifest.json"))
    curves, validations, results = {}, {}, {}
    for framework in FRAMEWORKS:
        alias = "torch" if framework == "pytorch" else "jt"
        name = f"gopro_batch4_{framework}"
        history = evidence / f"{framework}_segments.json"
        if history.is_file():
            segments = [(runs / item["run_id"], item["monitor"]) for item in read_json(history)]
        else:
            segments = ((runs / name, f"{alias}_start"), (runs / f"{name}_resume", f"{alias}_resume"))
        curves[framework], validations[framework], results[framework] = read_training(
            framework, segments, evidence, config, plan, plan_hash, initial, ids[:val_count])

    loss_rows = []
    for a, b in zip(*(curves[fw] for fw in FRAMEWORKS), strict=True):
        rate_diff = abs(float(a["lr"]) - float(b["lr"]))
        check(rate_diff <= 1e-9, f"第 {a['step']} 步: 学习率对齐超差")
        loss_rows.append(dict(case="gopro", step=a["step"], pytorch_loss=a["loss"], jittor_loss=b["loss"],
                              loss_abs_error=abs(float(a["loss"]) - float(b["loss"])),
                              pytorch_lr=a["lr"], jittor_lr=b["lr"], lr_abs_error=rate_diff))
    validation_rows = [dict(case="gopro", step=a["step"], images=val_count, pytorch_psnr_db=a["psnr_db"],
                            jittor_psnr_db=b["psnr_db"], pytorch_ssim=a["ssim"], jittor_ssim=b["ssim"])
                       for a, b in zip(*(validations[fw] for fw in FRAMEWORKS), strict=True)]
    artifact.mkdir(parents=True, exist_ok=False)
    write_csv(artifact / "train_comparison.csv", loss_rows)
    write_csv(artifact / "validation_comparison.csv", validation_rows)
    eval_gap = evaluation(evidence, artifact, ids, results)
    for framework, result in results.items():
        first, last = curves[framework][:100], curves[framework][-100:]
        result.update(first_100_loss=mean(float(r["loss"]) for r in first),
                      last_100_loss=mean(float(r["loss"]) for r in last),
                      median_update_s=median(float(r["step_time_s"]) for r in curves[framework]),
                      training_images_per_s=batch * total / result["training_wall_s"])
    write_csv(artifact / "model_storage.csv", [
        dict(framework=fw, theoretical_fp32_bytes=initial["parameters"] * 4,
             weight_checkpoint_bytes=results[fw]["weights_bytes"], training_checkpoint_bytes=results[fw]["state_bytes"])
        for fw in FRAMEWORKS])
    sample_dir = artifact / "restoration"
    sample_dir.mkdir()
    dataset = base / config["data"]["root"] / "test"
    with PairedLMDB(dataset / "input.lmdb", dataset / "target.lmdb") as images:
        blur, gt = images.read(SAMPLE)
    for label, pixels in (("blur", blur), ("sharp", gt)):
        check(cv2.imwrite(str(sample_dir / f"{label}.png"), pixels), f"保存 {label} 失败")
    for framework in FRAMEWORKS:
        source = evaluation_folder(evidence, framework) / "restored" / f"{SAMPLE}.png"
        image = cv2.imread(str(source))
        check(image is not None and image.shape == blur.shape, f"{source}: 恢复图不完整")
        with (sample_dir / f"{framework}.png").open("xb") as stream:
            stream.write(source.read_bytes())
    diffs = [float(r["loss_abs_error"]) for r in loss_rows]
    write_json(artifact / "summary.json", dict(status="PASS", steps=total, batch_size=batch, patch=patch,
             sample_count=total * batch, train_crops=len(train_ids), validation_ids=ids[:val_count], test_images=len(ids),
             config_sha256=sha256(config_path), plan_sha256=plan_hash, frameworks=results,
             loss_mean_abs=mean(diffs), loss_last_100_mean_abs=mean(diffs[-100:]),
             loss_max_abs=max(diffs), loss_max_abs_step=1 + diffs.index(max(diffs)), full_image_gap=eval_gap))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.config, args.evidence, args.runs, args.output)


if __name__ == "__main__":
    main()
