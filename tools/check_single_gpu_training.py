"""核对 Phase 6 双框架训练、验证范围和逐图评估，输出可复算的汇总。"""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, quantiles

import yaml

from artifact_io import read_json, sha256, write_json


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, items):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def run_pair(case, total, midpoint, count, evidence, runs, initial, limit):
    plan_path = evidence / f"{case}_plan.json"
    plan = read_json(plan_path)
    if len(plan["updates"]) != total or plan["patch_size"] != 256:
        raise ValueError(f"{case}: 共享计划的步数或裁剪尺寸错误")
    expected_steps = list(range(1, total + 1))
    metrics, validations, resources, results = {}, {}, {}, {}
    ids = None
    for framework in ("torch", "jittor"):
        name = f"phase6_{framework}_{case}"
        first, resumed = (runs / f"{name}{suffix}" for suffix in ("", "_resume"))
        first_meta, resumed_meta = (read_json(path / "metadata.json") for path in (first, resumed))
        states = [first_meta, resumed_meta]
        if [state["start_step"] for state in states] != [0, midpoint]:
            raise ValueError(f"{name}: 恢复的全局步数错误")
        if [state["end_step"] for state in states] != [midpoint, total]:
            raise ValueError(f"{name}: 停止步数错误")
        if ids is None:
            ids = first_meta["validation_ids"]
        if (any(state["validation_ids"] != ids for state in states)
                or len(ids) != count or len(set(ids)) != count):
            raise ValueError(f"{name}: 验证子集不一致")

        configs = [yaml.safe_load((run / "config_resolved.yml").read_text()) for run in (first, resumed)]
        for config in configs:
            model = config["model"]
            train = config["train"]
            if (config["experiment"] != dict(seed=42, precision="fp32")
                    or model["width"] != 32 or model["enc_blk_nums"] != [1, 1, 1, 28]
                    or model["middle_blk_num"] != 1 or model["dec_blk_nums"] != [1, 1, 1, 1]
                    or train["grad_clip_norm"] != 0.01 or train["total_steps"] != total):
                raise ValueError(f"{name}: 模型或训练配置错误")
            if framework == "torch":
                if (model["type"] != "NAFNetLocal" or train["scheduler"] != dict(T_max=total, eta_min=1e-7)
                        or train["parameters"] != dict(lr=1e-3, weight_decay=1e-3, betas=[0.9, 0.9], eps=1e-8)):
                    raise ValueError(f"{name}: PyTorch 优化器、调度或模型类型错误")
            elif (model["train_size"] != [1, 3, 256, 256] or config["data"]["patch_size"] != 256
                  or config["data"]["batch_size"] != 1 or train["accumulation_steps"] != 1
                  or (train["learning_rate"], train["weight_decay"], train["betas"], train["epsilon"],
                      train["t_max"], train["eta_min"]) != (1e-3, 1e-3, [0.9, 0.9], 1e-8, total, 1e-7)):
                raise ValueError(f"{name}: Jittor 优化器、调度或 Local 尺寸错误")
        if framework == "torch":
            source = first / f"training_step_{midpoint:06d}.pt"
            final_state = resumed / f"training_step_{total:06d}.pt"
            weights = resumed / f"weights_step_{total:06d}.pth"
            hashes = [state["sample_plan_sha256"] for state in states]
            initial_hash = first_meta["initial_weights_sha256"]
            expected_initial = initial["npz_sha256"]
            saved_resume = resumed_meta["restore_from"]
        else:
            source = first / f"checkpoints/training_step_{midpoint:06d}.pkl"
            final_state = resumed / f"checkpoints/training_step_{total:06d}.pkl"
            weights = resumed / f"checkpoints/weights_step_{total:06d}.pkl"
            hashes = [sha256(run / "sample_plan.json") for run in (first, resumed)]
            initial_hash = first_meta["initial_model_sha256"]
            expected_initial = initial["pkl_sha256"]
            saved_resume = resumed_meta["resume"]
        if (any(value != sha256(plan_path) for value in hashes) or initial_hash != expected_initial
                or Path(saved_resume) != source.resolve() or any(not item.stat().st_size
                                                                for item in (source, final_state, weights))):
            raise ValueError(f"{name}: 权重来源、样本计划或断点不一致")

        logs = rows(first / "train_metrics.csv") + rows(resumed / "train_metrics.csv")
        if [int(row["step"]) for row in logs] != expected_steps:
            raise ValueError(f"{name}: 训练步不连续")
        if [int(row["samples_seen"]) for row in logs] != expected_steps:
            raise ValueError(f"{name}: 累计样本数不连续")
        for row, expected in zip(logs, plan["updates"], strict=True):
            step = int(row["step"])
            if (int(row["epoch"]) != expected["microbatches"][0][0]["epoch"]
                    or ("sample_id" in row and row["sample_id"] != expected["microbatches"][0][0]["image_id"])):
                raise ValueError(f"{name}: 第 {step} 步的样本与计划不一致")
            if not all(math.isfinite(float(row[k])) for k in
                       ("loss", "lr", "grad_norm_before", "grad_norm_after", "step_time_s", "data_time_s")):
                raise ValueError(f"{name}: 第 {step} 步记录的数字非有限")
        val = rows(first / "val_metrics.csv") + rows(resumed / "val_metrics.csv")
        if [int(row["step"]) for row in val] != [0, midpoint, total] or any(
                row["status"] != "SUCCESS" or int(row["images"]) != count
                or not all(math.isfinite(float(row[key])) for key in ("psnr_db", "ssim")) for row in val):
            raise ValueError(f"{name}: 验证步、范围或分数不符")
        metrics[framework], validations[framework] = logs, val
        resources[framework] = [read_json(run / "process_summary.json") for run in (first, resumed)]
        if any(info["exit_code"] != 0 or not info["sample_count"] for info in resources[framework]):
            raise ValueError(f"{name}: 运行失败或无资源样本")
        results[framework] = dict(start_loss_mean=mean(float(row["loss"]) for row in logs[:min(total // 2, 100)]),
                                  end_loss_mean=mean(float(row["loss"]) for row in logs[-min(total // 2, 100):]),
                                  start_psnr_db=float(val[0]["psnr_db"]), start_ssim=float(val[0]["ssim"]),
                                  final_psnr_db=float(val[-1]["psnr_db"]), final_ssim=float(val[-1]["ssim"]),
                                  resumed_from_step=midpoint, checkpoint=final_state.as_posix(),
                                  final_weights=weights.as_posix(),
                                  wall_s=sum(info["elapsed_s"] for info in resources[framework]),
                                  device_sampled_peak_mib=max(info["peak_mib"] for info in resources[framework]))
    losses = []
    for a, b in zip(metrics["torch"], metrics["jittor"], strict=True):
        lr_delta = abs(float(a["lr"]) - float(b["lr"]))
        if lr_delta > limit:
            raise ValueError(f"{case}: 第 {a['step']} 步 LR 超差 {lr_delta}")
        losses.append(dict(case=case, step=a["step"], pytorch_loss=a["loss"], jittor_loss=b["loss"],
                           loss_abs_error=abs(float(a["loss"]) - float(b["loss"])),
                           pytorch_lr=a["lr"], jittor_lr=b["lr"], lr_abs_error=lr_delta))
    validation = [
        dict(case=case, step=a["step"], images=count, pytorch_psnr_db=a["psnr_db"], jittor_psnr_db=b["psnr_db"],
             pytorch_ssim=a["ssim"], jittor_ssim=b["ssim"])
        for a, b in zip(validations["torch"], validations["jittor"], strict=True)
    ]
    loss_deltas = [row["loss_abs_error"] for row in losses]
    return dict(steps=total, initial_kind=initial["kind"], plan_sha256=sha256(plan_path), validation_ids=ids,
                results=results, loss_mean_abs=mean(loss_deltas), loss_max_abs=max(loss_deltas),
                loss_final_window_mean_abs=mean(loss_deltas[-min(total, 100):])), losses, validation


def whole_set(manifest, runs, output):
    """按照测试清单按 ID 核查并比较全部 1,111 张预测。"""
    ids = read_json(manifest)["splits"]["test_full_lmdb"]["pairs"]
    if len(ids) != 1111 or len(set(ids)) != len(ids):
        raise ValueError("预期 1,111 个唯一测试 ID")
    results = {}
    for framework, filename in (("torch", "pytorch_image_metrics.csv"), ("jittor", "jittor_image_metrics.csv")):
        evaluation = runs / f"phase6_{framework}_gopro_resume/evaluation"
        if framework == "torch":
            meta = read_json(evaluation / "pytorch_test_summary.json")
            checkpoint = evaluation.parent / "weights_step_001000.pth"
            verified_hash = meta["checkpoint_sha256"]
            means = meta["mean_metrics"]
        else:
            meta = read_json(evaluation / "metadata.json")
            checkpoint = evaluation.parent / "checkpoints/weights_step_001000.pkl"
            verified_hash = meta["weight_sha256"]
            summary = read_json(evaluation / "summary.json")
            means = {key: summary[f"mean_{key}"] for key in ("psnr", "ssim")}
        if (meta["scope"] != "gopro_full" or meta["images"] != len(ids)
                or meta["scoring"] != "shared_numpy_opencv" or sha256(checkpoint) != verified_hash):
            raise ValueError(f"{framework}: 评估范围、指标口径或最终权重哈希不一致")
        table = rows(evaluation / filename)
        indexed = {row["image_id"]: row for row in table}
        if len(table) != len(ids) or set(indexed) != set(ids):
            raise ValueError(f"{framework}: GoPro 全量 ID 或数量错误")
        if any(row["inference_mode"] != "whole_image" or (row["height"], row["width"]) != ("720", "1280")
               or not all(math.isfinite(float(row[key])) for key in ("psnr", "ssim")) for row in table):
            raise ValueError(f"{framework}: 逐图尺寸、推理方式或分数无效")
        for key in ("psnr", "ssim"):
            if abs(mean(float(row[key]) for row in table) - means[key]) > 1e-12:
                raise ValueError(f"{framework}: 逐图 {key} 均值与汇总不一致")
        results[framework] = indexed
    comparison = []
    for image_id in ids:
        a, b = (results[framework][image_id] for framework in ("torch", "jittor"))
        comparison.append(dict(image_id=image_id, pytorch_psnr=float(a["psnr"]), jittor_psnr=float(b["psnr"]),
                               psnr_abs_error=abs(float(a["psnr"]) - float(b["psnr"])),
                               pytorch_ssim=float(a["ssim"]), jittor_ssim=float(b["ssim"]),
                               ssim_abs_error=abs(float(a["ssim"]) - float(b["ssim"]))))
    write_csv(output / "image_metrics_comparison.csv", comparison)
    report = dict(images=len(ids), inference_mode="whole_image", scoring="shared_numpy_opencv")
    for metric in ("psnr", "ssim"):
        scores = {framework: mean(float(results[framework][image_id][metric]) for image_id in ids)
                  for framework in results}
        differences = [row[f"{metric}_abs_error"] for row in comparison]
        worst_index = max(range(len(differences)), key=differences.__getitem__)
        report[metric] = dict(pytorch=scores["torch"], jittor=scores["jittor"],
                              absolute_mean_difference=abs(scores["torch"] - scores["jittor"]),
                              per_image_mean_abs=mean(differences),
                              per_image_p95_abs=quantiles(differences, n=100, method="inclusive")[94],
                              per_image_max_abs=differences[worst_index],
                              worst_image_id=comparison[worst_index]["image_id"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/baseline/dataset_manifest.json"))
    parser.add_argument("--initial", type=Path,
                        default=Path("artifacts/alignment/phase3/initial_weights.manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-full-evaluation", action="store_true")
    args = parser.parse_args()
    initial = read_json(args.initial)
    if initial["status"] != "PASS" or initial["kind"] != "random_initialization":
        raise ValueError("初始权重转换清单未确认")
    probes = rows(args.evidence / "probe_summary.csv")
    primary = {row["framework"]: row for row in probes
               if row["patch"] == "256" and row["batch"] == "1" and row["status"] == "SUCCESS"}
    if set(primary) != {"torch", "jittor"}:
        raise ValueError("正式配置缺少双方成功的 256×256 探测")
    projected = {framework: float(row["estimated_10000_update_hours"])
                 for framework, row in primary.items()}
    cases, curves, scores = {}, [], []
    for case, total, midpoint, count in (("smoke", 20, 10, 6), ("gopro", 1000, 500, 20)):
        result, loss, validation = run_pair(case, total, midpoint, count, args.evidence, args.runs,
                                            initial, limit=1e-9)
        cases[case] = result
        curves.extend(loss)
        scores.extend(validation)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "train_comparison.csv", curves)
    write_csv(args.output / "validation_comparison.csv", scores)
    report = dict(required_training_status="PASS", runs=cases,
                  selected_config=dict(patch=256, batch=1, accumulation=1, precision="FP32"),
                  reduced_training=dict(status="NOT_RUN", steps=10000, projected_update_hours=projected))
    if args.include_full_evaluation:
        report["full_evaluation"] = whole_set(args.manifest, args.runs, args.output)
    print(report, flush=True)
    write_json(args.output / "summary.json", report)


if __name__ == "__main__":
    main()
