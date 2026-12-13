"""校验训练图表，并将新实验的结果、图和日志发布到仓库文档目录。"""

import argparse
import csv
from pathlib import Path
from shutil import copyfile

from PIL import Image

from artifact_io import read_json, sha256
from plot_gopro_training import TRAINING_FIGURES
from report_sources import FIGURE_SOURCES

ROOT = Path(__file__).resolve().parents[1]
README_START = "<!-- gopro-extended-results -->"
README_END = "<!-- /gopro-extended-results -->"


def rows(path, count):
    with path.open(newline="", encoding="utf-8") as stream:
        entries = list(csv.DictReader(stream))
    if len(entries) != count:
        raise ValueError(f"{path}: 需要 {count} 条数据，实际 {len(entries)}")
    return entries


def replace_section(path, section):
    """只替换新实验的 README 摘要，保留已有实验和复现文档。"""
    text = path.read_text(encoding="utf-8")
    if text.count(README_START) != 1 or text.count(README_END) != 1:
        raise ValueError(f"{path}: 找不到唯一的训练结果区域")
    start = text.index(README_START) + len(README_START)
    end = text.index(README_END, start)
    updated = f"{text[:start]}\n\n{section}\n\n{text[end:]}"
    temporary = path.with_suffix(".pending")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(updated)
    temporary.replace(path)


def readme_section(report, destination):
    """生成经复算的最终指标和全部训练图链接。"""
    link = destination.relative_to(ROOT).as_posix()
    pytorch, jittor = (report["frameworks"][key] for key in ("pytorch", "jittor"))
    a, b = pytorch["evaluation"], jittor["evaluation"]
    count, batch, patch = report["steps"], report["batch_size"], report["patch"]
    title = f"GoPro 完整训练 · batch={batch}、{count:,} 步"
    val_count = len(report["validation_ids"])
    samples_per_update = report["sample_count"] // count
    use_epoch_view = (samples_per_update > 0 and report["train_crops"] > 0
                      and report["train_crops"] % samples_per_update == 0
                      and count >= 2 * (report["train_crops"] // samples_per_update))
    if use_epoch_view:
        loss_caption = ("每张 Loss 图的上半部分显示 1,000 步后向移动平均与完整 epoch 的均值，"
                        "下半部分保留每一步的原始 Loss。")
    else:
        loss_caption = "Loss 图的浅线为原始记录，深线为 100 步移动平均。"
    text = f"""## {title}

两框架使用相同的随机初值和样本计划，FP32，裁剪 {patch}×{patch}，各累计处理 {report['sample_count']:,} 个样本。训练过程中在同一组 {val_count} 张整图上验证，结束后分别评估全部 {report['test_images']:,} 张 GoPro 测试图。以下指标均来自本次训练。 [训练和评估复核]({link}/metrics/summary.json)

| 指标 | PyTorch | Jittor |
| --- | ---: | ---: |
| 最终固定验证 PSNR | {pytorch['final_val_psnr_db']:.4f} dB | {jittor['final_val_psnr_db']:.4f} dB |
| 全量整图 PSNR | {a['psnr']:.6f} dB | {b['psnr']:.6f} dB |
| 全量整图 SSIM | {a['ssim']:.8f} | {b['ssim']:.8f} |
| 训练墙钟（含验证、保存和续训） | {pytorch['training_wall_s']/3600:.2f} h | {jittor['training_wall_s']/3600:.2f} h |
| 采样整卡显存峰值 | {pytorch['gpu_peak_mib']:,} MiB | {jittor['gpu_peak_mib']:,} MiB |

两框架的全量平均 PSNR 相差 **{abs(a['psnr']-b['psnr']):.5f} dB**。最后 100 步 Loss 的平均绝对差为 {report['loss_last_100_mean_abs']:.5f}。{loss_caption} [训练 CSV]({link}/metrics/train_comparison.csv) · [验证 CSV]({link}/metrics/validation_comparison.csv) · [全量逐图 CSV]({link}/metrics/image_metrics_comparison.csv) · [图表来源]({link}/figures/figure_manifest.json) · [分段日志]({link}/logs/)

同一指标的两张图使用相同的横纵轴范围。

![PyTorch GoPro 训练 Loss 与趋势]({link}/figures/train_loss_pytorch.png)

![Jittor GoPro 训练 Loss 与趋势]({link}/figures/train_loss_jittor.png)

![PyTorch 固定验证集 PSNR]({link}/figures/val_psnr_pytorch.png)

![Jittor 固定验证集 PSNR]({link}/figures/val_psnr_jittor.png)

<details>
<summary>训练差值、SSIM、学习率、耗时、空间占用和恢复样例</summary>

![训练 Loss 绝对差]({link}/figures/training_loss_difference.png)

![PyTorch 固定验证集 SSIM]({link}/figures/val_ssim_pytorch.png)

![Jittor 固定验证集 SSIM]({link}/figures/val_ssim_jittor.png)

![PyTorch 学习率]({link}/figures/learning_rate_pytorch.png)

![Jittor 学习率]({link}/figures/learning_rate_jittor.png)

![完整训练耗时及分项]({link}/figures/training_run_time.png)

![整卡显存及主进程内存]({link}/figures/training_run_memory.png)

![最终 checkpoint 大小]({link}/figures/model_storage.png)

![两套最终权重恢复的同一张 GoPro 整图]({link}/figures/restoration_comparison.png)

</details>

[完整图表目录]({link}/figures/)包含本次复训图，以及按原始实验数据重新导出的短程、算子和独立 Benchmark 图。"""
    return title, text


def publish(evidence, results, figures, destination, artifacts):
    """通过来源哈希和完整性检查后更新 README。"""
    report = read_json(results / "summary.json")
    if report["status"] != "PASS" or report["test_images"] != 1111:
        raise ValueError("需要已核验的双框架全量评估")
    steps = report["steps"]
    rows(results / "train_comparison.csv", steps)
    rows(results / "image_metrics_comparison.csv", report["test_images"])

    figure_manifest = read_json(figures / "figure_manifest.json")
    if figure_manifest["missing"] or set(figure_manifest["figures"]) != set(FIGURE_SOURCES) | set(TRAINING_FIGURES):
        raise ValueError("图表或来源未齐全")
    sources = {"figures/figure_manifest.json": figures / "figure_manifest.json"}
    for name, entry in figure_manifest["figures"].items():
        path = figures / name
        if sha256(path) != entry["sha256"]:
            raise ValueError(f"{path}: PNG 哈希不一致")
        for source, digest in entry["sources"].items():
            if sha256(artifacts / source) != digest:
                raise ValueError(f"{name}: 源数据哈希不一致 {source}")
        with Image.open(path) as image:
            image.verify()
        sources[f"figures/{name}"] = path
    if (figures / "restoration_error.npy").is_file():
        # 原始恢复误差数组留在实验产物中，文档保留可直接查看的 PNG。
        print(f"[EVIDENCE] {figures / 'restoration_error.npy'}", flush=True)
    for path in sorted(results.iterdir()):
        if path.is_file():
            sources[f"metrics/{path.name}"] = path
    sources["logs/exit_codes.log"] = evidence / "exit_codes.log"
    sources["metrics/inputs.json"] = evidence / "inputs.json"
    for framework in ("pytorch", "jittor"):
        history = evidence / f"{framework}_segments.json"
        sources[f"metrics/{history.name}"] = history
        for entry in read_json(history):
            path = evidence / entry["monitor"]
            for name in ("train.log", "command.txt", "process_summary.json"):
                sources[f"logs/{entry['monitor']}/{name}"] = path / name
    destination.mkdir(parents=True, exist_ok=True)
    for name, source in sources.items():
        target = destination / name
        if target.exists():
            if sha256(target) != sha256(source):
                raise ValueError(f"{target}: 已存在不同的数据")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)
    title, section = readme_section(report, destination)
    replace_section(ROOT / "README.md", section)

    link = destination.relative_to(ROOT).as_posix()
    entry_title = f"## {title}"
    for document, prefix in ((ROOT / "TASKS.md", ""), (ROOT / "reports/migration_report.md", "../")):
        if entry_title not in document.read_text(encoding="utf-8"):
            with document.open("a", encoding="utf-8") as stream:
                stream.write(f"\n{entry_title}\n\n"
                             f"两框架各完成 {steps:,} 次更新，均完成 1,111 张 GoPro 整图评估。"
                             f" [训练验收]({prefix}{link}/metrics/summary.json)"
                             f" · [逐图比较]({prefix}{link}/metrics/image_metrics_comparison.csv)"
                             f" · [图表来源]({prefix}{link}/figures/figure_manifest.json)\n")
    print(f"[PASS] {steps:,} 步结果和 {len(figure_manifest['figures'])} 张图已发布到 {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("evidence", "results", "figures", "destination"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    publish(args.evidence, args.results, args.figures, args.destination.resolve(), args.artifacts)


if __name__ == "__main__":
    main()
