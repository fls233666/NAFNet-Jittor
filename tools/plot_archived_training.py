"""从归档 CSV 重绘 100、1,000 和 5,000 步的双框架拆分曲线。"""

import argparse
from pathlib import Path

from plot_results import STYLES, plt
from artifact_io import sha256, write_json
from compare_alignment import read_csv
from plot_gopro_training import split_curve

ROOT = Path(__file__).resolve().parents[1]
DOCS = Path("docs/experiments")
ARCHIVE = DOCS / "archived_training"
ALIGNMENT = DOCS / "metrics/loss_alignment.csv"
SCHEDULER = ARCHIVE / "data/scheduler_alignment.csv"
VALIDATION = ARCHIVE / "data/validation_alignment.csv"


def full_run(root):
    train = root / "train_comparison.csv"
    validation = root / "validation_comparison.csv"
    return {
        "train_loss": (train, "case", "gopro", None),
        "learning_rate": (train, "case", "gopro", None),
        "val_psnr": (validation, "case", "gopro", None),
        "val_ssim": (validation, "case", "gopro", None),
    }


EXPERIMENTS = {
    "fixed_patch_100": ("fixed patch, 64×64, batch 1, 100 updates", 100, {
        "train_loss": (ALIGNMENT, "case_id", "fixed", None),
        "learning_rate": (SCHEDULER, "case_id", "fixed", None),
    }),
    "sample_plan_1000": ("shared plan, 128×128, batch 1, 1,000 updates", 1000, {
        "train_loss": (ALIGNMENT, "case_id", "gopro", None),
        "learning_rate": (SCHEDULER, "case_id", "gopro", None),
        "val_psnr": (VALIDATION, None, None, "psnr"),
        "val_ssim": (VALIDATION, None, None, None),
    }),
    "training_1000": ("256×256, batch 1, 1,000 updates", 1000, full_run(DOCS / "metrics")),
    "training_5000": ("256×256, batch 4, 5,000 updates", 5000, full_run(DOCS / "gopro_batch4/metrics")),
}


def render(output):
    """导出每对图和可追溯的源 CSV 哈希。"""
    output.mkdir(parents=True, exist_ok=False)
    index = {}
    for experiment, (title, steps, metrics) in EXPERIMENTS.items():
        folder = output / experiment
        folder.mkdir()
        for name, (source, field, key, column) in metrics.items():
            rows = [row for row in read_csv(ROOT / source) if field is None or row[field] == key]
            expected = ([500, 1000] if experiment == "sample_plan_1000"
                        else list(range(0, steps + 1, 500))) if name.startswith("val_") else list(range(1, steps + 1))
            if [int(row["step"]) for row in rows] != expected:
                raise ValueError(f"{experiment}/{name}: 步号与原实验不符")
            desc = f"{title}, {rows[0]['images']} fixed images" if name.startswith("val_") else title
            for framework, *_ in STYLES:
                target = folder / f"{name}_{framework}.png"
                figure = split_curve(rows, name, framework, desc, STYLES, column=column,
                                     smoothing=0 if steps == 100 else 100)
                try:
                    figure.savefig(target, dpi=300, facecolor="white")
                finally:
                    plt.close(figure)
                index[str(target.relative_to(output))] = {
                    "sha256": sha256(target), "source": str(source), "source_sha256": sha256(ROOT / source)
                }
    write_json(output / "figure_manifest.json", {"dpi": 300, "figures": index})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    render(parser.parse_args().output)
