"""用 Phase 5 逐步 CSV 绘制两种训练方案的 Loss 与差值。"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from compare_alignment import read_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True, help="包含 loss_alignment.csv 的对齐目录")
    args = parser.parse_args()
    rows = read_csv(args.artifacts / "loss_alignment.csv")
    experiments = [("fixed", "Fixed GoPro patch · 100 updates"), ("gopro", "GoPro sample plan · 1,000 updates")]
    for filename, show_difference in (("loss_alignment.png", False), ("loss_difference.png", True)):
        figure, axes = plt.subplots(2, 1, figsize=(8.3, 6.4), layout="constrained")
        for axis, (case, title) in zip(axes, experiments, strict=True):
            group = [row for row in rows if row["case_id"] == case]
            steps = [int(row["step"]) for row in group]
            if not steps or steps != list(range(1, len(steps) + 1)):
                raise ValueError(f"{case}: CSV 缺少更新步")
            if show_difference:
                axis.plot(steps, [float(row["abs_error"]) for row in group], color="#6A3991", linewidth=0.9)
                axis.set_yscale("symlog", linthresh=1e-6)
                axis.set_ylabel("Absolute loss difference")
            else:
                axis.plot(steps, [float(row["pytorch_loss"]) for row in group],
                          color="#2166AC", linewidth=1.0, label="PyTorch")
                axis.plot(steps, [float(row["jittor_loss"]) for row in group],
                          color="#C34A13", linewidth=0.9, linestyle="--", label="Jittor")
                axis.legend(loc="best", ncols=2)
                axis.set_ylabel("PSNR loss")
            axis.set_title(title, loc="left")
            axis.set_xlabel("Optimizer update")
            axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
            axis.grid(True, alpha=0.23)
            axis.margins(x=0.01)
        with (args.artifacts / filename).open("xb") as stream:
            figure.savefig(stream, format="png", dpi=300, facecolor="white")
        plt.close(figure)


if __name__ == "__main__":
    main()
