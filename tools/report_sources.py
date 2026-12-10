"""正式迁移报告的已验收实验与图表来源。"""

from pathlib import Path

ALIGNMENT = Path("alignment/phase5/final")
FORWARD = Path("alignment/phase3/final/forward_ordered")
TRAINING = Path("alignment/phase6/final")
BENCHMARK_RUN = Path("benchmark/rtx5060_fp32_20261207")
BENCHMARK = BENCHMARK_RUN / "final"
RESTORATION = Path("alignment/phase6/restoration/GOPR0384_11_00-000001")

FIGURE_SOURCES = {
    "train_loss.png": [TRAINING / "train_comparison.csv"],
    "loss_alignment.png": [ALIGNMENT / "loss_alignment.csv"],
    "loss_difference.png": [ALIGNMENT / "loss_alignment.csv"],
    "val_psnr.png": [TRAINING / "validation_comparison.csv"],
    "val_ssim.png": [TRAINING / "validation_comparison.csv"],
    "learning_rate.png": [TRAINING / "train_comparison.csv", ALIGNMENT / "scheduler_alignment.csv"],
    "layer_error.png": [FORWARD / "layer_alignment.csv", FORWARD / "forward_summary.json"],
    "gradient_error.png": [ALIGNMENT / "gradient_alignment.csv"],
    **{name: [BENCHMARK / "benchmark_summary.csv", BENCHMARK_RUN / "config_resolved.json"] for name in (
        "inference_time.png", "training_time.png", "throughput.png", "inference_gpu_memory.png",
        "training_gpu_memory.png", "cpu_memory.png", "cold_start.png")},
    "model_storage.png": [BENCHMARK / "model_storage.csv"],
    "restoration_comparison.png": [RESTORATION / f"{name}.png" for name in ("blur", "sharp", "torch", "jittor")],
}
