# 归档训练曲线

图表来自已完成的 GoPro 实验。每个指标分别绘制 PyTorch 和 Jittor，两张图使用相同的横纵轴范围。100 步的固定裁剪图展示逐步 Loss，其他训练 Loss 图同时加入过去 100 步的移动平均。

| 实验 | Loss（PyTorch / Jittor） | 学习率（PyTorch / Jittor） | 验证 PSNR（PyTorch / Jittor） | 验证 SSIM（PyTorch / Jittor） |
| --- | --- | --- | --- | --- |
| 固定裁剪 100 步，64×64，batch=1 | [PyTorch](figures/fixed_patch_100/train_loss_pytorch.png) / [Jittor](figures/fixed_patch_100/train_loss_jittor.png) | [PyTorch](figures/fixed_patch_100/learning_rate_pytorch.png) / [Jittor](figures/fixed_patch_100/learning_rate_jittor.png) | 无验证记录 | 无验证记录 |
| 共享样本计划 1,000 步，128×128，batch=1 | [PyTorch](figures/sample_plan_1000/train_loss_pytorch.png) / [Jittor](figures/sample_plan_1000/train_loss_jittor.png) | [PyTorch](figures/sample_plan_1000/learning_rate_pytorch.png) / [Jittor](figures/sample_plan_1000/learning_rate_jittor.png) | [PyTorch](figures/sample_plan_1000/val_psnr_pytorch.png) / [Jittor](figures/sample_plan_1000/val_psnr_jittor.png) | [PyTorch](figures/sample_plan_1000/val_ssim_pytorch.png) / [Jittor](figures/sample_plan_1000/val_ssim_jittor.png) |
| 正式训练 1,000 步，256×256，batch=1 | [PyTorch](figures/training_1000/train_loss_pytorch.png) / [Jittor](figures/training_1000/train_loss_jittor.png) | [PyTorch](figures/training_1000/learning_rate_pytorch.png) / [Jittor](figures/training_1000/learning_rate_jittor.png) | [PyTorch](figures/training_1000/val_psnr_pytorch.png) / [Jittor](figures/training_1000/val_psnr_jittor.png) | [PyTorch](figures/training_1000/val_ssim_pytorch.png) / [Jittor](figures/training_1000/val_ssim_jittor.png) |
| 正式训练 5,000 步，256×256，batch=4 | [PyTorch](figures/training_5000/train_loss_pytorch.png) / [Jittor](figures/training_5000/train_loss_jittor.png) | [PyTorch](figures/training_5000/learning_rate_pytorch.png) / [Jittor](figures/training_5000/learning_rate_jittor.png) | [PyTorch](figures/training_5000/val_psnr_pytorch.png) / [Jittor](figures/training_5000/val_psnr_jittor.png) | [PyTorch](figures/training_5000/val_ssim_pytorch.png) / [Jittor](figures/training_5000/val_ssim_jittor.png) |

图表清单记录了源 CSV 和图像的 SHA256。 [图表清单](figures/figure_manifest.json) · [绘图脚本](../../../tools/plot_archived_training.py)

```bash
python tools/plot_archived_training.py --output artifacts/archived_training_figures
```
