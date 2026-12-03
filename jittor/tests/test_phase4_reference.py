"""用独立 PyTorch 进程导出的 NumPy fixture 核对 GPU 训练组件。"""

import os
from pathlib import Path
import unittest

import jittor as jt
import numpy as np

from nafnet_jt.losses import PSNRLoss
from nafnet_jt.runtime import configure_cuda
from nafnet_jt.training import AdamW, CosineSchedule, clip_gradients


class Phase4ReferenceTests(unittest.TestCase):
    def test_pytorch_reference(self):
        path = os.environ.get("NAFNET_PHASE4_REFERENCE")
        if not path:
            self.skipTest("NAFNET_PHASE4_REFERENCE 未设置")
        arch = os.environ.get("NAFNET_JITTOR_CUDA_ARCH")
        previous_cuda = jt.flags.use_cuda
        self.addCleanup(setattr, jt.flags, "use_cuda", previous_cuda)
        configure_cuda(int(arch) if arch else None)

        with np.load(Path(path), allow_pickle=False) as source:
            x = jt.array(source["prediction"])
            loss = PSNRLoss()(x, jt.array(source["target"]).stop_grad())
            loss_gap = abs(loss.item() - float(source["loss"]))
            self.assertLessEqual(loss_gap, 1e-4)
            np.testing.assert_allclose(jt.grad(loss, x).numpy(), source["loss_grad"], rtol=1e-6)
            print(f"PSNRLoss absolute difference: {loss_gap:.9g}", flush=True)
            params = [jt.array(1.0), jt.array(-0.5)]
            opt = AdamW(params, lr=0.001, betas=(0.9, 0.9), eps=1e-8, weight_decay=0.001)
            schedule = CosineSchedule(0.001, 4, 1e-7)
            errors = {"weights": 0.0, "delta": 0.0, "m": 0.0, "v": 0.0, "lr": 0.0}
            for index, (grads, limit) in enumerate(zip(source["gradients"], source["limits"])):
                with self.subTest(step=index + 1):
                    before = np.array([p.item() for p in params])
                    opt.lr = schedule.lr_at(index + 1)
                    opt.zero_grad()
                    loss = jt.array(0.0).stop_grad()
                    for p, grad in zip(params, grads):
                        if np.isnan(grad):
                            p.stop_grad()
                        else:
                            p.start_grad()
                            loss = loss + p * float(grad)
                    opt.backward(loss)
                    started_grads = [p.opt_grad(opt).item() if not p.is_stop_grad() else np.nan for p in params]
                    norm_before, norm_after = clip_gradients(opt, None if np.isnan(limit) else float(limit))
                    clipped_grads = [p.opt_grad(opt).item() if not p.is_stop_grad() else np.nan for p in params]
                    np.testing.assert_allclose(started_grads, source["grads_before"][index], atol=1e-8)
                    np.testing.assert_allclose(clipped_grads, source["grads_after"][index], atol=1e-8)
                    np.testing.assert_allclose([norm_before, norm_after],
                                               [source["norm_before"][index], source["norm_after"][index]], atol=1e-7)
                    opt.step()
                    expected_steps = source["steps"][index]
                    np.testing.assert_array_equal(opt.parameter_steps, expected_steps)
                    group = opt.param_groups[0]
                    weights = np.array([p.item() for p in params])
                    outcomes = dict(weights=weights, delta=weights - before, lr=opt.lr,
                                    m=[m.item() for m in group["m"]], v=[v.item() for v in group["values"]])
                    for key, value in outcomes.items():
                        gap = float(np.max(np.abs(value - source[key][index])))
                        errors[key] = max(errors[key], gap)
                        self.assertLessEqual(gap, 1e-9 if key == "lr" else 1e-6, key)
            print(f"AdamW and cosine max absolute differences: {errors}", flush=True)
