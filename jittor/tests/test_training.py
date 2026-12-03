"""Phase 4 的数据、目标函数、优化器和续训回归测试。"""

from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest

import cv2
import jittor as jt
from jittor import nn
import lmdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from nafnet_jt.checkpoint import restore_training_checkpoint, save_training_checkpoint
from nafnet_jt.data import read_microbatches, save_fixture, validate_plan
from nafnet_jt.losses import PSNRLoss
from nafnet_jt.training import AdamW, CosineSchedule, clip_gradients, train_update
from tools.gopro_data import PairedLMDB, load_fixture, make_plan, transform_pair


class DataTests(unittest.TestCase):
    def test_transform_crop_and_rgb(self):
        image = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
        sample = dict(image_id="sample", top=1, left=2, hflip=True, vflip=True, transpose=True)
        inp, target = transform_pair(image, image + 3, sample, 2)
        expected = np.stack([
            [image[2, 3], image[1, 3]],
            [image[2, 2], image[1, 2]],
        ])[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255
        np.testing.assert_array_equal(inp, expected)
        np.testing.assert_allclose(target - inp, 3 / 255, atol=2e-8)
        self.assertEqual(inp.dtype, np.float32)
        self.assertTrue(inp.flags.c_contiguous)
        with self.assertRaisesRegex(ValueError, "sample"):
            transform_pair(image, image, dict(sample, left=4), 2)

    def test_fixture_roundtrip_with_accumulation(self):
        image = np.arange(24, dtype=np.float32).reshape(2, 3, 2, 2) / 24
        batches = [(image, image / 2), (image / 3, image / 4)]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "first_update.npz"
            save_fixture(path, batches)
            for actual, expected in zip(load_fixture(path), batches, strict=True):
                np.testing.assert_array_equal(actual, expected)
            legacy_path = Path(temp) / "legacy.npz"
            np.savez(legacy_path, input=image, target=image / 2)
            np.testing.assert_array_equal(load_fixture(legacy_path)[0], batches[0])

    def test_lmdb_plan_repeat_and_hash(self):
        with TemporaryDirectory() as temp:
            paths = [Path(temp) / name for name in ("input", "target")]
            for index, path in enumerate(paths):
                lmdb_env = lmdb.open(str(path), map_size=2**20)
                with lmdb_env.begin(write=True) as txn:
                    for number in range(3):
                        image = np.arange(48, dtype=np.uint8).reshape(4, 4, 3) + 16 * number + index
                        ok, png = cv2.imencode(".png", image)
                        self.assertTrue(ok)
                        txn.put(f"image{number}".encode(), png.tobytes())
                lmdb_env.close()
            ids = ["image0", "image1", "image2"]
            options = dict(patch_size=2, batch_size=1, accumulation_steps=2, steps=2,
                           seed=42, use_flip=True, use_rot=True)
            with PairedLMDB(*paths) as dataset:
                plan = make_plan(dataset, ids, **options)
                self.assertEqual(plan, make_plan(dataset, ids, **options))
                validate_plan(plan, options, dict(total_steps=2, **options), ids)
                images = [s for update in plan["updates"] for batch in update["microbatches"] for s in batch]
                self.assertEqual({s["image_id"] for s in images[:3]}, set(ids))
                self.assertEqual([s["epoch"] for s in images], [1, 1, 1, 2])
                batches = read_microbatches(dataset, plan["updates"][0], 2)
                self.assertEqual(batches[0][0].shape, (1, 3, 2, 2))
                images[0]["target_sha256"] = "invalid"
                with self.assertRaisesRegex(ValueError, "sample plan"):
                    read_microbatches(dataset, plan["updates"][0], 2)
                with self.assertRaisesRegex(ValueError, "missing"):
                    dataset.read("missing")


class TinyRestorer(nn.Module):
    def __init__(self):
        self.scale = jt.array(np.array([[[[0.9]], [[1.1]], [[0.8]]]], dtype=np.float32))
        self.dropout = nn.Dropout(0.25)

    def execute(self, image):
        return self.dropout(image) * self.scale


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.flags = jt.flag_scope(use_cuda=0)
        self.flags.__enter__()
        self.addCleanup(self.flags.__exit__, None, None, None)

    @staticmethod
    def optimizer(parameters):
        return AdamW(parameters, lr=0.001, betas=(0.9, 0.9), eps=1e-8, weight_decay=0.001)

    def test_loss_per_image_and_raw_values(self):
        prediction = np.array([0.02, 1.4], dtype=np.float32).reshape(2, 1, 1, 1)
        target = np.array([0.0, 0.1], dtype=np.float32).reshape(2, 1, 1, 1)
        x = jt.array(prediction)
        loss = PSNRLoss()(x, jt.array(target).stop_grad())
        difference = prediction.astype(np.float64) - target
        mse = (difference ** 2).reshape(2)
        scale = 10 / np.log(10)
        self.assertAlmostEqual(loss.item(), scale * np.log(mse + 1e-8).mean(), places=5)
        expected_grad = scale * difference / (mse + 1e-8).reshape(2, 1, 1, 1)
        np.testing.assert_allclose(jt.grad(loss, x).numpy(), expected_grad, rtol=1e-6)
        self.assertAlmostEqual(PSNRLoss()(x, x).item(), -80.0, places=5)

    def test_schedule_including_final_index(self):
        schedule = CosineSchedule(0.001, 4, 1e-7)
        expected = [0.001, 0.0008535680352542146, 0.00050005, 0.00014653196474578547, 1e-7]
        np.testing.assert_allclose([schedule.lr_at(step) for step in range(1, 6)], expected, atol=1e-12, rtol=0)
        with self.assertRaises(ValueError):
            schedule.lr_at(0)

    def test_adamw_zero_missing_tiny_and_clipped_gradients(self):
        params = [jt.array(1.0), jt.array(-0.5)]
        optimizer = self.optimizer(params)
        expected = [1.0, -0.5]
        moments = [[0.0, 0.0], [0.0, 0.0]]
        steps = [0, 0]
        for values, limit in [((0.0, None), None), ((1e-10, 0.002), 0.01),
                              ((0.5, -0.4), 0.01), ((None, 0.0), None), ((-0.008, 0.04), None)]:
            loss = jt.array(0.0).stop_grad()
            gradients = [value for value in values if value is not None]
            total_norm = np.linalg.norm(gradients)
            factor = min(1, limit / (total_norm + 1e-6)) if limit is not None else 1
            for p, value in zip(params, values):
                if value is None:
                    p.stop_grad()
                else:
                    p.start_grad()
                    loss = loss + (p * value).sum()
            optimizer.zero_grad()
            optimizer.backward(loss)
            before, after = clip_gradients(optimizer, limit)
            self.assertAlmostEqual(before, total_norm, places=7)
            self.assertAlmostEqual(after, total_norm * factor, places=7)
            optimizer.step()
            for i, grad in enumerate(values):
                if grad is not None:
                    grad *= factor
                    steps[i] += 1
                    m = moments[i][0] = 0.9 * moments[i][0] + 0.1 * grad
                    v = moments[i][1] = 0.9 * moments[i][1] + 0.1 * grad * grad
                    correction = 1 - 0.9 ** steps[i]
                    expected[i] = expected[i] * (1 - 1e-6) - 0.001 * m / correction / (np.sqrt(v / correction) + 1e-8)
                self.assertAlmostEqual(params[i].item(), expected[i], places=6)
                self.assertAlmostEqual(optimizer.param_groups[0]["m"][i].item(), moments[i][0], places=7)
                self.assertAlmostEqual(optimizer.param_groups[0]["values"][i].item(), moments[i][1], places=7)
            self.assertEqual(optimizer.parameter_steps, steps)
        self.assertEqual(optimizer.n_step, 5)

    def test_adamw_all_frozen_consumes_update_once(self):
        param = jt.array(1.0).stop_grad()
        optimizer = self.optimizer([param])
        optimizer.backward(param.sum())
        optimizer.step()
        self.assertEqual(optimizer.n_step, 1)
        self.assertEqual(optimizer.parameter_steps, [0])
        self.assertEqual(param.item(), 1.0)
        with self.assertRaisesRegex(RuntimeError, "backward"):
            optimizer.step()

    def test_accumulation_weights_unequal_batches(self):
        image = np.random.default_rng(7).random((3, 3, 2, 2), dtype=np.float32)
        target = image * np.float32(0.5)
        results = []
        for batches in [[(image, target)], [(image[:1], target[:1]), (image[1:], target[1:])]]:
            model = TinyRestorer()
            model.dropout = nn.Identity()
            optimizer = self.optimizer(model.parameters())
            result = train_update(model, optimizer, PSNRLoss(), batches, 0.001, None, 42, 1)
            self.assertEqual(optimizer.n_step, 1)
            self.assertEqual(optimizer.parameter_steps, [1])
            results.append((model.scale.numpy(), result["loss"], optimizer.param_groups[0]["m"][0].numpy()))
        for direct, accumulated in zip(*results):
            np.testing.assert_allclose(direct, accumulated, rtol=1e-6, atol=2e-7)

    def test_resume_includes_rng_and_future_updates(self):
        image = np.random.default_rng(17).random((2, 3, 3, 4), dtype=np.float32)
        batch = [(image, image * np.float32(0.6))]
        schedule = CosineSchedule(0.001, 4, 1e-7)
        config = dict(experiment=dict(seed=42), model={}, data={}, train=dict(total_steps=4))

        def run(model, opt, steps):
            return [train_update(model, opt, PSNRLoss(), batch, schedule.lr_at(step), 0.01, 42, step)["loss"]
                    for step in steps]

        model = TinyRestorer().train()
        opt = self.optimizer(model.parameters())
        run(model, opt, (1, 2))
        with TemporaryDirectory() as temp:
            state = save_training_checkpoint(Path(temp), model, opt, schedule, 2, 2, config)
            python_next, numpy_next = random.random(), np.random.random()
            expected_losses = run(model, opt, (3, 4))
            resumed = TinyRestorer().train()
            resumed_opt = self.optimizer(resumed.parameters())
            self.assertEqual(restore_training_checkpoint(state, resumed, resumed_opt, schedule, config), (2, 2))
            self.assertEqual(random.random(), python_next)
            self.assertEqual(np.random.random(), numpy_next)
            self.assertEqual(run(resumed, resumed_opt, (3, 4)), expected_losses)
            self.assertEqual(opt.n_step, resumed_opt.n_step)
            self.assertEqual(opt.parameter_steps, resumed_opt.parameter_steps)
            self.assertEqual(opt.lr, resumed_opt.lr)
            np.testing.assert_array_equal(model.scale.numpy(), resumed.scale.numpy())
            for key in ("m", "values"):
                np.testing.assert_array_equal(opt.param_groups[0][key][0].numpy(),
                                              resumed_opt.param_groups[0][key][0].numpy())
