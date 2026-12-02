"""验证严格权重载入的错误处理。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import jittor as jt
import numpy as np

from nafnet_jt.checkpoint import assign_parameters, load_weights
from nafnet_jt.models import LayerNorm2d


class CheckpointTests(unittest.TestCase):
    def test_round_trip(self):
        model = LayerNorm2d(2)
        arrays = {"weight": np.array([1.5, 2.0], np.float32),
                  "bias": np.array([-0.0, 0.5], np.float32)}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "weights.pkl"
            jt.save(arrays, str(path))
            load_weights(model, path)
        for name, value in model.named_parameters():
            self.assertEqual(value.numpy().tobytes(), arrays[name].tobytes())

    def test_invalid_parameters_are_rejected_before_assignment(self):
        model = LayerNorm2d(2)
        arrays = {"weight": np.array([1.5, 2.0], np.float32),
                  "bias": np.array([0.5, 0.5], np.float32)}
        for invalid, message in [
            ({"weight": arrays["weight"]}, "参数缺失"),
            (dict(arrays, other=arrays["bias"]), "额外"),
            (dict(arrays, bias=np.zeros(3, np.float32)), "bias"),
            (dict(arrays, bias=np.zeros(2, np.float64)), "bias"),
            (dict(arrays, bias=np.full(2, np.nan, np.float32)), "NaN"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                assign_parameters(model, invalid, "fixture")
        np.testing.assert_array_equal(model.weight.numpy(), np.ones(2, np.float32))
