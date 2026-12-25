import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data import BagOfWords, build_dataset, train_test_split
from src.lora import LoRAClassifier, LoRALinear, accuracy, train_lora


class TestLoRA(unittest.TestCase):
    def test_adapter_shapes(self):
        m = LoRALinear(in_features=50, out_features=4, r=4, alpha=8.0)
        self.assertEqual(m.A.shape, (50, 4))
        self.assertEqual(m.B.shape, (4, 4))
        self.assertEqual(m.delta_w().shape, (50, 4))
        self.assertEqual(m.scaling, 2.0)

    def test_zero_init_delta(self):
        # B starts at zero, so adapted model == base model at init.
        m = LoRALinear(20, 3, r=2, alpha=4.0)
        self.assertTrue(np.allclose(m.delta_w(), 0.0))
        x = np.random.default_rng(0).normal(size=(5, 20))
        self.assertTrue(np.allclose(m.forward(x), m.forward(x, use_adapter=False)))

    def test_parameter_count_formula(self):
        in_f, out_f, r = 128, 64, 4
        m = LoRALinear(in_f, out_f, r=r, alpha=8.0)
        self.assertEqual(m.trainable_params(), r * (in_f + out_f))
        self.assertLess(m.trainable_params(), m.full_finetune_params())

    def test_base_frozen_and_training_improves(self):
        texts, y = build_dataset(repeats=5)
        x = BagOfWords().fit_transform(texts)
        x_tr, y_tr, x_te, y_te = train_test_split(x, y)
        m = LoRAClassifier(x.shape[1], hidden=64, num_classes=4, r=4, alpha=8.0)
        w0_before = m.W0.copy()
        head_before = m.head.copy()
        base_acc = accuracy(m, x_te, y_te, use_adapter=False)
        train_lora(m, x_tr, y_tr, epochs=200, lr=0.05)
        self.assertTrue(np.array_equal(m.W0, w0_before))  # frozen
        self.assertTrue(np.array_equal(m.head, head_before))  # frozen
        self.assertGreater(accuracy(m, x_te, y_te), base_acc)
        self.assertGreater(accuracy(m, x_te, y_te), 0.8)

    def test_merge_equivalence(self):
        m = LoRALinear(30, 4, r=3, alpha=6.0)
        rng = np.random.default_rng(1)
        m.B[:] = rng.normal(0, 0.1, size=m.B.shape)
        x = rng.normal(size=(7, 30))
        self.assertTrue(np.allclose(x @ m.merged_weight() + m.b, m.forward(x)))


if __name__ == "__main__":
    unittest.main()
