"""P7 generation throughput helpers (length bucketing, bf16 cast of non-quantised modules).

Pure torch; runs in the base env and in xrb-llm (no transformers / peft needed)."""

import unittest

import torch
from torch import nn

from xraybench import generator as gm


class TestLengthBuckets(unittest.TestCase):
    def test_sorted_stable_and_complete(self):
        lengths = [50, 40, 50, 41, 40, 60, 40]
        b = gm.length_buckets(lengths, 3)
        self.assertEqual(b, [[1, 4, 6], [3, 0, 2], [5]])
        flat = [i for x in b for i in x]
        self.assertEqual(sorted(flat), list(range(len(lengths))))
        for x in b:
            self.assertLessEqual(len(x), 3)

    def test_no_bucketing_keeps_input_order(self):
        self.assertEqual(gm.length_buckets([5, 1, 3, 2, 4], 2, bucketing=False), [[0, 1], [2, 3], [4]])

    def test_edge_cases(self):
        self.assertEqual(gm.length_buckets([], 4), [])
        with self.assertRaises(ValueError):
            gm.length_buckets([1], 0)


class _FakeParams4bit(nn.Parameter):
    pass


_FakeParams4bit.__name__ = "Params4bit"


class TestCastNonQuantized(unittest.TestCase):
    def test_casts_float_params_only(self):
        m = nn.Sequential(nn.Linear(4, 3), nn.LayerNorm(3))
        m.register_buffer("inv_freq", torch.ones(2, dtype=torch.float32))
        packed = nn.Module()
        packed.weight = _FakeParams4bit(torch.zeros(6, dtype=torch.uint8), requires_grad=False)
        m.add_module("q4", packed)
        counts = gm.cast_nonquantized_(m, torch.bfloat16)
        self.assertEqual(counts, {"cast": 4, "kept": 1})
        self.assertTrue(all(p.dtype == torch.bfloat16 for n, p in m.named_parameters() if not n.startswith("q4")))
        self.assertEqual(m.q4.weight.dtype, torch.uint8)
        self.assertEqual(m.inv_freq.dtype, torch.float32)            # buffers untouched
        self.assertEqual(gm.cast_nonquantized_(m, torch.bfloat16), {"cast": 0, "kept": 5})


if __name__ == "__main__":
    unittest.main()
