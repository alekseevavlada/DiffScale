import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from real_tiff import (analyze_series, estimate_frequency, load_series,
                       normalize_illumination, phase_readout, read_tiff, split_sigma)


class RealTiffTests(unittest.TestCase):
    def test_native_depth_and_natural_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            frame = np.full((4, 40), 1023, dtype=np.uint16)
            for i in (10, 8, 9):
                Image.fromarray(frame).save(p / f"{i}.tif")
            files, frames, _ = load_series(p)
            self.assertEqual([f.stem for f in files], ["8", "9", "10"])
            self.assertEqual(frames.dtype, np.uint16)
            self.assertEqual(int(read_tiff(files[0])[0].max()), 1023)
            (p / "9.tif").unlink()
            with self.assertRaises(ValueError):
                load_series(p)

    def test_fractional_signed_phase_and_unwrapping(self):
        x = np.arange(800)
        period = 79.37
        truth = np.arange(251) * 0.37
        y = 300 + 70 * np.cos(2 * np.pi * (x - truth[:, None]) / period)
        y += 15 * np.cos(6 * np.pi * (x - truth[:, None]) / period)
        f = estimate_frequency(y)
        self.assertLess(abs(1 / f - period), 0.02)
        read, _ = phase_readout(y, 1 / period)
        self.assertLess(np.max(np.abs(read - truth)), 0.01)
        reverse, _ = phase_readout(y[::-1], 1 / period)
        self.assertLess(np.max(np.abs(reverse - (truth[::-1] - truth[-1]))), 0.01)

    def test_fixed_illumination_and_noisy_subpixel_readout(self):
        rng = np.random.default_rng(42)
        x = np.arange(800)
        period = 80.
        truth = np.arange(240) * 0.41
        signal = (0.5 + 0.45 * np.tanh(4 * np.cos(2 * np.pi * (x - truth[:, None]) / period)))
        illumination = 300 + 400 * np.exp(-((x - 400) / 220) ** 2)
        a = 20 + signal[:, None, :] * illumination
        a = a + rng.normal(0, 2, size=(len(truth), 4, len(x)))
        corrected, raw, read, metrics = analyze_series(a)
        self.assertEqual(corrected.shape, a.shape)
        self.assertLess(abs(metrics["period_px"] - period), 0.05)
        self.assertLess(np.sqrt(np.mean((read["position"] - truth) ** 2)), 0.1)
        self.assertLess(metrics["row_step_sigma_px"], 0.1)
        self.assertFalse(metrics["unwrap_warning"])

    def test_split_sigma_and_degenerate_signals(self):
        a = np.array([0., 1., 3.])
        self.assertAlmostEqual(split_sigma(a, a * 0), np.std(a, ddof=1) / 2)
        with self.assertRaises(ValueError):
            normalize_illumination(np.ones((3, 4, 80)))
        with self.assertRaises(ValueError):
            phase_readout(np.zeros((3, 80)), 1 / 20)


if __name__ == "__main__":
    unittest.main()
