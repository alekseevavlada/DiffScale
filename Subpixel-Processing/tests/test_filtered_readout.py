import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from filtered_readout import harmonic_filter_readout, temporal_filter_channels, synthetic_step_response


class FilteredReadoutTests(unittest.TestCase):
    def test_exact_signed_shift_with_wrap(self):
        period = 255.7
        x = np.arange(1024)
        motion = np.r_[np.arange(160) * 2.7, np.arange(160)[::-1] * 2.7]
        theta = 2*np.pi*(x[None, :] - motion[:, None])/period
        s = 0.5 + 0.35*np.cos(theta) - 0.12*np.cos(3*theta) + 0.07*np.cos(5*theta)
        a = np.repeat(s[:, None, :], 4, axis=1)
        readout, info = harmonic_filter_readout(a, 1/period)
        np.testing.assert_allclose(readout["position"], motion, atol=1e-8)
        np.testing.assert_array_equal(info["harmonics"], [1, 3, 5])
        self.assertFalse(info["unwrap_warning"])
        self.assertAlmostEqual(info["weights"].sum(), 1.)

    def test_pure_fundamental_drops_weak_harmonics(self):
        x = np.arange(1024)
        delta = np.arange(31)*0.023
        s = 0.5 + 0.3*np.cos(2*np.pi*(x[None, :] - delta[:, None])/256)
        frames = np.repeat(s[:, None], 4, axis=1)
        channels, info = harmonic_filter_readout(frames, 1/256)
        np.testing.assert_array_equal(info["harmonics"], [1])
        np.testing.assert_allclose(channels["position"], delta, atol=1e-8)
        with self.assertRaises(ValueError):
            harmonic_filter_readout(frames, 0.)

    def test_model_known_small_steps(self):
        rows = synthetic_step_response(trials=48, steps_px=(0., 0.02, 0.1))
        original = [r for r in rows if r["method"] == "fundamental"]
        filtered = [r for r in rows if r["method"] == "harmonic"]
        self.assertLess(np.mean([r["rmse_px"] for r in filtered]),
                        np.mean([r["rmse_px"] for r in original]))
        self.assertLess(abs(filtered[-1]["bias_px"]), 0.015)

    def test_temporal_filter_preserves_polynomial_and_input(self):
        x = np.linspace(-1,1,31)
        y = x*x*x - x + 2
        channels = {k:y.copy() for k in ("position", "top", "bottom", "left", "right")}
        channels["amplitude"] = np.ones(len(y))
        filtered = temporal_filter_channels(channels)
        np.testing.assert_allclose(filtered["position"], y-y[0], atol=1e-12)
        np.testing.assert_array_equal(channels["position"], y)
        with self.assertRaises(ValueError):
            temporal_filter_channels(channels, 6, 3)


if __name__ == "__main__":
    unittest.main()
