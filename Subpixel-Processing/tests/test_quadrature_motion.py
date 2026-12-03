import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quadrature_motion import quadrature_signals, motion_from_position, timebase_from_page_names


class QuadratureMotionTests(unittest.TestCase):
    def test_signed_unwrap_noninteger_period(self):
        x = np.arange(1024)
        period = 255.7
        displacement = np.r_[np.arange(61)*8., np.arange(61)[::-1]*8.]
        profile = 0.5 + 0.3*np.cos(2*np.pi*(x[None, :] - 21.3 - displacement[:, None])/period)
        roi = np.repeat(profile[:, None, :], 4, axis=1)
        q = quadrature_signals(roi, 1/period)
        np.testing.assert_allclose(q["position_px"], displacement, atol=1e-8)
        np.testing.assert_allclose(q["i_norm"]**2 + q["q_norm"]**2, 1, atol=1e-12)
        self.assertFalse(q["unwrap_warning"])

    def test_quarter_period_and_two_scales(self):
        period = 512.0
        x = np.array([3., 35., 131., 67.])
        t = np.array([0., .1, .3, .4])
        d, s = motion_from_position(x,t,1/period,5.5,12.65)
        self.assertAlmostEqual(s["span_periods"], .25)
        self.assertAlmostEqual(s["span_sensor_mm"], .704)
        self.assertAlmostEqual(s["span_scale_mm"], 3.1625)
        self.assertAlmostEqual(s["net_px"], 64)
        self.assertAlmostEqual(s["path_px"], 192)
        self.assertTrue(np.isnan(d["velocity_px_s"][0]))
        np.testing.assert_allclose(d["velocity_px_s"][1:], [320,480,-640])
        np.testing.assert_allclose(d["velocity_time_s"][1:], [.05,.2,.35])
        self.assertAlmostEqual(s["mean_abs_velocity_scale_mm_s"], 192/period*12.65/.4)

    def test_page_name_timebase_and_fallback(self):
        ids = [1,2,3]
        tb = timebase_from_page_names(["300","10300","20300"], ids, 100)
        self.assertEqual(tb.source, "tiff_285_inferred_us")
        np.testing.assert_allclose(tb.time_s,[0,.01,.02])
        for bad in (["1","2","3"], ["1","1","2"], ["a",None,"3"]):
            tb = timebase_from_page_names(bad, ids, 100)
            self.assertEqual(tb.source, "nominal_fps")
            np.testing.assert_allclose(tb.time_s,[0,.01,.02])

    def test_invalid_time_and_phase(self):
        with self.assertRaises(ValueError):
            motion_from_position([0,1],[0,0],1/512,5.5,12.65)
        with self.assertRaises(ValueError):
            quadrature_signals(np.zeros((3,4,128)),1/32)


if __name__ == "__main__":
    unittest.main()
