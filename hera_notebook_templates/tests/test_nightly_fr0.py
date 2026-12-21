"""Test the per-night FR0 notebook code without loading a full stack."""
import hashlib
import json
import re
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from hera_cal import flag_utils, utils
from hera_filters.dspec import fourier_filter


def notebook_cell(name, signature):
    path = Path(__file__).resolve().parents[2] / "notebooks" / f"single_baseline_{name}.ipynb"
    return next("".join(c["source"]) for c in json.loads(path.read_text())["cells"]
                if signature in "".join(c["source"]))


class TestNightlyFR0(unittest.TestCase):
    def setUp(self):
        self.times = 2459902 + np.arange(803) * 9.664 / 86400
        self.ns = dict(np=np, fourier_filter=fourier_filter, bin_times=self.times,
                       FR0_FILTER=False, FR0_HALFWIDTH=0.01, EIGENVAL_CUTOFF=1e-12,
                       FM_HIGH_FREQ=108, FM_LOW_FREQ=87.5, utils=utils, flag_utils=flag_utils)
        exec(notebook_cell("lst_stack_and_reinpaint", "def _fr0_filter_one_jd("), self.ns)

    def test_gaps_do_not_shift_stream_membership(self):
        # A nonzero slice start and an internal gap must not mix the four streams.
        rows = np.arange(13, len(self.times) - 3)
        w = np.ones((len(rows), 2))
        w[51:76] = 0
        w[:, 1] = 0
        for k in range(4):
            probe = (rows % 4 == k)
            data = np.zeros_like(w, dtype=complex)
            data[probe, 0] = 1
            self.ns["_subtract_fr0"](self.times[rows], data, w, 4, 0.01, 1e-12)
            np.testing.assert_array_equal(data[~probe], 0)
            self.assertLess(np.max(abs(data[probe & (w[:, 0] > 0), 0])), 0.01)

    def test_multiple_integrations_per_bin(self):
        # Compare two rows with an equivalent pre-averaged observation.
        shape = (len(self.times), 2, 4, 1)
        hd = SimpleNamespace(pols=["ee"], freqs=np.array([60, 61, 140, 141]) * 1e6)
        self.ns.update(hd=hd, filtered_autos=np.ones((len(self.times), 4, 1)),
                       FR0_NINTERLEAVE=4)
        row = 111
        times = np.tile([2459902.1, 2459903.1], (len(self.times), 1))
        times[row, 1] = 2459902.1001
        x = np.ones(shape, complex)
        x[row, 1] = 5
        flags = np.zeros(shape, bool)
        flags[row, 0, 1] = True
        flags[row, 1, 2] = True
        weights = np.ones(shape)
        weights[row, 1] = 3
        weights[row, :, 3] = 0
        stack = SimpleNamespace(hd=hd, times_in_bins=times, data=x.copy(),
                                flags=flags, nsamples=weights)
        self.ns["crosses"] = stack
        self.ns["_fr0_filter_one_jd"](2459902)
        y = stack.data
        np.testing.assert_allclose(y[row, 1, 0] - y[row, 0, 0], 4)
        np.testing.assert_array_equal(y[row, :, 3], x[row, :, 3])
        np.testing.assert_array_equal(y[flags], x[flags])
        times[row, 1] = 2459903.1
        stack.data = x.copy()
        stack.data[row, 0, :, 0] = [4, 5, 1, 0]
        flags[row, 0, :, 0] = [False, False, False, True]
        weights[row, 0, :, 0] = [4, 3, 1, 0]
        self.ns["_fr0_filter_one_jd"](2459902)
        expected = stack.data[row, 0, :3, 0]
        actual = [(y[row, 0, 0, 0] + 3*y[row, 1, 0, 0])/4, y[row, 1, 1, 0], y[row, 0, 2, 0]]
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        np.testing.assert_allclose(np.delete(y, row, axis=0), np.delete(stack.data, row, axis=0))

    def test_pspec_checks_stream_count_and_grid(self):
        src = notebook_cell("postprocessing_and_pspec", "def _check_fr0_streams(")
        ns = dict(np=np, re=re)
        exec(src.split("# load data for both crosses")[0], ns)
        check = ns["_check_fr0_streams"]
        grid = hashlib.sha256(self.times.astype("<f8").tobytes()).hexdigest()
        history = f"FR0_STREAMS=4 FR0_GRID={grid}"
        check("", self.times, 4)
        check(history, self.times, 4)
        with self.assertRaises(ValueError):
            check(history, self.times, 2)
        with self.assertRaises(ValueError):
            check(history, np.delete(self.times, 75), 4)


if __name__ == "__main__":
    unittest.main()
