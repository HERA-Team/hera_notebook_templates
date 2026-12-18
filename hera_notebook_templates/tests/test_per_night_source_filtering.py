"""Regression tests for the Phase II source-model cell, without notebook I/O."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from astropy import constants
from hera_cal import flag_utils
from hera_filters import dspec


NOTEBOOK = (Path(__file__).resolve().parents[2] / "notebooks" / "phase_II"
            / "per_night_source_filtering_notebook.ipynb")


class TestSourceModel(unittest.TestCase):
    def setUp(self):
        cells = json.loads(NOTEBOOK.read_text())["cells"]
        code = next("".join(c["source"]) for c in cells
                    if "def _time_dependent_freq_fit(" in "".join(c["source"]))
        self.ns = dict(np=np, constants=constants, flag_utils=flag_utils, dspec=dspec,
                       RM_NORMAL_RCOND=1e-15, SCINT_RIDGE_ALPHA=None)
        exec(code, self.ns)

    def test_normal_cutoff_on_masked_design(self):
        fit = self.ns["_time_dependent_freq_fit"]
        # The design has singular-value ratio 0.01, the normal matrix 0.0001.
        # A flagged sample would otherwise strongly constrain the weak mode.
        basis = np.tile([[1., 0.], [0., .01], [0., 1.]], (2, 1, 1))
        data = np.tile([1., 2., np.nan], (2, 1))
        weights = np.tile([1., 1., 0.], (2, 1))
        time = np.ones((2, 1))
        _, beta = fit(data, weights, time, basis, return_beta=True)
        np.testing.assert_allclose(beta, [[1., 200.]])
        self.ns["RM_NORMAL_RCOND"] = 1e-3
        _, beta = fit(data, weights, time, basis, return_beta=True)
        np.testing.assert_allclose(beta, [[1., 0.]])
        np.testing.assert_array_equal(fit(data, weights * 0, time, basis), np.zeros_like(data))

    def test_time_ridge_is_independent_of_frequency_filter(self):
        times = 2459900. + np.arange(40) * 10. / 86400.
        freqs = np.linspace(110e6, 125e6, 96)
        hd = SimpleNamespace(times=times, freqs=freqs, lsts=np.full(len(times), np.pi / 2))
        data = np.random.default_rng(3).normal(size=(len(times), len(freqs))).astype(complex)
        flags = np.zeros(data.shape, bool)
        flags[4:8, 20:35] = True
        self.ns.update(
            best_fit_source_params={"test": dict(right_ascension=90., lst_half_width=.2,
                                                 rotation_measure=46., fit_scintillation=True,
                                                 scintillation_timescale=200.)},
            BAND_SPLIT_FREQ=100., prior_flags=np.zeros_like(flags),
            RESIDUALIZED_SOURCE_BASIS=True, PHYSICAL_SOURCE_MODEL=True,
            SOURCE_MAX_FOREGROUND_FRACTION=.1, SOURCE_BASIS_RCOND=1e-12,
        )

        def pack(x):
            return {"test": {"ee": x, "nn": x}}

        for ridge in (None, 0., 1e-3):
            self.ns["SCINT_RIDGE_ALPHA"] = ridge
            with patch.object(dspec, "fourier_filter", wraps=dspec.fourier_filter) as filt:
                result = self.ns["fit_pulsar_models"](
                    hd, pack(data), pack(flags), pack(np.ones(data.shape)), {"test": times},
                    eigenval_cutoff=1e-10,
                )
            self.assertTrue(np.isfinite(result["test"]["ee"]["scint_model"]).all())
            expected = 1e-10 if ridge is None else ridge
            self.assertEqual([call.kwargs["ridge_alpha"] for call in filt.call_args_list],
                             [1e-10, 1e-10, expected, expected])
            for call in filt.call_args_list:
                self.assertEqual(call.kwargs["eigenval_cutoff"], [1e-10])


if __name__ == "__main__":
    unittest.main()
