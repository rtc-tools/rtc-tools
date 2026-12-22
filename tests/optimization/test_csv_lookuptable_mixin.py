import logging
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from rtctools.optimization.collocated_integrated_optimization_problem import (
    CollocatedIntegratedOptimizationProblem,
)
from rtctools.optimization.csv_lookup_table_mixin import CSVLookupTableMixin
from rtctools.optimization.csv_mixin import CSVMixin
from rtctools.optimization.modelica_mixin import ModelicaMixin
from rtctools.optimization.timeseries import Timeseries

from ..test_case import TestCase
from .data_path import data_path

logger = logging.getLogger("rtctools")
logger.setLevel(logging.WARNING)


class Model(
    CSVLookupTableMixin,
    CSVMixin,
    ModelicaMixin,
    CollocatedIntegratedOptimizationProblem,
):
    model_name = "ModelWithLookupTable"

    def __init__(self, **kwargs):
        kwargs["input_folder"] = data_path()
        kwargs["output_folder"] = data_path()
        kwargs["model_folder"] = data_path()
        super().__init__(**kwargs)

    def path_objective(self, ensemble_member):
        # Minimize X
        return self.state("x")

    def bounds(self):
        bounds = super().bounds()
        lookup_table_x_prime = self.lookup_tables(0)["x_prime"]
        bounds["x"] = lookup_table_x_prime.domain
        bounds["x_prime"] = 4.0, 10.0
        return bounds

    def path_constraints(self, ensemble_member):
        # Symbolically constrain x_prime to x
        lookup_table_x_prime = self.lookup_tables(0)["x_prime"].function
        return [(lookup_table_x_prime(self.state("x")) - self.state("x_prime"), 0.0, 0.0)]

    def compiler_options(self):
        compiler_options = super().compiler_options()
        compiler_options["cache"] = False
        compiler_options["library_folders"] = []
        return compiler_options


class TestCSVLookupMixin(TestCase):
    def setUp(self):
        self.problem = Model()
        self.problem.optimize()
        self.results = self.problem.extract_results()

    def test_numeric_call(self):
        lt_x_prime = self.problem.lookup_tables(0)["x_prime"]
        test_pairs = (
            (0.2, 4.0),
            (1, 100),
            (np.nan, np.nan),
            (np.array([0.2, 0.3]), np.array([4.0, 9.0])),
            (np.array([0.2, np.nan, 0.3]), np.array([4.0, np.nan, 9.0])),
            ([0.2, 0.3], [4.0, 9.0]),
        )
        for x, y in test_pairs:
            np.testing.assert_allclose(lt_x_prime(x), y, equal_nan=True)
            np.testing.assert_allclose(lt_x_prime.reverse_call(y), x, equal_nan=True)

        np.testing.assert_allclose(
            lt_x_prime(Timeseries([0, 1, 2, 3], [0.1, 0.2, np.nan, 0.4])).values,
            np.array([1.0, 4.0, np.nan, 16.0]),
            equal_nan=True,
        )
        np.testing.assert_allclose(
            lt_x_prime.reverse_call(Timeseries([0, 1, 2, 3], [1.0, 4.0, np.nan, 16.0])).values,
            np.array([0.1, 0.2, np.nan, 0.4]),
            equal_nan=True,
        )

    def test_symbolic_success(self):
        x_results = self.results["x"]
        x_prime_desired_results = self.problem.lookup_tables(0)["x_prime"](x_results)
        x_prime_results = self.results["x_prime"]
        np.testing.assert_allclose(x_prime_results, x_prime_desired_results, equal_nan=True)
        # x_prime min is 4.0, so x should be 0.2 when minimized
        np.testing.assert_allclose(x_results, 0.2, equal_nan=True)


class Model2D(
    CSVLookupTableMixin,
    CSVMixin,
    ModelicaMixin,
    CollocatedIntegratedOptimizationProblem,
):
    """A problem whose only lookup table is 2D: ``z`` as a function of ``x`` and ``y``."""

    model_name = "ModelWithLookupTable"

    def __init__(self, input_folder, **kwargs):
        kwargs["input_folder"] = input_folder
        kwargs["output_folder"] = input_folder
        kwargs["model_folder"] = data_path()
        super().__init__(**kwargs)

    def compiler_options(self):
        compiler_options = super().compiler_options()
        compiler_options["cache"] = False
        compiler_options["library_folders"] = []
        return compiler_options


class TestCSVLookupMixin2D(TestCase):
    """The curve fit options monotonicity and curvature only apply to 1D lookup tables."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.input_folder = self._tmp.name
        shutil.copy(os.path.join(data_path(), "timeseries_import.csv"), self.input_folder)

        self.lookup_table_folder = os.path.join(self.input_folder, "lookup_tables")
        os.makedirs(self.lookup_table_folder)
        # 5 x 5 grid; a 2D fit needs at least (kx + 1) * (ky + 1) = 16 points
        rows = ["z,x,y"]
        for x in range(1, 6):
            for y in range(1, 6):
                rows.append(f"{x * y},{x},{y}")
        with open(os.path.join(self.lookup_table_folder, "z.csv"), "w") as f:
            f.write("\n".join(rows) + "\n")

    def _make_problem(self, ini_text=None):
        if ini_text is not None:
            with open(os.path.join(self.lookup_table_folder, "curvefit_options.ini"), "w") as f:
                f.write(ini_text)
        return Model2D(self.input_folder)

    def test_table_of_whole_numbers_is_fitted(self):
        # The CSV file holds only whole numbers, so its columns are read as integers
        problem = self._make_problem()
        problem.pre()
        z = problem.lookup_tables(0)["z"].function(2.5, 2.5)
        np.testing.assert_allclose(float(z), 6.25, atol=1e-6)

    def test_no_options_does_not_warn(self):
        problem = self._make_problem()
        with self.assertNoLogs("rtctools", level="WARNING"):
            problem.pre()
        self.assertIn("z", problem.lookup_tables(0))

    def test_zero_options_do_not_warn(self):
        problem = self._make_problem("[z]\nmonotonicity = 0\ncurvature = 0\n")
        with self.assertNoLogs("rtctools", level="WARNING"):
            problem.pre()

    def test_monotonicity_warns(self):
        problem = self._make_problem("[z]\nmonotonicity = 1\n")
        with self.assertLogs("rtctools", level="WARNING") as logs:
            problem.pre()
        self.assertEqual(len(logs.records), 1)
        message = logs.records[0].getMessage()
        self.assertIn("monotonicity", message)
        self.assertNotIn("curvature", message)
        self.assertIn("2D lookup table z", message)
        self.assertIn("ignored", message)

    def test_curvature_warns(self):
        problem = self._make_problem("[z]\ncurvature = -1\n")
        with self.assertLogs("rtctools", level="WARNING") as logs:
            problem.pre()
        self.assertEqual(len(logs.records), 1)
        message = logs.records[0].getMessage()
        self.assertIn("curvature", message)
        self.assertNotIn("monotonicity", message)

    def test_both_options_warn_once(self):
        problem = self._make_problem("[z]\nmonotonicity = 1\ncurvature = 1\n")
        with self.assertLogs("rtctools", level="WARNING") as logs:
            problem.pre()
        self.assertEqual(len(logs.records), 1)
        message = logs.records[0].getMessage()
        self.assertIn("monotonicity and curvature", message)

    def test_warns_when_fit_is_cached(self):
        # The first run writes the cached fit next to the CSV file. The warning must come back
        # on the second run, which loads that cache instead of fitting again.
        ini_text = "[z]\ncurvature = 1\n"
        with self.assertLogs("rtctools", level="WARNING"):
            self._make_problem(ini_text).pre()
        self.assertTrue(os.path.exists(os.path.join(self.lookup_table_folder, "z.npz")))
        with self.assertLogs("rtctools", level="WARNING") as logs:
            self._make_problem().pre()
        self.assertEqual(len(logs.records), 1)

    def test_other_table_options_do_not_warn(self):
        # Options for a table with another name do not affect this 2D table
        problem = self._make_problem("[x_prime]\nmonotonicity = 1\ncurvature = 1\n")
        with self.assertNoLogs("rtctools", level="WARNING"):
            problem.pre()


@unittest.skipIf(sys.version_info < (3, 15), "__lazy_modules__ needs Python 3.15")
class TestLazyScipy(TestCase):
    def test_import_does_not_load_scipy(self):
        code = (
            "import sys, rtctools.optimization.csv_lookup_table_mixin; "
            "assert 'scipy' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], check=True)
