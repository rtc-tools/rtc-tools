import os
from unittest import TestCase

import numpy as np
from netCDF4 import Dataset

import rtctools.data.csv as csv

from .data_path import data_path
from .test_csv_mixin import Model as CSVModel
from .test_netcdf_mixin import NetCDFModel
from .test_pi_mixin import Model as PIModel


class PiecewiseConstantMixin:
    """Model in which u is piecewise constant, and has no value at the 1st and 11th export times."""

    def times(self, variable=None):
        times = super().times(variable)
        return np.delete(times, [0, 10]) if variable == "u" else times

    def interpolation_method(self, variable=None):
        if variable == "u":
            return self.INTERPOLATION_PIECEWISE_CONSTANT_FORWARD
        return super().interpolation_method(variable)

    def extract_results(self, ensemble_member=0):
        results = super().extract_results(ensemble_member)
        results["u"] = np.arange(1.0, 21.0)
        return results


class PiecewiseConstantCSVModel(PiecewiseConstantMixin, CSVModel):
    pass


class PiecewiseConstantNetCDFModel(PiecewiseConstantMixin, NetCDFModel):
    pass


class PiecewiseConstantPIModel(PiecewiseConstantMixin, PIModel):
    pass


class TestExportPiecewiseConstant(TestCase):
    expected = np.insert(np.arange(1.0, 21.0), [0, 9], [np.nan, 9.0])

    def test_csv(self):
        PiecewiseConstantCSVModel().optimize()
        filename = os.path.join(data_path(), "timeseries_export.csv")
        exported = csv.load(filename, delimiter=",", with_time=True)
        np.testing.assert_array_equal(exported["u"], self.expected)

    def test_netcdf(self):
        PiecewiseConstantNetCDFModel().optimize()
        with Dataset(os.path.join(data_path(), "timeseries_export.nc")) as dataset:
            # Column 2 is station loc_b
            np.testing.assert_array_equal(dataset["u"][:, 2], self.expected)

    def test_pi(self):
        problem = PiecewiseConstantPIModel()
        problem.optimize()
        np.testing.assert_array_equal(problem.timeseries_export.get("u"), self.expected)
