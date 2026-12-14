import os
import tempfile
from unittest import TestCase

import rtctools.data.csv as csv

from .data_path import data_path


class TestCSV(TestCase):
    def setUp(self):
        pass

    def test_semicolon_separated(self):
        self.lookup_table_0 = csv.load(
            os.path.join(data_path(), "look_up_table_0.csv"),
            delimiter=";",
            with_time=False,
        )
        self.timeseries_import_0 = csv.load(
            os.path.join(data_path(), "timeseries_import_0.csv"),
            delimiter=";",
            with_time=True,
        )
        self.lookup_table_1 = csv.load(
            os.path.join(data_path(), "look_up_table_1.csv"),
            delimiter=";",
            with_time=False,
        )
        self.timeseries_import_1 = csv.load(
            os.path.join(data_path(), "timeseries_import_1.csv"),
            delimiter=";",
            with_time=True,
        )

        self.initial_state_0 = csv.load(
            os.path.join(data_path(), "initial_state_0.csv"),
            delimiter=";",
            with_time=False,
        )
        self.initial_state_1 = csv.load(
            os.path.join(data_path(), "initial_state_1.csv"),
            delimiter=";",
            with_time=False,
        )

    def test_comma_separated(self):
        self.lookup_table_2 = csv.load(
            os.path.join(data_path(), "look_up_table_2.csv"),
            delimiter=",",
            with_time=False,
        )
        self.timeseries_import_3 = csv.load(
            os.path.join(data_path(), "timeseries_import_2.csv"),
            delimiter=",",
            with_time=True,
        )

    def test_single_row_timeseries(self):
        with tempfile.TemporaryDirectory() as folder:
            fname = os.path.join(folder, "timeseries_import.csv")
            with open(fname, "w") as f:
                f.write("time,x\n2013-05-19 22:00:00,1.0\n")

            timeseries = csv.load(fname, with_time=True)

        self.assertEqual(timeseries.shape, (1,))

    def test_timeseries_without_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            fname = os.path.join(folder, "timeseries_import.csv")
            with open(fname, "w") as f:
                f.write("time,x\n")

            with self.assertRaisesRegex(ValueError, "no data rows"):
                csv.load(fname, with_time=True)

    def test_validate_times(self):
        with tempfile.TemporaryDirectory() as folder:
            fname = os.path.join(folder, "timeseries_import.csv")
            with open(fname, "w") as f:
                f.write("time,x\n2013-05-19 23:00:00,1.0\n2013-05-19 22:00:00,2.0\n")

            csv.load(fname, with_time=True)
            with self.assertRaisesRegex(ValueError, "strictly increasing"):
                csv.load(fname, with_time=True, validate_times=True)

    def test_validate_times_requires_with_time(self):
        with self.assertRaisesRegex(ValueError, "requires with_time"):
            csv.load("timeseries_import.csv", validate_times=True)
