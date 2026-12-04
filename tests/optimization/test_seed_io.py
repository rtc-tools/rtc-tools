import unittest
import unittest.mock
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from rtctools.optimization.homotopy_mixin import HomotopyMixin
from rtctools.optimization.optimization_problem import OptimizationProblem
from rtctools.optimization.timeseries import Timeseries

from ..test_case import TestCase
from .data_path import data_path
from .test_csv_mixin import Model as CSVModel
from .test_csv_mixin import ModelEnsemble as CSVEnsembleModel
from .test_io_mixin import Model as IOModel
from .test_pi_mixin import Model as PIModel

try:
    from .test_netcdf_mixin import NetCDFModel

    HAS_NETCDF = True
except ImportError:
    NetCDFModel = None
    HAS_NETCDF = False


class TestIOMixinSeedSafety(TestCase):
    def setUp(self):
        self.problem = IOModel()
        self.problem.pre()

    def test_seed_returns_fresh_copy(self):
        seed_1 = self.problem.seed(0)
        original_keys = set(seed_1.keys())

        seed_1["injected_key"] = Timeseries(np.array([0.0]), np.array([99.0]))

        seed_2 = self.problem.seed(0)
        self.assertNotIn("injected_key", seed_2)
        self.assertEqual(set(seed_2.keys()), original_keys)

    def test_default_read_seed_timeseries_raises(self):
        with self.assertRaises(NotImplementedError):
            self.problem.read_seed_timeseries("nonexistent.xml")


class TestHomotopySeedDoesNotMutateSuper(TestCase):
    def test_homotopy_seed_copies_super_seed(self):
        cached_dict = {"x": Timeseries(np.array([0.0, 3600.0]), np.array([1.0, 2.0]))}

        class Base(OptimizationProblem):
            def seed(self, ensemble_member):
                return cached_dict

            def times(self, variable=None):
                return np.array([0.0, 3600.0])

        class Sub(HomotopyMixin, Base):
            pass

        Sub.__abstractmethods__ = frozenset()
        obj = object.__new__(Sub)
        obj._HomotopyMixin__theta = 1.0
        obj._HomotopyMixin__results = [{"x": np.array([5.0, 6.0]), "u": np.array([7.0, 8.0])}]

        out = obj.seed(0)
        self.assertNotIn("u", cached_dict)
        self.assertAlmostEqual(cached_dict["x"].values[0], 1.0, 1e-12)
        self.assertAlmostEqual(out["x"].values[0], 5.0, 1e-12)
        self.assertAlmostEqual(out["u"].values[0], 7.0, 1e-12)


class TestPIMixinReadSeedTimeseries(TestCase):
    def setUp(self):
        self.problem = PIModel()
        self.problem.pre()

    def test_read_valid_pi_seed(self):
        seed_path = Path(data_path()) / "timeseries_import.xml"
        loaded = self.problem.read_seed_timeseries(seed_path)
        self.assertIsNotNone(loaded)
        self.assertGreaterEqual(len(loaded), 1)
        self.assertIn("x", loaded[0])
        self.assertAlmostEqual(loaded[0]["x"].values[2], 0.03, 1e-6)

        # Also works without explicit .xml extension
        loaded_stem = self.problem.read_seed_timeseries(Path(data_path()) / "timeseries_import")
        self.assertIsNotNone(loaded_stem)
        self.assertIn("x", loaded_stem[0])

    def test_read_missing_pi_seed_returns_none(self):
        loaded = self.problem.read_seed_timeseries(Path(data_path()) / "does_not_exist.xml")
        self.assertIsNone(loaded)

    def test_read_malformed_pi_seed_returns_none(self):
        with TemporaryDirectory() as tmpdir:
            bad = Path(tmpdir) / "bad_seed.xml"
            bad.write_text("<not valid xml", encoding="utf-8")
            self.assertIsNone(self.problem.read_seed_timeseries(bad))

    def test_read_all_nan_pi_seed_returns_none(self):
        with TemporaryDirectory() as tmpdir:
            all_nan = Path(tmpdir) / "nan_seed.xml"
            all_nan.write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<TimeSeries xmlns="http://www.wldelft.nl/fews/PI" version="1.2">
  <timeZone>0.0</timeZone>
  <series>
    <header>
      <type>instantaneous</type>
      <locationId>Loc</locationId>
      <parameterId>x</parameterId>
      <timeStep unit="second" multiplier="3600"/>
      <startDate date="2000-01-01" time="00:00:00"/>
      <endDate date="2000-01-01" time="01:00:00"/>
      <missVal>-999.0</missVal>
      <units>m</units>
    </header>
    <event date="2000-01-01" time="00:00:00" value="-999.0"/>
    <event date="2000-01-01" time="01:00:00" value="-999.0"/>
  </series>
</TimeSeries>
""",
                encoding="utf-8",
            )
            with self.assertLogs("rtctools", level="WARNING") as logs:
                self.assertIsNone(self.problem.read_seed_timeseries(all_nan))
            self.assertTrue(any("contains no finite values" in m for m in logs.output))

    def test_read_truncated_binary_pi_seed_returns_none(self):
        with TemporaryDirectory() as tmpdir:
            xml_path = Path(tmpdir) / "truncated_seed.xml"
            bin_path = Path(tmpdir) / "truncated_seed.bin"
            xml_path.write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<TimeSeries xmlns="http://www.wldelft.nl/fews/PI" version="1.2">
  <timeZone>0.0</timeZone>
  <series>
    <header>
      <type>instantaneous</type>
      <locationId>Loc</locationId>
      <parameterId>x</parameterId>
      <timeStep unit="second" multiplier="3600"/>
      <startDate date="2000-01-01" time="00:00:00"/>
      <endDate date="2000-01-01" time="02:00:00"/>
      <missVal>-999.0</missVal>
      <units>m</units>
    </header>
  </series>
</TimeSeries>
""",
                encoding="utf-8",
            )
            # Header declares 3 timestamps, but companion binary contains only 2 float32 samples
            np.array([1.0, 2.0], dtype="<f4").tofile(bin_path)
            with self.assertLogs("rtctools", level="WARNING") as logs:
                self.assertIsNone(self.problem.read_seed_timeseries(xml_path, binary=True))
            self.assertTrue(any("sample(s) for 3 timestamp(s)" in m for m in logs.output))

    def test_read_sparse_xml_pi_seed_aligns_event_timestamps(self):
        with TemporaryDirectory() as tmpdir:
            sparse_xml = Path(tmpdir) / "sparse_seed.xml"
            sparse_xml.write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<TimeSeries xmlns="http://www.wldelft.nl/fews/PI" version="1.2">
  <timeZone>0.0</timeZone>
  <series>
    <header>
      <type>instantaneous</type>
      <locationId>States</locationId>
      <parameterId>X</parameterId>
      <timeStep unit="second" multiplier="3600"/>
      <startDate date="2013-05-19" time="22:00:00"/>
      <endDate date="2013-05-20" time="00:00:00"/>
      <missVal>-999.0</missVal>
      <units>m</units>
    </header>
    <event date="2013-05-19" time="22:00:00" value="1.25"/>
    <event date="2013-05-20" time="00:00:00" value="3.75"/>
  </series>
</TimeSeries>
""",
                encoding="utf-8",
            )
            loaded = self.problem.read_seed_timeseries(sparse_xml)
            self.assertIsNotNone(loaded)
            ts = loaded[0]["x"]
            np.testing.assert_allclose(ts.times, [0.0, 3600.0, 7200.0])
            self.assertAlmostEqual(ts.values[0], 1.25, 1e-12)
            self.assertTrue(np.isnan(ts.values[1]))
            self.assertAlmostEqual(ts.values[2], 3.75, 1e-12)

            misaligned_xml = Path(tmpdir) / "misaligned_seed.xml"
            misaligned_xml.write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<TimeSeries xmlns="http://www.wldelft.nl/fews/PI" version="1.2">
  <timeZone>0.0</timeZone>
  <series>
    <header>
      <type>instantaneous</type>
      <locationId>States</locationId>
      <parameterId>X</parameterId>
      <timeStep unit="second" multiplier="3600"/>
      <startDate date="2013-05-19" time="22:00:00"/>
      <endDate date="2013-05-20" time="00:00:00"/>
      <missVal>-999.0</missVal>
      <units>m</units>
    </header>
    <event date="2013-05-19" time="22:30:00" value="1.25"/>
  </series>
</TimeSeries>
""",
                encoding="utf-8",
            )
            with self.assertLogs("rtctools", level="WARNING"):
                self.assertIsNone(self.problem.read_seed_timeseries(misaligned_xml))


class TestCSVMixinReadSeedTimeseries(TestCase):
    def setUp(self):
        self.problem = CSVModel()
        self.problem.pre()

    def test_read_valid_csv_seed(self):
        seed_path = Path(data_path()) / "timeseries_import.csv"
        loaded = self.problem.read_seed_timeseries(seed_path)
        self.assertIsNotNone(loaded)
        self.assertEqual(len(loaded), 1)
        self.assertIn("constant_input", loaded[0])
        self.assertAlmostEqual(loaded[0]["constant_input"].values[0], 1.0, 1e-6)

        # Also works without explicit .csv extension
        loaded_stem = self.problem.read_seed_timeseries(Path(data_path()) / "timeseries_import")
        self.assertIsNotNone(loaded_stem)
        self.assertIn("constant_input", loaded_stem[0])

    def test_read_missing_and_malformed_and_all_nan_csv(self):
        self.assertIsNone(
            self.problem.read_seed_timeseries(Path(data_path()) / "does_not_exist.csv")
        )
        with TemporaryDirectory() as tmpdir:
            bad = Path(tmpdir) / "bad.csv"
            bad.write_text("not,a,valid\ncsv,file\n", encoding="utf-8")
            with self.assertLogs("rtctools", level="WARNING") as logs:
                self.assertIsNone(self.problem.read_seed_timeseries(bad))
            self.assertFalse(any(r.levelname == "ERROR" for r in logs.records))

            nonnumeric = Path(tmpdir) / "nonnumeric.csv"
            nonnumeric.write_text(
                "time,x\n2000-01-01 00:00:00,1.0\n2000-01-01 01:00:00,oops\n",
                encoding="utf-8",
            )
            with self.assertLogs("rtctools", level="WARNING"):
                self.assertIsNone(self.problem.read_seed_timeseries(nonnumeric))

            all_nan = Path(tmpdir) / "nan.csv"
            all_nan.write_text(
                "time,x\n2000-01-01 00:00:00,nan\n2000-01-01 01:00:00,nan\n",
                encoding="utf-8",
            )
            self.assertIsNone(self.problem.read_seed_timeseries(all_nan))

    def test_read_ensemble_csv_seed(self):
        problem = CSVEnsembleModel(data_path())
        problem.pre()

        with TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            for idx, member_name in enumerate(problem._CSVMixin__ensemble["name"]):
                member_dir = base / str(member_name)
                member_dir.mkdir(parents=True, exist_ok=True)
                (member_dir / "seed.csv").write_text(
                    f"time,x\n2000-01-01 00:00:00,{idx + 1.0}\n2000-01-01 01:00:00,{idx + 2.0}\n",
                    encoding="utf-8",
                )

            loaded = problem.read_seed_timeseries(base / "seed.csv")
            self.assertIsNotNone(loaded)
            self.assertEqual(len(loaded), problem.ensemble_size)
            for idx in range(problem.ensemble_size):
                self.assertIn("x", loaded[idx])
                self.assertAlmostEqual(loaded[idx]["x"].values[0], idx + 1.0, 1e-6)


@unittest.skipUnless(HAS_NETCDF, "netCDF4 is not installed")
class TestNetCDFMixinReadSeedTimeseries(TestCase):
    def setUp(self):
        self.problem = NetCDFModel()
        self.problem.pre()

    def test_read_valid_netcdf_seed(self):
        seed_path = Path(data_path()) / "timeseries_import.nc"
        loaded = self.problem.read_seed_timeseries(seed_path)
        self.assertIsNotNone(loaded)
        self.assertGreaterEqual(len(loaded), 1)
        self.assertGreater(len(loaded[0]), 0)

        # Also works without explicit .nc extension
        loaded_stem = self.problem.read_seed_timeseries(Path(data_path()) / "timeseries_import")
        self.assertIsNotNone(loaded_stem)
        self.assertEqual(set(loaded_stem[0].keys()), set(loaded[0].keys()))

    def test_read_missing_and_malformed_netcdf_seed(self):
        self.assertIsNone(
            self.problem.read_seed_timeseries(Path(data_path()) / "does_not_exist.nc")
        )
        with TemporaryDirectory() as tmpdir:
            bad = Path(tmpdir) / "bad.nc"
            bad.write_bytes(b"not a netcdf file")
            self.assertIsNone(self.problem.read_seed_timeseries(bad))

    def test_read_netcdf_value_conversion_failure_returns_none(self):
        seed_path = Path(data_path()) / "timeseries_import.nc"
        with (
            unittest.mock.patch(
                "rtctools.data.netcdf.ImportDataset.read_timeseries_values",
                return_value=np.array(["not_a_number"]),
            ),
            self.assertLogs("rtctools", level="WARNING"),
        ):
            self.assertIsNone(self.problem.read_seed_timeseries(seed_path))
