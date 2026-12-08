import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import casadi as ca
import numpy as np

from rtctools._internal.alias_tools import AliasDict, AliasRelation
from rtctools.optimization.collocated_integrated_optimization_problem import (
    CollocatedIntegratedOptimizationProblem,
)
from rtctools.optimization.csv_mixin import CSVMixin
from rtctools.optimization.goal_programming_mixin import Goal, GoalProgrammingMixin
from rtctools.optimization.homotopy_mixin import HomotopyMixin
from rtctools.optimization.io_mixin import IOMixin
from rtctools.optimization.modelica_mixin import ModelicaMixin
from rtctools.optimization.optimization_problem import OptimizationProblem
from rtctools.optimization.pi_mixin import PIMixin
from rtctools.optimization.seed_mixin import SeedMixin, SeedOptions
from rtctools.optimization.timeseries import Timeseries

from ..test_case import TestCase
from .data_path import data_path


class _DuckTypedIOMixin:
    """Minimal IO mixin that intentionally does NOT inherit from IOMixin."""

    def __init__(self, seed_map=None, **kwargs):
        super().__init__(**kwargs)
        self._seed_map = seed_map or {}
        self._default_seed_dict = AliasDict(AliasRelation())
        self._default_seed_dict["x"] = Timeseries(
            np.array([0.0, 3600.0, 7200.0]), np.array([10.0, 20.0, 30.0])
        )
        self.read_calls = []

    def pre(self):
        pass

    def times(self, variable=None):
        return np.array([0.0, 3600.0, 7200.0])

    @property
    def alias_relation(self):
        return AliasRelation()

    def seed(self, ensemble_member):
        return self._default_seed_dict

    def read_seed_timeseries(self, path, **kwargs):
        self.read_calls.append((Path(path), kwargs))
        return self._seed_map.get(Path(path).name)


class _DummySeedProblem(SeedMixin, _DuckTypedIOMixin, OptimizationProblem):
    def __init__(self, seed_options, seed_map=None):
        self._opts = seed_options
        _DuckTypedIOMixin.__init__(self, seed_map=seed_map)

    def seed_options(self) -> SeedOptions:
        return self._opts


_DummySeedProblem.__abstractmethods__ = frozenset()


class TestSeedOptionsValidation(TestCase):
    def test_valid_defaults(self):
        opts = SeedOptions()
        self.assertIsNone(opts.seed_timeseries)
        self.assertEqual(opts.tail_extrapolation, "default")
        self.assertEqual(opts.reader_options, {})

    def test_single_path_is_accepted(self):
        self.assertEqual(SeedOptions(seed_timeseries="seed.xml").seed_timeseries, "seed.xml")
        self.assertEqual(
            SeedOptions(seed_timeseries=Path("seed.xml")).seed_timeseries, Path("seed.xml")
        )

    def test_sequence_of_paths_raises(self):
        for invalid in (["a.xml", "b.xml"], ("a.xml",), [Path("a.xml")], 42):
            with self.assertRaises(TypeError):
                SeedOptions(seed_timeseries=invalid)

    def test_invalid_tail_extrapolation_raises(self):
        with self.assertRaises(ValueError):
            SeedOptions(tail_extrapolation="extrapolate_linear")

    def test_empty_path_raises(self):
        for invalid in ("", "   "):
            with self.assertRaises(ValueError):
                SeedOptions(seed_timeseries=invalid)


class TestSeedMixinMergeTimeseries(TestCase):
    def test_exact_match_nan_hole_and_interior_interpolation(self):
        target_times = np.array([0.0, 1800.0, 3600.0, 5400.0, 7200.0, 10800.0])
        seed_ts = Timeseries(
            np.array([0.0, 3600.0, 7200.0]),
            np.array([1.0, 5.0, np.nan]),
        )
        default_vals = np.array([-1.0, -2.0, -3.0, -4.0, -5.0, -6.0])

        merged_default = SeedMixin._merge_timeseries(
            target_times, seed_ts, default_vals, tail_extrapolation="default"
        )
        # t=0 exact -> 1.0; t=1800 interpolated -> 3.0; t=3600 exact -> 5.0;
        # t=5400 bracketed by (5.0, nan) -> default -4.0; t=7200 nan -> default -5.0;
        # t=10800 beyond tail -> default -6.0
        np.testing.assert_allclose(merged_default, [1.0, 3.0, 5.0, -4.0, -5.0, -6.0])

        merged_hold = SeedMixin._merge_timeseries(
            target_times, seed_ts, default_vals, tail_extrapolation="hold_last"
        )
        # Last finite point is (3600.0, 5.0), so every later timestamp carries 5.0, including
        # t=7200 where the seed file has a NaN value on the target grid.
        np.testing.assert_allclose(merged_hold, [1.0, 3.0, 5.0, 5.0, 5.0, 5.0])

    def test_hold_last_fills_trailing_nan_on_target_grid(self):
        # Delft-FEWS seed export: the file covers the full target grid, but values after the
        # previous run's forecast end are missing (NaN).
        target_times = np.array([0.0, 3600.0, 7200.0, 10800.0])
        seed_ts = Timeseries(target_times.copy(), np.array([2.0, 4.0, np.nan, np.nan]))
        default_vals = np.array([-1.0, -2.0, -3.0, -4.0])

        merged_default = SeedMixin._merge_timeseries(
            target_times, seed_ts, default_vals, tail_extrapolation="default"
        )
        np.testing.assert_allclose(merged_default, [2.0, 4.0, -3.0, -4.0])

        merged_hold = SeedMixin._merge_timeseries(
            target_times, seed_ts, default_vals, tail_extrapolation="hold_last"
        )
        np.testing.assert_allclose(merged_hold, [2.0, 4.0, 4.0, 4.0])

    def test_rolling_horizon_tail_hold_last(self):
        # Operational rolling-horizon case: seed ends one hour before forecast end
        target_times = np.array([0.0, 3600.0, 7200.0, 10800.0])
        seed_ts = Timeseries(np.array([0.0, 3600.0, 7200.0]), np.array([2.0, 4.0, 6.0]))
        default_vals = np.zeros(4)

        merged_default = SeedMixin._merge_timeseries(
            target_times, seed_ts, default_vals, tail_extrapolation="default"
        )
        np.testing.assert_allclose(merged_default, [2.0, 4.0, 6.0, 0.0])

        merged_hold = SeedMixin._merge_timeseries(
            target_times, seed_ts, default_vals, tail_extrapolation="hold_last"
        )
        np.testing.assert_allclose(merged_hold, [2.0, 4.0, 6.0, 6.0])

    def test_timestamp_tolerance_matches_preceding_and_following_neighbors(self):
        # Target slightly greater than the last seed timestamp (e.g. 0.1 + 0.2 > 0.3)
        seed_ts = Timeseries(np.array([0.0, 0.3]), np.array([10.0, 20.0]))
        target_times = np.array([0.0, 0.1 + 0.2])
        default_vals = np.array([-1.0, -2.0])
        merged = SeedMixin._merge_timeseries(
            target_times, seed_ts, default_vals, tail_extrapolation="default"
        )
        np.testing.assert_allclose(merged, [10.0, 20.0])

        # Target slightly greater than an interior seed timestamp whose next neighbor is NaN
        seed_ts_interior = Timeseries(np.array([0.0, 0.3, 1.0]), np.array([10.0, 20.0, np.nan]))
        target_interior = np.array([0.0, 0.1 + 0.2, 1.0 - 5e-7])
        default_interior = np.array([-1.0, -2.0, -3.0])
        merged_interior = SeedMixin._merge_timeseries(
            target_interior, seed_ts_interior, default_interior, tail_extrapolation="default"
        )
        np.testing.assert_allclose(merged_interior, [10.0, 20.0, -3.0])

    def test_vector_valued_timeseries_merge_and_array_default_seed(self):
        target_times = np.array([0.0, 1.0, 2.0, 3.0])
        seed_ts = Timeseries(
            np.array([0.0, 2.0]),
            np.array([[1.0, 10.0], [np.nan, 30.0]]),
        )
        default_vals = np.array(
            [[-1.0, -2.0], [-3.0, -4.0], [-5.0, -6.0], [-7.0, -8.0]], dtype=np.float64
        )

        merged_default = SeedMixin._merge_timeseries(
            target_times, seed_ts, default_vals, tail_extrapolation="default"
        )
        # Comp 0: t=0->1.0, t=1 bracketed by (1.0, nan)->-3.0, t=2 nan->-5.0, t=3 tail->-7.0
        # Comp 1: t=0->10.0, t=1 interp->20.0, t=2->30.0, t=3 tail->-8.0
        np.testing.assert_allclose(
            merged_default,
            [[1.0, 10.0], [-3.0, 20.0], [-5.0, 30.0], [-7.0, -8.0]],
        )

        merged_hold = SeedMixin._merge_timeseries(
            target_times, seed_ts, default_vals, tail_extrapolation="hold_last"
        )
        # Comp 0 last finite is (0.0, 1.0) so t=1, t=2 (NaN) and t=3 all carry 1.0
        # Comp 1 last finite is (2.0, 30.0) so t=3 carries 30.0
        np.testing.assert_allclose(
            merged_hold,
            [[1.0, 10.0], [1.0, 20.0], [1.0, 30.0], [1.0, 30.0]],
        )

        # Also verify a one-sample vector Timeseries (whose singleton timestep axis is
        # stripped by Timeseries.__init__) merges without raising ValueError
        one_sample_vec = Timeseries(np.array([0.0]), np.array([[1.0, 2.0]]))
        merged_one = SeedMixin._merge_timeseries(
            np.array([0.0, 1.0]),
            one_sample_vec,
            np.array([[-1.0, -2.0], [-3.0, -4.0]]),
            tail_extrapolation="hold_last",
        )
        np.testing.assert_allclose(merged_one, [[1.0, 2.0], [1.0, 2.0]])

        # Also verify SeedMixin.seed() handles array-valued constant default + vector external seed
        class _VectorDefaultSeedProblem(_DummySeedProblem):
            def times(self, variable=None):
                return np.array([0.0, 1.0, 2.0])

        vec_ext = [
            {
                "v": Timeseries(
                    np.array([0.0, 1.0, 2.0]),
                    np.array([[1.0, 2.0], [np.nan, 4.0], [5.0, np.nan]]),
                )
            }
        ]
        problem = _VectorDefaultSeedProblem(
            seed_options=SeedOptions(seed_timeseries="vec.xml"),
            seed_map={"vec.xml": vec_ext},
        )
        problem._default_seed_dict["v"] = np.array([10.0, 20.0])
        problem.pre()
        seeded = problem.seed(0)
        np.testing.assert_allclose(
            seeded["v"].values,
            [[1.0, 2.0], [10.0, 4.0], [5.0, 20.0]],
        )

    def test_one_sample_vector_default_timeseries_is_normalized(self):
        class _OneStepProblem(_DummySeedProblem):
            def times(self, variable=None):
                return np.array([0.0])

        ext = [{"v": Timeseries(np.array([0.0]), np.array([[1.0, np.nan]]))}]
        problem = _OneStepProblem(
            seed_options=SeedOptions(seed_timeseries="vec.xml"),
            seed_map={"vec.xml": ext},
        )
        problem._default_seed_dict["v"] = Timeseries(np.array([0.0]), np.array([[10.0, 20.0]]))
        problem.pre()
        seeded = problem.seed(0)
        np.testing.assert_allclose(np.atleast_2d(seeded["v"].values), [[1.0, 20.0]])

    def test_default_seed_resampling_uses_configured_interpolation_method(self):
        class _PiecewiseProblem(_DummySeedProblem):
            def times(self, variable=None):
                return np.array([0.0, 1.0, 2.0])

            def interpolation_method(self, variable=None):
                return self.INTERPOLATION_PIECEWISE_CONSTANT_FORWARD

        ext = [{"x": Timeseries(np.array([0.0, 1.0, 2.0]), np.array([5.0, np.nan, 6.0]))}]
        problem = _PiecewiseProblem(
            seed_options=SeedOptions(seed_timeseries="pw.xml"),
            seed_map={"pw.xml": ext},
        )
        problem._default_seed_dict["x"] = Timeseries(np.array([0.0, 2.0]), np.array([0.0, 2.0]))
        problem.pre()
        seeded = problem.seed(0)
        # At t=1.0, external seed is NaN, so forward piecewise-constant default must yield 0.0
        np.testing.assert_allclose(seeded["x"].values, [5.0, 0.0, 6.0])

    def test_unsorted_seed_timestamps_are_sorted_before_merge(self):
        seed_ts = Timeseries(np.array([7200.0, 0.0, 3600.0]), np.array([30.0, 10.0, 20.0]))
        target_times = np.array([0.0, 1800.0, 3600.0, 7200.0])
        default_vals = np.zeros(4)

        merged = SeedMixin._merge_timeseries(
            target_times, seed_ts, default_vals, tail_extrapolation="default"
        )
        np.testing.assert_allclose(merged, [10.0, 15.0, 20.0, 30.0])

    def test_time_independent_vector_extra_variable_preserved_as_array(self):
        vec_sym = ca.MX.sym("vec_extra", 2)

        class _VectorExtraProblem(_DummySeedProblem):
            @property
            def extra_variables(self):
                return [vec_sym]

            @property
            def initial_time(self):
                return 0.0

        ext = [
            {
                "vec_extra": Timeseries(
                    np.array([0.0, 3600.0]),
                    np.array([[1.0, np.nan], [3.0, 4.0]]),
                )
            }
        ]
        problem = _VectorExtraProblem(
            seed_options=SeedOptions(seed_timeseries="extra.xml"),
            seed_map={"extra.xml": ext},
        )
        problem._default_seed_dict["vec_extra"] = np.array([10.0, 20.0])
        problem.pre()
        seeded = problem.seed(0)
        self.assertIsInstance(seeded["vec_extra"], np.ndarray)
        self.assertEqual(seeded["vec_extra"].shape, (2,))
        np.testing.assert_allclose(seeded["vec_extra"], [1.0, 20.0])

    def test_scalar_timestep_ndarray_default_vs_vector_component_default(self):
        vec3_sym = ca.MX.sym("v3", 3)

        class _ScalarAndVecProblem(_DummySeedProblem):
            def times(self, variable=None):
                return np.array([0.0, 1.0, 2.0])

            @property
            def differentiated_states(self):
                return ["s"]

            @property
            def path_variables(self):
                return [vec3_sym]

        ext = [
            {
                "s": Timeseries(np.array([0.0, 1.0, 2.0]), np.array([10.0, np.nan, 30.0])),
                "v3": Timeseries(
                    np.array([0.0, 1.0, 2.0]),
                    np.array([[1.0, np.nan, 3.0], [np.nan, 5.0, np.nan], [7.0, 8.0, 9.0]]),
                ),
            }
        ]
        problem = _ScalarAndVecProblem(
            seed_options=SeedOptions(seed_timeseries="mixed.xml"),
            seed_map={"mixed.xml": ext},
        )
        # Scalar variable 's' has one ndarray value per timestep (shape (3,), NOT 3 components)
        problem._default_seed_dict["s"] = np.array([-1.0, -2.0, -3.0])
        # Vector variable 'v3' (size 3) has a constant 3-component vector on the 3-timestep grid
        problem._default_seed_dict["v3"] = np.array([100.0, 200.0, 300.0])

        problem.pre()
        seeded = problem.seed(0)
        self.assertEqual(seeded["s"].values.shape, (3,))
        np.testing.assert_allclose(seeded["s"].values, [10.0, -2.0, 30.0])
        self.assertEqual(seeded["v3"].values.shape, (3, 3))
        np.testing.assert_allclose(
            seeded["v3"].values,
            [[1.0, 200.0, 3.0], [100.0, 5.0, 300.0], [7.0, 8.0, 9.0]],
        )


class TestSeedMixinLoading(TestCase):
    def test_seed_mixin_does_not_require_io_mixin(self):
        self.assertNotIn(IOMixin, _DummySeedProblem.__mro__)

    def test_external_seed_applied_on_first_solve_only(self):
        seed_1 = [{"x": Timeseries(np.array([0.0, 3600.0]), np.array([1.0, 2.0]))}]
        problem = _DummySeedProblem(
            seed_options=SeedOptions(
                seed_timeseries="seed1.xml",
                tail_extrapolation="hold_last",
                reader_options={"option": 1},
            ),
            seed_map={"seed1.xml": seed_1},
        )
        problem.pre()
        self.assertTrue(problem.using_external_seed)
        self.assertEqual(problem.external_seed_path, Path("seed1.xml"))
        self.assertEqual(problem.read_calls, [(Path("seed1.xml"), {"option": 1})])

        # First solve: external seed with hold_last tail; cached default seed is not mutated
        np.testing.assert_allclose(problem.seed(0)["x"].values, [1.0, 2.0, 2.0])
        np.testing.assert_allclose(problem._default_seed_dict["x"].values, [10.0, 20.0, 30.0])

        # Later goal programming priorities use the default (previous results) seed
        problem._gp_first_run = False
        np.testing.assert_allclose(problem.seed(0)["x"].values, [10.0, 20.0, 30.0])

    def test_unusable_seed_file_warns_and_uses_default_seed(self):
        # None: missing/unreadable/all-NaN file; []: reader found no ensemble members
        for name, seed_map in (("missing.xml", {}), ("empty.xml", {"empty.xml": []})):
            problem = _DummySeedProblem(
                seed_options=SeedOptions(seed_timeseries=name), seed_map=seed_map
            )
            with self.assertLogs("rtctools", level="WARNING") as cm:
                problem.pre()
            self.assertTrue(any("Using the default seed" in msg for msg in cm.output))
            self.assertFalse(problem.using_external_seed)
            self.assertIsNone(problem.external_seed_path)
            self.assertIsNone(problem.seed_timeseries(0))
            np.testing.assert_allclose(problem.seed(0)["x"].values, [10.0, 20.0, 30.0])

    def test_reader_error_warns_and_uses_default_seed(self):
        for exc in (OSError("permission denied"), ValueError("bad path")):

            class _RaisingSeedProblem(_DummySeedProblem):
                def read_seed_timeseries(self, path, _exc=exc, **kwargs):
                    raise _exc

            problem = _RaisingSeedProblem(seed_options=SeedOptions(seed_timeseries="seed.xml"))
            with self.assertLogs("rtctools", level="WARNING") as cm:
                problem.pre()
            self.assertTrue(any(str(exc) in msg for msg in cm.output))
            self.assertFalse(problem.using_external_seed)
            np.testing.assert_allclose(problem.seed(0)["x"].values, [10.0, 20.0, 30.0])

    def test_seeding_disabled_does_not_read_or_warn(self):
        problem = _DummySeedProblem(seed_options=SeedOptions())
        with self.assertNoLogs("rtctools", level="WARNING"):
            problem.pre()
        self.assertEqual(problem.read_calls, [])
        self.assertFalse(problem.using_external_seed)
        np.testing.assert_allclose(problem.seed(0)["x"].values, [10.0, 20.0, 30.0])

    def test_pre_resets_previously_loaded_seed(self):
        seed_1 = [{"x": Timeseries(np.array([0.0, 3600.0]), np.array([1.0, 2.0]))}]
        problem = _DummySeedProblem(
            seed_options=SeedOptions(seed_timeseries="seed1.xml"),
            seed_map={"seed1.xml": seed_1},
        )
        problem.pre()
        self.assertTrue(problem.using_external_seed)

        problem._opts = SeedOptions(seed_timeseries="missing.xml")
        with self.assertLogs("rtctools", level="WARNING"):
            problem.pre()
        self.assertFalse(problem.using_external_seed)
        np.testing.assert_allclose(problem.seed(0)["x"].values, [10.0, 20.0, 30.0])

    def test_combining_with_homotopy_mixin_raises(self):
        class _SeedHomotopyProblem(
            SeedMixin, HomotopyMixin, _DuckTypedIOMixin, OptimizationProblem
        ):
            def seed_options(self) -> SeedOptions:
                return SeedOptions(seed_timeseries="seed.xml")

        _SeedHomotopyProblem.__abstractmethods__ = frozenset()
        problem = object.__new__(_SeedHomotopyProblem)
        with self.assertRaises(TypeError):
            problem.pre()


class _PISeededModel(SeedMixin, PIMixin, ModelicaMixin, CollocatedIntegratedOptimizationProblem):
    pi_parameter_config_basenames = ["rtcParameterConfig", "rtcParameterConfig_extra"]
    pi_check_for_duplicate_parameters = True
    pi_binary_timeseries = False
    pi_validate_timeseries = False

    def __init__(self, seed_path):
        self._seed_path = seed_path
        super().__init__(
            input_folder=data_path(),
            output_folder=data_path(),
            model_name="Model",
            model_folder=data_path(),
        )

    def seed_options(self) -> SeedOptions:
        return SeedOptions(seed_timeseries=self._seed_path, tail_extrapolation="hold_last")

    def objective(self, ensemble_member):
        xf = self.state_at("x", self.times("x")[-1], ensemble_member=ensemble_member)
        return xf**2

    def compiler_options(self):
        compiler_options = super().compiler_options()
        compiler_options["cache"] = False
        compiler_options["library_folders"] = []
        return compiler_options


class _CSVSeededModel(SeedMixin, CSVMixin, ModelicaMixin, CollocatedIntegratedOptimizationProblem):
    def __init__(self, seed_path):
        self._seed_path = seed_path
        super().__init__(
            input_folder=data_path(),
            output_folder=data_path(),
            model_name="Model",
            model_folder=data_path(),
        )

    def seed_options(self) -> SeedOptions:
        return SeedOptions(seed_timeseries=self._seed_path)

    def objective(self, ensemble_member):
        xf = self.state_at("x", self.times()[-1])
        return xf**2

    def compiler_options(self):
        compiler_options = super().compiler_options()
        compiler_options["cache"] = False
        compiler_options["library_folders"] = []
        return compiler_options


class TestSeedMixinEndToEnd(TestCase):
    def test_pi_model_solves_with_external_seed(self):
        def series(location, parameter, values):
            events = "\n".join(
                f'    <event date="{d}" time="{t}" value="{v}"/>'
                for (d, t), v in zip(
                    [
                        ("2013-05-19", "22:00:00"),
                        ("2013-05-19", "23:00:00"),
                        ("2013-05-20", "00:00:00"),
                        ("2013-05-20", "01:00:00"),
                        ("2013-05-20", "02:00:00"),
                    ],
                    values,
                    strict=True,
                )
            )
            return f"""  <series>
    <header>
      <type>instantaneous</type>
      <locationId>{location}</locationId>
      <parameterId>{parameter}</parameterId>
      <timeStep unit="second" multiplier="3600"/>
      <startDate date="2013-05-19" time="22:00:00"/>
      <endDate date="2013-05-20" time="02:00:00"/>
      <missVal>-999.0</missVal>
      <units>-</units>
    </header>
{events}
  </series>"""

        with TemporaryDirectory() as tmpdir:
            seed_xml = Path(tmpdir) / "decision_seed.xml"
            # Distinctive seed values for actual Model.mo decision variables x and u
            seed_xml.write_text(
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<TimeSeries xmlns="http://www.wldelft.nl/fews/PI" version="1.2">\n'
                "  <timeZone>0.0</timeZone>\n"
                + series("States", "X", [0.75, 0.85, 0.95, 1.05, 1.15])
                + "\n"
                + series("Controls", "U", [0.25, 0.35, 0.45, 0.55, 0.65])
                + "\n</TimeSeries>\n",
                encoding="utf-8",
            )
            problem = _PISeededModel(seed_xml)
            problem.pre()
            _, _, _, _, _, x0, _ = problem.transcribe()
            x0_arr = np.asarray(x0, dtype=np.float64).ravel()
            inds = problem._collint_variable_indices_as_lists[0]
            x_x0 = x0_arr[inds["x"]] * problem.variable_nominal("x")
            u_x0 = x0_arr[inds["u"]] * problem.variable_nominal("u")
            # Verify the distinctive external seed values actually reached the solver's x0
            self.assertTrue(np.any(np.isclose(x_x0, 1.05)))
            self.assertTrue(np.any(np.isclose(u_x0, 0.55)))

            self.assertTrue(problem.optimize(preprocessing=False))
            self.assertTrue(problem.using_external_seed)
            self.assertLess(abs(problem.objective_value), 1e-6)

    def test_csv_model_solves_with_external_seed(self):
        with TemporaryDirectory() as tmpdir:
            seed_csv = Path(tmpdir) / "decision_seed.csv"
            # Distinctive seed values for actual Model.mo decision variables x and u
            seed_csv.write_text(
                "time,x,u\n"
                "2013-05-19 22:00:00,0.75,0.25\n"
                "2013-05-19 23:00:00,0.85,0.35\n"
                "2013-05-20 00:00:00,0.95,0.45\n"
                "2013-05-20 01:00:00,1.05,0.55\n"
                "2013-05-20 02:00:00,1.15,0.65\n",
                encoding="utf-8",
            )
            problem = _CSVSeededModel(seed_csv)
            problem.pre()
            _, _, _, _, _, x0, _ = problem.transcribe()
            x0_arr = np.asarray(x0, dtype=np.float64).ravel()
            inds = problem._collint_variable_indices_as_lists[0]
            x_x0 = x0_arr[inds["x"]] * problem.variable_nominal("x")
            u_x0 = x0_arr[inds["u"]] * problem.variable_nominal("u")
            # Verify the distinctive external seed values actually reached the solver's x0
            self.assertTrue(np.any(np.isclose(x_x0, 1.05)))
            self.assertTrue(np.any(np.isclose(u_x0, 0.55)))

            self.assertTrue(problem.optimize(preprocessing=False))
            self.assertTrue(problem.using_external_seed)
            self.assertLess(abs(problem.objective_value), 1e-6)

    def test_failed_seeded_solve_is_reported_without_retry(self):
        class _FailingPISeededModel(_PISeededModel):
            solve_count = 0

            def solver_success(self, solver_stats, log_solver_failure_as_error):
                self.solve_count += 1
                return False, logging.INFO

        problem = _FailingPISeededModel(Path(data_path()) / "timeseries_import.xml")
        self.assertFalse(problem.optimize())
        self.assertEqual(problem.solve_count, 1)
        self.assertTrue(problem.using_external_seed)


class _StateAtGoal(Goal):
    function_range = (-10.0, 10.0)
    target_min = 0.0

    def __init__(self, t, priority):
        self.t = t
        self.priority = priority

    def function(self, optimization_problem, ensemble_member):
        return optimization_problem.state_at("x", self.t, ensemble_member)


class _SeededGPModel(
    SeedMixin,
    GoalProgrammingMixin,
    ModelicaMixin,
    CollocatedIntegratedOptimizationProblem,
):
    def __init__(self, seed_data):
        self._seed_data = seed_data
        self.seed_trace = []
        super().__init__(
            input_folder=data_path(),
            output_folder=data_path(),
            model_folder=data_path(),
            model_name="ModelHomotopyParameter",
        )

    def seed_options(self) -> SeedOptions:
        return SeedOptions(seed_timeseries="dummy.xml")

    def read_seed_timeseries(self, path, **kwargs):
        return self._seed_data

    def parameters(self, ensemble_member):
        # A model written for homotopy is solved directly with its homotopy parameter at 1.0.
        parameters = super().parameters(ensemble_member)
        parameters["theta"] = 1.0
        return parameters

    def times(self, variable=None):
        return np.linspace(0.0, 1.0, 11)

    def goals(self):
        return [_StateAtGoal(0.5, priority=1), _StateAtGoal(1.0, priority=2)]

    def seed(self, ensemble_member):
        seed = super().seed(ensemble_member)
        x_seed = seed["x"]
        x_values = x_seed.values if isinstance(x_seed, Timeseries) else x_seed
        self.seed_trace.append((self._gp_first_run, np.array(x_values, dtype=np.float64)))
        return seed

    def compiler_options(self):
        compiler_options = super().compiler_options()
        compiler_options["cache"] = False
        compiler_options["library_folders"] = []
        return compiler_options


class TestSeedMixinAdditionalEdgeCases(TestCase):
    def test_goal_programming_uses_external_seed_for_first_priority_only(self):
        t = np.linspace(0.0, 1.0, 11)
        problem = _SeededGPModel(
            seed_data=[
                {"x": Timeseries(t, np.full_like(t, 0.123)), "u": Timeseries(t, np.zeros_like(t))}
            ]
        )
        self.assertTrue(problem.optimize())
        self.assertTrue(problem.using_external_seed)

        first_priority = [x for first_run, x in problem.seed_trace if first_run]
        later_priorities = [x for first_run, x in problem.seed_trace if not first_run]
        self.assertTrue(first_priority)
        self.assertTrue(later_priorities)
        for x in first_priority:
            np.testing.assert_allclose(x, 0.123)
        # Later priorities are seeded with the previous priority's results (x(0) = 1.1)
        for x in later_priorities:
            self.assertFalse(np.allclose(x, 0.123))

    def test_ensemble_broadcasting_and_per_member_seeds(self):
        single_member_seed = [{"x": Timeseries(np.array([0.0, 3600.0]), np.array([1.5, 2.5]))}]
        problem_single = _DummySeedProblem(
            seed_options=SeedOptions(seed_timeseries="s.xml"),
            seed_map={"s.xml": single_member_seed},
        )
        problem_single.pre()
        self.assertAlmostEqual(problem_single.seed_timeseries(0)["x"].values[0], 1.5, 1e-12)
        # Member 1 uses member 0 when the seed file has only 1 member
        self.assertAlmostEqual(problem_single.seed_timeseries(1)["x"].values[0], 1.5, 1e-12)

        two_member_seed = [
            {"x": Timeseries(np.array([0.0, 3600.0]), np.array([1.0, 2.0]))},
            {"x": Timeseries(np.array([0.0, 3600.0]), np.array([5.0, 6.0]))},
        ]
        problem_multi = _DummySeedProblem(
            seed_options=SeedOptions(seed_timeseries="m.xml"),
            seed_map={"m.xml": two_member_seed},
        )
        problem_multi.pre()
        self.assertAlmostEqual(problem_multi.seed_timeseries(0)["x"].values[0], 1.0, 1e-12)
        self.assertAlmostEqual(problem_multi.seed_timeseries(1)["x"].values[0], 5.0, 1e-12)

    def test_non_equidistant_grid_merge(self):
        target_times = np.array([0.0, 600.0, 1800.0, 5400.0, 9000.0])
        seed_ts = Timeseries(np.array([0.0, 1800.0, 7200.0]), np.array([0.0, 3.0, 9.0]))
        default_vals = np.full(len(target_times), -1.0)

        merged = SeedMixin._merge_timeseries(
            target_times, seed_ts, default_vals, tail_extrapolation="hold_last"
        )
        # t=0 -> 0.0; t=600 -> 1/3 * 3.0 = 1.0; t=1800 -> 3.0;
        # t=5400 -> 3.0 + (3600/5400)*(9.0-3.0) = 7.0; t=9000 -> hold_last 9.0
        np.testing.assert_allclose(merged, [0.0, 1.0, 3.0, 7.0, 9.0])

    def test_missing_read_seed_timeseries_method_raises_only_when_configured(self):
        class _NoReaderProblem(SeedMixin, OptimizationProblem):
            def __init__(self, opts):
                self._opts = opts

            def pre(self):
                super().pre()

            def seed_options(self) -> SeedOptions:
                return self._opts

        _NoReaderProblem.__abstractmethods__ = frozenset()

        # Disabled seeding does not call read_seed_timeseries()
        p_disabled = _NoReaderProblem(SeedOptions(seed_timeseries=None))
        p_disabled.pre()
        self.assertFalse(p_disabled.using_external_seed)

        # Enabled seeding without reader raises NotImplementedError
        p_enabled = _NoReaderProblem(SeedOptions(seed_timeseries="seed.xml"))
        with self.assertRaises(NotImplementedError):
            p_enabled.pre()
