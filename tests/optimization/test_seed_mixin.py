from pathlib import Path

import casadi as ca
import numpy as np

from rtctools._internal.alias_tools import AliasDict, AliasRelation
from rtctools._internal.caching import cached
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
        self.pre_count = 0
        self.post_count = 0
        self.optimize_calls = []
        self.clear_cache_calls = 0

    def pre(self):
        self.pre_count += 1

    def post(self):
        self.post_count += 1

    def times(self, variable=None):
        return np.array([0.0, 3600.0, 7200.0])

    @property
    def alias_relation(self):
        return AliasRelation()

    def seed(self, ensemble_member):
        return self._default_seed_dict

    def read_seed_timeseries(self, path, **kwargs):
        return self._seed_map.get(Path(path).name)

    def clear_transcription_cache(self):
        self.clear_cache_calls += 1

    def optimize(
        self,
        preprocessing=True,
        postprocessing=True,
        log_solver_failure_as_error=True,
    ):
        self.optimize_calls.append(
            {
                "using_external_seed": self.using_external_seed,
                "active_seed_path": self.active_seed_path,
                "log_solver_failure_as_error": log_solver_failure_as_error,
                "seed_x": self.seed(0)["x"].values.copy(),
                "solver_options": self.solver_options(),
            }
        )
        return self._outcomes.pop(0)


class _DummySeedProblem(SeedMixin, _DuckTypedIOMixin, OptimizationProblem):
    def __init__(self, seed_options, seed_map=None, outcomes=None):
        self._opts = seed_options
        self._outcomes = list(outcomes if outcomes is not None else [True])
        self._OptimizationProblem__mixed_integer = False
        _DuckTypedIOMixin.__init__(self, seed_map=seed_map)

    def seed_options(self) -> SeedOptions:
        return self._opts


_DummySeedProblem.__abstractmethods__ = frozenset()


class TestSeedOptionsValidation(TestCase):
    def test_valid_defaults(self):
        opts = SeedOptions()
        self.assertIsNone(opts.seed_timeseries)
        self.assertTrue(opts.fallback)
        self.assertEqual(opts.tail_extrapolation, "default")
        self.assertIsNone(opts.max_iter_seeded)
        self.assertEqual(opts.reader_options, {})

    def test_invalid_tail_extrapolation_raises(self):
        with self.assertRaises(ValueError):
            SeedOptions(tail_extrapolation="extrapolate_linear")

    def test_non_positive_max_iter_seeded_raises(self):
        for invalid in (0, -5, 1.5, 1.0, True, False, "10"):
            with self.assertRaises(ValueError):
                SeedOptions(max_iter_seeded=invalid)
        self.assertEqual(SeedOptions(max_iter_seeded=np.int64(25)).max_iter_seeded, 25)
        self.assertIs(type(SeedOptions(max_iter_seeded=np.int64(25)).max_iter_seeded), int)

    def test_invalid_homotopy_theta_start_raises(self):
        self.assertEqual(SeedOptions().homotopy_theta_start, 1.0)
        self.assertIsNone(SeedOptions(homotopy_theta_start=None).homotopy_theta_start)
        self.assertEqual(SeedOptions(homotopy_theta_start=0.5).homotopy_theta_start, 0.5)
        with self.assertRaises(ValueError):
            SeedOptions(homotopy_theta_start=-0.1)
        with self.assertRaises(ValueError):
            SeedOptions(homotopy_theta_start=1.1)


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
        # Last finite point is (3600.0, 5.0), so unmatched t=5400 and t=10800 carry 5.0,
        # while t=7200 is an explicit NaN grid match and preserves default -5.0.
        np.testing.assert_allclose(merged_hold, [1.0, 3.0, 5.0, 5.0, -5.0, 5.0])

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
        # Comp 0 last finite is (0.0, 1.0) so unmatched t=1 and t=3 carry 1.0 (t=2 stays -5.0)
        # Comp 1 last finite is (2.0, 30.0) so t=3 carries 30.0
        np.testing.assert_allclose(
            merged_hold,
            [[1.0, 10.0], [1.0, 20.0], [-5.0, 30.0], [1.0, 30.0]],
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

    def test_on_seed_fallback_invalidates_cached_parameter_dependent_seeds(self):
        class _CachedParamProblem(_DummySeedProblem):
            def __init__(self):
                super().__init__(seed_options=SeedOptions())
                self._theta_val = 1.0

            @cached
            def _default_seed(self, ensemble_member):
                return {
                    "x": Timeseries(
                        np.array([0.0, 3600.0]),
                        np.full(2, self._theta_val),
                    )
                }

            @cached
            def seed(self, ensemble_member):
                return self._default_seed(ensemble_member)

            @cached
            def bounds(self, ensemble_member=None):
                return {"x": (self._theta_val, 10.0)}

            @cached
            def history(self, ensemble_member):
                return {"x": Timeseries(np.array([0.0]), np.array([self._theta_val]))}

            @property
            @cached
            def __nominals(self):
                return {"x": 2.0 + self._theta_val}

            def get_nominal(self):
                return self.__nominals["x"]

        problem = _CachedParamProblem()
        np.testing.assert_allclose(problem.seed(0)["x"].values, [1.0, 1.0])
        np.testing.assert_allclose(problem._default_seed(0)["x"].values, [1.0, 1.0])
        self.assertEqual(problem.bounds()["x"], (1.0, 10.0))
        self.assertEqual(problem.bounds(0)["x"], (1.0, 10.0))
        np.testing.assert_allclose(problem.history(0)["x"].values, [1.0])
        self.assertEqual(problem.get_nominal(), 3.0)

        # Switch parameter (e.g. theta 1.0 -> 0.0) and trigger fallback cache clear
        problem._theta_val = 0.0
        problem.on_seed_fallback()
        np.testing.assert_allclose(problem.seed(0)["x"].values, [0.0, 0.0])
        np.testing.assert_allclose(problem._default_seed(0)["x"].values, [0.0, 0.0])
        self.assertEqual(problem.bounds()["x"], (0.0, 10.0))
        self.assertEqual(problem.bounds(0)["x"], (0.0, 10.0))
        np.testing.assert_allclose(problem.history(0)["x"].values, [0.0])
        self.assertEqual(problem.get_nominal(), 2.0)


class TestSeedMixinOrchestration(TestCase):
    def test_seed_mixin_does_not_require_io_mixin(self):
        self.assertNotIn(IOMixin, _DummySeedProblem.__mro__)

    def test_multi_seed_fallback_and_single_pre_post(self):
        seed_1 = [{"x": Timeseries(np.array([0.0, 3600.0]), np.array([1.0, 2.0]))}]
        seed_2 = [{"x": Timeseries(np.array([0.0, 3600.0]), np.array([3.0, 4.0]))}]

        problem = _DummySeedProblem(
            seed_options=SeedOptions(
                seed_timeseries=["seed1.xml", "seed2.xml"],
                fallback=True,
                tail_extrapolation="hold_last",
                max_iter_seeded=75,
            ),
            seed_map={"seed1.xml": seed_1, "seed2.xml": seed_2},
            outcomes=[False, False, True],
        )

        success = problem.optimize()
        self.assertTrue(success)
        self.assertEqual(problem.pre_count, 1)
        self.assertEqual(problem.post_count, 1)
        self.assertEqual(problem.clear_cache_calls, 2)
        self.assertEqual(len(problem.optimize_calls), 3)

        # Attempt 1: seed1 with hold_last and max_iter_seeded=75, error logging suppressed
        c0 = problem.optimize_calls[0]
        self.assertTrue(c0["using_external_seed"])
        self.assertEqual(c0["active_seed_path"], Path("seed1.xml"))
        self.assertFalse(c0["log_solver_failure_as_error"])
        np.testing.assert_allclose(c0["seed_x"], [1.0, 2.0, 2.0])
        self.assertEqual(c0["solver_options"]["ipopt"]["max_iter"], 75)

        # Attempt 2: seed2 with hold_last and max_iter_seeded=75, error logging suppressed
        c1 = problem.optimize_calls[1]
        self.assertTrue(c1["using_external_seed"])
        self.assertEqual(c1["active_seed_path"], Path("seed2.xml"))
        self.assertFalse(c1["log_solver_failure_as_error"])
        np.testing.assert_allclose(c1["seed_x"], [3.0, 4.0, 4.0])
        self.assertEqual(c1["solver_options"]["ipopt"]["max_iter"], 75)

        # Attempt 3: default fallback, default seed intact, no max_iter_seeded cap, errors logged
        c2 = problem.optimize_calls[2]
        self.assertFalse(c2["using_external_seed"])
        self.assertIsNone(c2["active_seed_path"])
        self.assertTrue(c2["log_solver_failure_as_error"])
        np.testing.assert_allclose(c2["seed_x"], [10.0, 20.0, 30.0])
        self.assertNotIn("max_iter", c2["solver_options"]["ipopt"])

    def test_no_fallback_stops_after_last_seed(self):
        seed_1 = [{"x": Timeseries(np.array([0.0, 3600.0]), np.array([1.0, 2.0]))}]
        problem = _DummySeedProblem(
            seed_options=SeedOptions(seed_timeseries="seed1.xml", fallback=False),
            seed_map={"seed1.xml": seed_1},
            outcomes=[False],
        )

        success = problem.optimize()
        self.assertFalse(success)
        self.assertEqual(len(problem.optimize_calls), 1)
        self.assertTrue(problem.optimize_calls[0]["log_solver_failure_as_error"])
        self.assertEqual(problem.clear_cache_calls, 0)

    def test_max_iter_seeded_not_applied_on_later_gp_priorities(self):
        seed_1 = [{"x": Timeseries(np.array([0.0, 3600.0]), np.array([1.0, 2.0]))}]
        problem = _DummySeedProblem(
            seed_options=SeedOptions(seed_timeseries="seed1.xml", max_iter_seeded=50),
            seed_map={"seed1.xml": seed_1},
            outcomes=[True],
        )
        problem.pre()

        problem._gp_first_run = True
        self.assertEqual(problem.solver_options()["ipopt"]["max_iter"], 50)

        problem._gp_first_run = False
        self.assertNotIn("max_iter", problem.solver_options()["ipopt"])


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
        problem = _PISeededModel(Path(data_path()) / "timeseries_import.xml")
        self.assertTrue(problem.optimize())
        self.assertTrue(problem.using_external_seed)
        self.assertLess(abs(problem.objective_value), 1e-6)

    def test_csv_model_solves_with_external_seed(self):
        from tempfile import TemporaryDirectory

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


class _SeededHomotopyModel(
    SeedMixin, HomotopyMixin, ModelicaMixin, CollocatedIntegratedOptimizationProblem
):
    def __init__(self, seed_options, seed_data=None, fail_first_solve=False):
        self._opts = seed_options
        self._seed_data = seed_data
        self._fail_first_solve = fail_first_solve
        self.theta_trace = []
        self.first_step_trace = []
        super().__init__(
            input_folder=data_path(),
            output_folder=data_path(),
            model_folder=data_path(),
            model_name="ModelHomotopyParameter",
        )

    def seed_options(self) -> SeedOptions:
        return self._opts

    def read_seed_timeseries(self, path, **kwargs):
        return self._seed_data

    def times(self, variable=None):
        return np.linspace(0.0, 1.0, 11)

    def objective(self, ensemble_member):
        return self.integral("x", ensemble_member=ensemble_member)

    def compiler_options(self):
        compiler_options = super().compiler_options()
        compiler_options["cache"] = False
        compiler_options["library_folders"] = []
        return compiler_options

    def solver_success(self, solver_stats, log_solver_failure_as_error):
        self.theta_trace.append(self.homotopy_theta)
        self.first_step_trace.append(self.is_first_homotopy_step)
        if self._fail_first_solve and len(self.theta_trace) == 1:
            return False, 20
        return super().solver_success(solver_stats, log_solver_failure_as_error)


class _WrongOrderHomotopySeedModel(
    HomotopyMixin, SeedMixin, ModelicaMixin, CollocatedIntegratedOptimizationProblem
):
    def __init__(self):
        super().__init__(
            input_folder=data_path(),
            output_folder=data_path(),
            model_folder=data_path(),
            model_name="ModelHomotopyParameter",
        )

    def times(self, variable=None):
        return np.linspace(0.0, 1.0, 11)

    def objective(self, ensemble_member):
        return self.integral("x", ensemble_member=ensemble_member)

    def compiler_options(self):
        compiler_options = super().compiler_options()
        compiler_options["cache"] = False
        compiler_options["library_folders"] = []
        return compiler_options


class TestSeedHomotopyIntegration(TestCase):
    def _sample_seed(self):
        t = np.linspace(0.0, 1.0, 11)
        return [{"x": Timeseries(t, np.zeros_like(t)), "u": Timeseries(t, np.zeros_like(t))}]

    def test_wrong_mro_order_raises_value_error(self):
        problem = _WrongOrderHomotopySeedModel()
        with self.assertRaises(ValueError):
            problem.optimize()

    def test_seeded_homotopy_starts_directly_at_theta_one(self):
        problem = _SeededHomotopyModel(
            seed_options=SeedOptions(seed_timeseries="dummy.xml"),
            seed_data=self._sample_seed(),
        )
        self.assertIsNone(problem.homotopy_theta)
        self.assertTrue(problem.is_first_homotopy_step)

        self.assertTrue(problem.optimize())
        self.assertTrue(problem.using_external_seed)
        self.assertEqual(problem.theta_trace, [1.0])
        self.assertEqual(problem.first_step_trace, [True])
        self.assertEqual(problem.homotopy_theta, 1.0)

    def test_seeded_homotopy_fallback_reverts_to_theta_zero(self):
        problem = _SeededHomotopyModel(
            seed_options=SeedOptions(seed_timeseries="dummy.xml", fallback=True),
            seed_data=self._sample_seed(),
            fail_first_solve=True,
        )
        self.assertTrue(problem.optimize())
        self.assertFalse(problem.using_external_seed)
        self.assertEqual(problem.theta_trace, [1.0, 0.0, 1.0])
        self.assertEqual(problem.first_step_trace, [True, True, False])

    def test_homotopy_theta_start_none_keeps_default_theta_zero(self):
        problem = _SeededHomotopyModel(
            seed_options=SeedOptions(seed_timeseries="dummy.xml", homotopy_theta_start=None),
            seed_data=self._sample_seed(),
        )
        self.assertTrue(problem.optimize())
        self.assertTrue(problem.using_external_seed)
        self.assertEqual(problem.theta_trace, [0.0, 1.0])
        self.assertEqual(problem.first_step_trace, [True, False])


class _StateAtGoal(Goal):
    function_range = (-10.0, 10.0)
    target_min = 0.0

    def __init__(self, t, priority):
        self.t = t
        self.priority = priority

    def function(self, optimization_problem, ensemble_member):
        return optimization_problem.state_at("x", self.t, ensemble_member)


class _SeededHomotopyGPModel(
    SeedMixin,
    HomotopyMixin,
    GoalProgrammingMixin,
    ModelicaMixin,
    CollocatedIntegratedOptimizationProblem,
):
    def __init__(self, seed_options, seed_data=None, fail_first_solve=False):
        self._opts = seed_options
        self._seed_data = seed_data
        self._fail_first_solve = fail_first_solve
        self.solve_trace = []
        super().__init__(
            input_folder=data_path(),
            output_folder=data_path(),
            model_folder=data_path(),
            model_name="ModelHomotopyInput",
        )

    def seed_options(self) -> SeedOptions:
        return self._opts

    def read_seed_timeseries(self, path, **kwargs):
        return self._seed_data

    def homotopy_options(self):
        opts = super().homotopy_options()
        opts["skip_intermediate_priorities"] = True
        opts["non_linear_thresh_time_idx"] = 6
        return opts

    def times(self, variable=None):
        return np.linspace(0.0, 1.0, 11)

    def goals(self):
        return [_StateAtGoal(0.5, priority=1), _StateAtGoal(1.0, priority=2)]

    def compiler_options(self):
        compiler_options = super().compiler_options()
        compiler_options["cache"] = False
        compiler_options["library_folders"] = []
        return compiler_options

    def solver_success(self, solver_stats, log_solver_failure_as_error):
        self.solve_trace.append((self.homotopy_theta, self._gp_first_run, self.using_external_seed))
        if self._fail_first_solve and len(self.solve_trace) == 1:
            return False, 20
        return super().solver_success(solver_stats, log_solver_failure_as_error)


class TestSeedMixinAdditionalEdgeCases(TestCase):
    def _sample_seed(self):
        t = np.linspace(0.0, 1.0, 11)
        return [{"x": Timeseries(t, np.zeros_like(t)), "u": Timeseries(t, np.zeros_like(t))}]

    def test_seed_homotopy_goal_programming_with_skip_intermediate_and_thresh(self):
        # Seeded solve succeeds directly at theta=1.0 across both priorities
        problem = _SeededHomotopyGPModel(
            seed_options=SeedOptions(seed_timeseries="dummy.xml"),
            seed_data=self._sample_seed(),
        )
        self.assertTrue(problem.optimize())
        self.assertEqual(
            problem.solve_trace,
            [(1.0, True, True), (1.0, False, True)],
        )

        # Forced failure on seeded theta=1.0 falls back to theta=0.0 (P1 only) -> theta=1.0 (P1, P2)
        problem_fb = _SeededHomotopyGPModel(
            seed_options=SeedOptions(seed_timeseries="dummy.xml", fallback=True),
            seed_data=self._sample_seed(),
            fail_first_solve=True,
        )
        self.assertTrue(problem_fb.optimize())
        self.assertEqual(
            problem_fb.solve_trace,
            [
                (1.0, True, True),
                (0.0, True, False),
                (1.0, True, False),
                (1.0, False, False),
            ],
        )

    def test_ensemble_broadcasting_and_per_member_seeds(self):
        single_member_seed = [{"x": Timeseries(np.array([0.0, 3600.0]), np.array([1.5, 2.5]))}]
        problem_single = _DummySeedProblem(
            seed_options=SeedOptions(seed_timeseries="s.xml"),
            seed_map={"s.xml": single_member_seed},
        )
        problem_single.pre()
        self.assertAlmostEqual(problem_single.seed_timeseries(0)["x"].values[0], 1.5, 1e-12)
        # Member 1 falls back to member 0 when seed has only 1 member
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

    def test_mixed_missing_and_valid_seed_paths(self):
        valid_seed = [{"x": Timeseries(np.array([0.0, 3600.0]), np.array([4.0, 5.0]))}]
        problem = _DummySeedProblem(
            seed_options=SeedOptions(seed_timeseries=["missing.xml", "valid.xml"]),
            seed_map={"valid.xml": valid_seed},
            outcomes=[True],
        )
        self.assertTrue(problem.optimize())
        self.assertEqual(problem.optimize_calls[0]["active_seed_path"], Path("valid.xml"))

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
