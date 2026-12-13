import numpy as np

from rtctools.optimization.collocated_integrated_optimization_problem import (
    CollocatedIntegratedOptimizationProblem,
)
from rtctools.optimization.csv_mixin import CSVMixin
from rtctools.optimization.goal_programming_mixin import Goal, GoalProgrammingMixin
from rtctools.optimization.modelica_mixin import ModelicaMixin
from rtctools.optimization.netcdf_mixin import NetCDFMixin
from rtctools.optimization.pi_mixin import PIMixin
from rtctools.optimization.seed_mixin import SeedMixin
from rtctools.util import run_optimization_problem

from ..test_case import TestCase
from .data_path import data_path
from .test_csv_mixin import Model as CSVModel
from .test_csv_mixin import ModelEnsemble as CSVModelEnsemble
from .test_multiple_io_mixins import get_model
from .test_netcdf_mixin import NetCDFModel
from .test_pi_mixin import Model as PIModel


class SeededModel(SeedMixin, CSVModel):
    seed_basename = "timeseries_seed"
    seed_required = True

    def seed_options(self):
        options = super().seed_options()
        options["timeseries_basename"] = self.seed_basename
        options["require_timeseries"] = self.seed_required
        return options


class SeededFineStateModel(SeededModel):
    seed_basename = "timeseries_seed_alias"

    def times(self, variable=None):
        times = super().times(variable)
        return np.arange(times[0], times[-1] + 1, 1800.0) if variable == "x" else times


class StateGoal(Goal):
    function_range = (-10.0, 10.0)
    target_min = 0.0

    def __init__(self, t, priority):
        self.t = t
        self.priority = priority

    def function(self, optimization_problem, ensemble_member):
        return optimization_problem.state_at("x", self.t, ensemble_member)


class SeededGoalProgrammingModel(GoalProgrammingMixin, SeededModel):
    def goals(self):
        times = self.times()
        return [StateGoal(times[5], priority=1), StateGoal(times[-1], priority=2)]

    def seed(self, ensemble_member):
        seed = super().seed(ensemble_member)
        self.x_seeds.append(seed["x"].values)
        return seed


class TestSeedMixin(TestCase):
    def test_seed_file_values_reach_solver(self):
        problem = SeededModel()
        problem.pre()
        x0 = np.array(problem.transcribe()[5]).ravel()
        indices = problem._collint_variable_indices_as_lists[0]

        # Interpolated over the NaN at 00:00, and the 01:00 value held up to the end
        n_held = len(problem.times()) - 3
        x = x0[indices["x"]] * problem.variable_nominal("x")
        np.testing.assert_allclose(x, [2.0, 3.0, 4.0] + [5.0] * n_held)
        np.testing.assert_allclose(x0[indices["u"]], [0.1, 0.2, 0.3] + [0.4] * n_held)

    def test_seed_file_values_on_variable_times(self):
        # The seed file has a column for the alias of x, which has a finer grid.
        problem = SeededFineStateModel()
        problem.pre()
        x0 = np.array(problem.transcribe()[5]).ravel()
        x = x0[problem._collint_variable_indices_as_lists[0]["x"]] * problem.variable_nominal("x")
        np.testing.assert_allclose(x[:4], [0.0, 1.0, 0.0, 0.0])

    def test_single_row_seed_file(self):
        problem = SeededModel()
        problem.seed_basename = "timeseries_seed_single_row"
        problem.pre()
        np.testing.assert_allclose(problem.seed(0)["x"].values, 3.0)

    def test_unsorted_seed_file(self):
        problem = SeededModel()
        problem.seed_basename = "timeseries_seed_unsorted"
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            problem.pre()

    def test_corrupt_seed_file(self):
        problem = NetCDFModel()
        problem.pre()
        with self.assertRaises(OSError):
            problem.read_seed_timeseries("timeseries_seed_corrupt")

    def test_missing_seed_file(self):
        problem = SeededModel()
        problem.seed_basename = "does_not_exist"
        with self.assertRaises(FileNotFoundError):
            problem.pre()

        problem.seed_required = False
        with self.assertLogs("rtctools", level="WARNING") as cm:
            self.assertTrue(problem.optimize())
        self.assertIn("SeedMixin: Using the default seed", cm.output[0])

    def test_seed_mixin_before_modelica_mixin(self):
        class WrongOrder(
            CSVMixin, ModelicaMixin, SeedMixin, CollocatedIntegratedOptimizationProblem
        ):
            pass

        with self.assertRaisesRegex(Exception, "Please inherit"):
            run_optimization_problem(WrongOrder, base_folder=data_path())

    def test_goal_programming_uses_seed_file_for_first_priority_only(self):
        problem = SeededGoalProgrammingModel()
        problem.x_seeds = []
        self.assertTrue(problem.optimize())

        first, second = problem.x_seeds
        np.testing.assert_allclose(first[:3], [2.0, 3.0, 4.0])
        self.assertFalse(np.allclose(second[:3], [2.0, 3.0, 4.0]))

    def test_read_import_file_as_seed(self):
        problems = [
            PIModel(),
            CSVModel(),
            CSVModelEnsemble(data_path()),
            NetCDFModel(),
            get_model((CSVMixin, PIMixin, NetCDFMixin), "different_values"),
            get_model((CSVMixin, PIMixin, NetCDFMixin), "different_ensemble_sizes"),
        ]
        for problem in problems:
            with self.subTest(problem=type(problem).__name__):
                problem.pre()
                seeds = problem.read_seed_timeseries(problem.timeseries_import_basename)
                self.assertEqual(len(seeds), problem.ensemble_size)
                for ensemble_member, seed in enumerate(seeds):
                    self.assertTrue(seed)
                    for variable, timeseries in seed.items():
                        times, values = problem.io.get_timeseries_sec(variable, ensemble_member)
                        np.testing.assert_array_equal(timeseries.times, times)
                        np.testing.assert_array_equal(timeseries.values, values)
