import logging
import os
import sys
import unittest

import casadi as ca
import numpy as np
from casadi import MX
from pymoca import parser
from pymoca.backends.casadi import generator

from rtctools._internal.alias_tools import AliasDict
from rtctools.optimization.collocated_integrated_optimization_problem import (
    CollocatedIntegratedOptimizationProblem,
)
from rtctools.optimization.modelica_mixin import ModelicaMixin
from rtctools.optimization.timeseries import Timeseries

from ..test_case import TestCase
from .data_path import data_path

logger = logging.getLogger("rtctools")
logger.setLevel(logging.DEBUG)


class Model(ModelicaMixin, CollocatedIntegratedOptimizationProblem):
    def __init__(self):
        print(data_path())
        self._extra_variable = MX.sym("extra")
        super().__init__(
            input_folder=data_path(),
            output_folder=data_path(),
            model_name="ModelWithInitial",
            model_folder=data_path(),
        )

    def times(self, variable=None):
        # Collocation points
        return np.linspace(0.0, 1.0, 21)

    def parameters(self, ensemble_member):
        parameters = super().parameters(ensemble_member)
        parameters["u_max"] = 2.0
        return parameters

    def pre(self):
        # Do nothing
        pass

    def constant_inputs(self, ensemble_member):
        # Constant inputs
        return AliasDict(
            self.alias_relation,
            {"constant_input": Timeseries(self.times(), 1 - self.times())},
        )

    def seed(self, ensemble_member):
        # No particular seeding
        return {}

    def objective(self, ensemble_member):
        # Quadratic penalty on state 'x' at final time
        xf = self.state_at("x", self.times("x")[-1], ensemble_member=ensemble_member)
        return xf**2

    def constraints(self, ensemble_member):
        # No additional constraints
        return []

    @property
    def extra_variables(self):
        v = super().extra_variables
        return [*v, self._extra_variable]

    def bounds(self):
        b = super().bounds()
        b[self._extra_variable.name()] = [-1000, 1000]
        return b

    def path_constraints(self, ensemble_member):
        c = super().path_constraints(ensemble_member)[:]
        c.append((self.state("x") - self._extra_variable, -np.inf, 0.0))
        return c

    def post(self):
        # Do
        pass

    def compiler_options(self):
        compiler_options = super().compiler_options()
        compiler_options["cache"] = False
        compiler_options["library_folders"] = []
        return compiler_options


class ModelInMemory(Model):
    """ModelWithInitial under a name that no file in the model folder defines."""

    def __init__(self):
        self._extra_variable = MX.sym("extra")
        super(Model, self).__init__(
            input_folder=data_path(),
            output_folder=data_path(),
            model_name="InMemory",
            model_folder=data_path(),
        )

    def pymoca_model(self, model_folder, model_name, compiler_options):
        with open(os.path.join(model_folder, "ModelWithInitial.mo")) as f:
            source = f.read().replace("ModelWithInitial", model_name)
        model = generator.generate(parser.parse(source), model_name, compiler_options)
        model.simplify(compiler_options)
        return model


class ModelNonConvex(Model):
    def __init__(self, u_seed):
        super().__init__()

        self.u_seed = u_seed

    def objective(self, ensemble_member):
        # Make two local optima, at xf=1.0 and at xf=-1.0.
        xf = self.state_at("x", self.times()[-1], ensemble_member=ensemble_member)
        return (xf**2 - 1.0) ** 2

    @property
    def initial_residual(self):
        # Set the initial state for 'x' to the neutral point.
        return self.state("x")

    def seed(self, ensemble_member):
        # Seed the controls.
        seed = super().seed(ensemble_member)
        seed["u"] = Timeseries(self.times(), self.u_seed)
        return seed


class ModelScaled(Model):
    def variable_nominal(self, variable):
        if variable.startswith("x"):
            return 0.5
        else:
            return super().variable_nominal(variable)


class ModelConstrained(Model):
    def constraints(self, ensemble_member):
        # Constrain x(t=1.9)^2 >= 0.1.
        x = self.state_at("x", self.times()[-1] - 0.1, ensemble_member=ensemble_member)
        f = x**2
        return [(f, 0.1, sys.float_info.max)]


class ModelThreaded(Model):
    def map_options(self):
        options = super().map_options()
        options["mode"] = "thread"
        options["n_threads"] = 2
        return options


class ModelTrapezoidal(Model):
    @property
    def theta(self):
        return 0.5


class ModelShort(Model):
    def times(self, variable=None):
        return np.linspace(0.0, 1.0, 2)


class ModelListTimes(Model):
    def times(self, variable=None):
        return super().times(variable).tolist()

    def constant_inputs(self, ensemble_member):
        return {"constant_input": Timeseries(self.times(), np.linspace(1.0, 0.0, 21))}


class ModelAggregation(Model):
    def times(self, variable=None):
        if variable == "u":
            return np.linspace(0.0, 1.0, 11)
        else:
            return np.linspace(0.0, 1.0, 21)


class ModelEnsemble(Model):
    @property
    def ensemble_size(self):
        return 2

    def constant_inputs(self, ensemble_member):
        # Constant inputs
        if ensemble_member == 0:
            return {"constant_input": Timeseries(self.times(), np.linspace(1.0, 0.0, 21))}
        else:
            return {"constant_input": Timeseries(self.times(), np.linspace(1.0, 0.5, 21))}


class ModelEnsembleMissingExtraConstantInput(ModelEnsemble):
    def constant_inputs(self, ensemble_member):
        constant_inputs = super().constant_inputs(ensemble_member)
        if ensemble_member == 0:
            constant_inputs["extra_input"] = Timeseries(self.times(), np.zeros(21))
        return constant_inputs


class ModelAlgebraic(ModelicaMixin, CollocatedIntegratedOptimizationProblem):
    def __init__(self):
        super().__init__(
            input_folder=data_path(),
            output_folder=data_path(),
            model_name="ModelAlgebraic",
            model_folder=data_path(),
        )

    def times(self, variable=None):
        # Collocation points
        return np.linspace(0.0, 1.0, 21)

    def pre(self):
        # Do nothing
        pass

    def bounds(self):
        # Variable bounds
        return {"u": (-2.0, 2.0)}

    def seed(self, ensemble_member):
        # No particular seeding
        return {}

    def objective(self, ensemble_member):
        return self.integral("u")

    def constraints(self, ensemble_member):
        # No additional constraints
        return []

    def post(self):
        # Do
        pass

    def compiler_options(self):
        compiler_options = super().compiler_options()
        compiler_options["cache"] = False
        compiler_options["library_folders"] = []
        return compiler_options


class ModelMixedInteger(ModelicaMixin, CollocatedIntegratedOptimizationProblem):
    def __init__(self):
        super().__init__(
            input_folder=data_path(),
            output_folder=data_path(),
            model_name="ModelMixedInteger",
            model_folder=data_path(),
        )

    def times(self, variable=None):
        # Collocation points
        return np.linspace(0.0, 1.0, 21)

    def pre(self):
        # Do nothing
        pass

    def seed(self, ensemble_member):
        # No particular seeding
        return {}

    def objective(self, ensemble_member):
        return self.integral("y")

    def constraints(self, ensemble_member):
        # No additional constraints
        return []

    def post(self):
        # Do
        pass

    def compiler_options(self):
        compiler_options = super().compiler_options()
        compiler_options["cache"] = False
        compiler_options["library_folders"] = []
        return compiler_options


class ModelHistory(Model):
    def history(self, ensemble_member):
        h = super().history(ensemble_member)
        # NOTE: We deliberately add histories of different lengths
        h["x"] = Timeseries(np.array([-0.2, -0.1, 0.0]), np.array([0.7, 0.9, 1.1]))
        h["w"] = Timeseries(np.array([-0.1, 0.0]), np.array([0.9, np.nan]))
        h["u"] = Timeseries(np.array([-0.1, 0.0]), np.array([0.6, 0.9]))
        return h

    def variable_nominal(self, variable):
        if variable in {"x", "w"}:
            return 2.0
        else:
            return super().variable_nominal(variable)


class ModelHistoryControlNaN(ModelHistory):
    def __init__(self, u_history):
        self.__u_history = u_history
        super().__init__()

    def history(self, ensemble_member):
        h = super().history(ensemble_member)
        h["u"] = Timeseries(np.array([-0.1, 0.0]), np.array(self.__u_history))
        return h

    def variable_nominal(self, variable):
        if variable == "u":
            return 3.0
        else:
            return super().variable_nominal(variable)


class ModelSymbolicParameters(ModelicaMixin, CollocatedIntegratedOptimizationProblem):
    def __init__(self, resolve_parameters=True, override_u_min=True):
        self.__resolve_parameters = resolve_parameters
        self.__override_u_min = override_u_min

        super().__init__(
            input_folder=data_path(),
            output_folder=data_path(),
            model_name="ModelSymbolicParameters",
            model_folder=data_path(),
        )

    def times(self, variable=None):
        # Collocation points
        return np.linspace(0.0, 1.0, 21)

    def parameters(self, ensemble_member):
        parameters = super().parameters(ensemble_member)
        parameters["u_max"] = 2.0
        parameters["x_initial"] = 1.1
        parameters["w_seed"] = 0.2
        parameters["a"] = -2.0

        if self.__override_u_min:
            parameters["u_min"] = -1.5
        return parameters

    def objective(self, ensemble_member):
        # Quadratic penalty on state 'x' at final time
        xf = self.state_at("x", self.times("x")[-1], ensemble_member=ensemble_member)
        return xf**2

    def compiler_options(self):
        compiler_options = super().compiler_options()
        compiler_options["cache"] = False
        compiler_options["library_folders"] = []

        if not self.__resolve_parameters:
            compiler_options["replace_parameter_expressions"] = False
            compiler_options["resolve_parameter_values"] = False

        return compiler_options


class TestModelicaMixin(TestCase, unittest.TestCase):
    def setUp(self):
        self.problem = Model()
        self.problem.optimize()
        self.results = self.problem.extract_results()
        self.tolerance = 1e-6

    def test_objective_value(self):
        objective_value_tol = 1e-6
        self.assertAlmostLessThan(abs(self.problem.objective_value), 0.0, objective_value_tol)

    def test_ifelse(self):
        print(self.results["switched"])
        print(self.results["x"])
        self.assertEqual(self.results["switched"][0], 1.0)
        self.assertEqual(self.results["switched"][-1], 2.0)

    def test_output(self):
        self.assertAlmostEqual(
            self.results["x"] ** 2 + np.sin(self.problem.times()),
            self.results["z"],
            self.tolerance,
        )

    def test_algebraic(self):
        self.assertAlmostEqual(
            self.results["y"] + self.results["x"],
            np.ones(len(self.problem.times())) * 3.0,
            self.tolerance,
        )

    def test_bounds(self):
        self.assertAlmostGreaterThan(self.results["u"], -2, self.tolerance)
        self.assertAlmostLessThan(self.results["u"], 2, self.tolerance)

    def test_constant_input(self):
        verify = np.linspace(1.0, 0.0, 21)
        self.assertAlmostEqual(self.results["constant_output"], verify, self.tolerance)

    def test_delayed_feedback(self):
        self.assertAlmostEqual(
            self.results["x_delayed"][2:], self.results["x"][:-2], self.tolerance
        )

    def test_multiple_states(self):
        self.assertAlmostEqual(self.results["w"][0], 0.0, self.tolerance)
        self.assertAlmostEqual(self.results["w"][-1], 0.5917, 1e-3)

    def test_extra_variable(self):
        self.assertAlmostLessThan(
            np.max(self.results["x"]),
            self.results[self.problem._extra_variable.name()],
            self.tolerance,
        )

    def test_ode(self):
        times = self.problem.times()
        parameters = self.problem.parameters(0)
        self.assertAlmostEqual(
            (self.results["x"][1:] - self.results["x"][:-1]) / (times[1:] - times[:-1]),
            parameters["k"] * self.results["x"][1:] + self.results["u"][1:],
            self.tolerance,
        )
        self.assertAlmostEqual(
            (self.results["w"][1:] - self.results["w"][:-1]) / (times[1:] - times[:-1]),
            self.results["x"][1:],
            self.tolerance,
        )

    def test_algebraic_variables(self):
        self.assertAlmostEqual(
            self.results["x"] + self.results["y"],
            3.0,
            self.tolerance,
        )

    def test_states_in(self):
        def eval_expr(expr):
            return np.array(
                ca.Function("f", [self.problem.solver_input], [ca.vec(expr)])(
                    self.problem.solver_output
                )
            ).ravel()

        # On-grid endpoints: only interior points are included
        states = self.problem.states_in("x", 0.05, 0.95)
        verify = ca.vertcat(*[self.problem.state_at("x", t) for t in self.problem.times()[1:-1]])
        states_eval, verify_eval = eval_expr(states), eval_expr(verify)
        self.assertEqual(len(states_eval), len(verify_eval))
        self.assertAlmostEqual(states_eval, verify_eval, self.tolerance)

        # Off-grid endpoints: endpoints are included via state_at() interpolation
        t_start, t_end = 0.051, 0.951
        states = self.problem.states_in("x", t_start, t_end)
        verify = ca.vertcat(
            self.problem.state_at("x", t_start),
            *[self.problem.state_at("x", t) for t in self.problem.times()[2:-1]],
            self.problem.state_at("x", t_end),
        )
        states_eval, verify_eval = eval_expr(states), eval_expr(verify)
        self.assertEqual(len(states_eval), len(verify_eval))
        self.assertAlmostEqual(states_eval, verify_eval, self.tolerance)

        # Mixed: on-grid start (t=0.0), off-grid end
        states = self.problem.states_in("x", 0.0, t_end)
        verify = ca.vertcat(
            *[self.problem.state_at("x", t) for t in self.problem.times()[0:-1]],
            self.problem.state_at("x", t_end),
        )
        states_eval, verify_eval = eval_expr(states), eval_expr(verify)
        self.assertEqual(len(states_eval), len(verify_eval))
        self.assertAlmostEqual(states_eval, verify_eval, self.tolerance)

        # Whole horizon through an alias with a negative sign
        np.testing.assert_allclose(
            eval_expr(self.problem.states_in("negative_alias")),
            self.results["negative_alias"],
            atol=self.tolerance,
        )

    def test_assigning_to_returned_symbols(self):
        extra = self.problem._extra_variable.name()
        self.problem.extra_variable(extra)[0] = 0

        f = ca.Function("f", [self.problem.solver_input], [self.problem.extra_variable(extra)])
        e = float(f(self.problem.solver_output))
        self.assertAlmostEqual(e, self.results[extra], self.tolerance)

    def test_der(self):
        der = self.problem.der_at("x", 0.05)
        verify = (self.problem.state_at("x", 0.05) - self.problem.state_at("x", 0.0)) / 0.05
        self.assertEqual(repr(der), repr(verify))

        der = self.problem.der_at("x", 0.051)
        verify = (self.problem.state_at("x", 0.1) - self.problem.state_at("x", 0.05)) / 0.05
        self.assertEqual(repr(der), repr(verify))

    def test_integral(self):
        # Compare numerically rather than via repr(): integral() uses ca.sum1() (sumRows)
        # which produces a different symbolic graph than manual accumulation, but the same value.
        def eval_expr(expr):
            return float(
                ca.Function("f", [self.problem.solver_input], [expr])(self.problem.solver_output)
            )

        def trapezoid(knots):
            verify = MX(0.0)
            for i in range(len(knots) - 1):
                verify += (
                    0.5
                    * (
                        self.problem.state_at("x", knots[i])
                        + self.problem.state_at("x", knots[i + 1])
                    )
                    * (knots[i + 1] - knots[i])
                )
            return verify

        integral = self.problem.integral("x", 0.05, 0.95)
        verify = trapezoid(self.problem.times()[1:-1])
        self.assertAlmostEqual(eval_expr(integral), eval_expr(verify), self.tolerance)

        # Note: for off-grid endpoints (t_start, t_end), both integral() and trapezoid()
        # call state_at() for interpolation, so a bug in that shared code would not be caught here.
        t_start, t_end = 0.051, 0.951  # off-grid endpoints
        integral = self.problem.integral("x", t_start, t_end)
        verify = trapezoid([t_start, *self.problem.times()[2:-1], t_end])
        self.assertAlmostEqual(eval_expr(integral), eval_expr(verify), self.tolerance)

        integral = self.problem.integral("x", 0.0, t_end)
        verify = trapezoid([*self.problem.times()[0:-1], t_end])
        self.assertAlmostEqual(eval_expr(integral), eval_expr(verify), self.tolerance)


class TestModelicaMixinInMemory(TestCase, unittest.TestCase):
    def test_results_equal_model_from_folder(self):
        expected = Model()
        expected.optimize()
        actual = ModelInMemory()
        actual.optimize()
        self.assertAlmostEqual(actual.extract_results()["x"], expected.extract_results()["x"], 1e-6)


class TestModelicaMixinScaled(TestModelicaMixin):
    def setUp(self):
        self.problem = ModelScaled()
        self.problem.optimize()
        self.results = self.problem.extract_results()
        self.tolerance = 1e-6

    def test_state_at_before_t0_without_history(self):
        x0 = self.results["x"][0]
        for scaled, expected in [(False, x0), (True, x0 / 0.5)]:
            state_at = ca.Function(
                "state_at",
                [self.problem.solver_input],
                [self.problem.state_at("x", -0.1, scaled=scaled)],
            )
            # Not assertAlmostEqual, which passes NaN
            np.testing.assert_allclose(
                float(state_at(self.problem.solver_output)), expected, atol=self.tolerance
            )


class TestModelicaMixinNonConvex(TestCase):
    def setUp(self):
        self.tolerance = 1e-6

    def test_seeding(self):
        # Verify that both optima are found, depending on the seeding.
        self.problem = ModelNonConvex(np.ones(21) * 2.0)
        self.problem.optimize()
        self.results = self.problem.extract_results()
        self.assertAlmostEqual(self.results["x"][-1], 1.0, self.tolerance)

        self.problem = ModelNonConvex(np.ones(21) * -2.0)
        self.problem.optimize()
        self.results = self.problem.extract_results()
        self.assertAlmostEqual(self.results["x"][-1], -1.0, self.tolerance)


class TestModelicaMixinConstrained(TestCase):
    def setUp(self):
        self.problem = ModelConstrained()
        self.problem.optimize()
        self.results = self.problem.extract_results()

    def test_objective_value(self):
        # Make sure the constraint at t=1.9 has been applied.  With |u| <= 2, this ensures that
        # x(t=2.0)=0.0, the unconstrained optimum, can never be reached.
        self.assertAlmostGreaterThan(self.problem.objective_value, 1e-2, 0)
        self.assertAlmostEqual(self.results["u"][-1], -2, 1e-6)


class TestModelicaMixinThreaded(TestCase):
    def setUp(self):
        self.problem = ModelThreaded()
        self.problem.optimize()
        self.results = self.problem.extract_results()
        self.tolerance = 1e-6

    def test_objective_value(self):
        objective_value_tol = 1e-6
        self.assertAlmostLessThan(abs(self.problem.objective_value), 0.0, objective_value_tol)


class TestModelicaMixinTrapezoidal(TestCase):
    def setUp(self):
        self.problem = ModelTrapezoidal()
        self.problem.optimize()
        self.results = self.problem.extract_results()
        self.tolerance = 1e-6

    def test_objective_value(self):
        objective_value_tol = 1e-6
        self.assertAlmostLessThan(abs(self.problem.objective_value), 0.0, objective_value_tol)


class TestModelicaMixinShort(TestCase):
    def setUp(self):
        self.problem = ModelShort()
        self.problem.optimize()
        self.results = self.problem.extract_results()
        self.tolerance = 1e-6

    def test_objective_value(self):
        objective_value_tol = 1e-6
        self.assertAlmostLessThan(abs(self.problem.objective_value), 0.0, objective_value_tol)


class TestModelicaMixinListTimes(TestCase):
    def test_states_in(self):
        problem = ModelListTimes()
        problem.optimize()
        states = ca.Function("f", [problem.solver_input], [problem.states_in("x")])
        np.testing.assert_allclose(
            np.array(states(problem.solver_output)).ravel(), problem.extract_results()["x"]
        )


class TestModelicaMixinAggregation(TestCase):
    def setUp(self):
        self.problem = ModelAggregation()
        self.problem.optimize()
        self.results = self.problem.extract_results()
        self.tolerance = 1e-6

    def test_objective_value(self):
        objective_value_tol = 1e-6
        self.assertAlmostLessThan(abs(self.problem.objective_value), 0.0, objective_value_tol)

    def test_result_length(self):
        self.assertEqual(len(self.results["u"]), 11)
        self.assertEqual(len(self.results["x"]), 21)


class TestModelicaMixinEnsemble(TestCase):
    def setUp(self):
        self.problem = ModelEnsemble()
        self.problem.optimize()
        self.results = self.problem.extract_results()
        self.tolerance = 1e-6

    def test_objective_value(self):
        objective_value_tol = 1e-6
        self.assertAlmostLessThan(abs(self.problem.objective_value), 0.0, objective_value_tol)


class TestModelicaMixinEnsembleMissingExtraConstantInput(TestCase):
    def test_optimize_raises(self):
        with self.assertRaisesRegex(Exception, "No values found for constant input extra_input"):
            ModelEnsembleMissingExtraConstantInput().optimize()


class TestModelicaMixinAlgebraic(TestCase):
    def setUp(self):
        self.problem = ModelAlgebraic()
        self.problem.optimize()
        self.results = self.problem.extract_results()
        self.tolerance = 1e-6

    def test_algebraic(self):
        self.assertAlmostEqual(
            self.results["y"] + self.results["u"],
            np.ones(len(self.problem.times())) * 1.0,
            self.tolerance,
        )


class TestModelicaMixinMixedInteger(TestCase):
    def setUp(self):
        self.problem = ModelMixedInteger()
        self.problem.optimize()
        self.results = self.problem.extract_results()
        self.tolerance = 1e-6

    def test_booleans(self):
        self.assertAlmostEqual(self.results["choice"], np.zeros(21, dtype=bool), self.tolerance)
        self.assertAlmostEqual(
            self.results["other_choice"], np.ones(21, dtype=bool), self.tolerance
        )
        self.assertAlmostEqual(self.results["y"], -1 * np.ones(21, dtype=bool), self.tolerance)


class TestModelicaMixinHistory(TestCase, unittest.TestCase):
    def setUp(self):
        self.problem = ModelHistory()
        self.problem.optimize()
        self.results = self.problem.extract_results()
        self.tolerance = 1e-6

    def test_initial_der_x(self):
        self.assertNotEqual(self.problem.variable_nominal("x"), 1.0)
        self.assertNotEqual(self.problem.variable_nominal("w"), 1.0)

        self.assertAlmostEqual(self.results["initial_der(x)"], 2.0, self.tolerance)
        self.assertAlmostEqual(
            self.results["initial_der(w)"], (self.results["w"][0] - 0.9) / 0.1, self.tolerance
        )

    def test_initial_der_u(self):
        der_u = self.problem.map_path_expression(self.problem.der("u"), 0)
        f = ca.Function("f", [self.problem.solver_input], [der_u])
        # Not assertAlmostEqual, which passes NaN
        np.testing.assert_allclose(
            float(f(self.problem.solver_output)[0]), (0.9 - 0.6) / 0.1, atol=self.tolerance
        )

    def test_delayed_feedback(self):
        np.testing.assert_allclose(
            self.results["x_delayed"],
            [0.9, 1.0, *self.results["x"][:-2]],
            rtol=self.tolerance,
            atol=self.tolerance,
        )
        np.testing.assert_allclose(
            self.results["x_delayed_extra"],
            [0.85, 0.95, 1.05, *((self.results["x"][1:-2] + self.results["x"][:-3]) / 2)],
            rtol=self.tolerance,
            atol=self.tolerance,
        )


class TestModelicaMixinHistoryControlNaN(TestCase, unittest.TestCase):
    def initial_der_u(self, u_history):
        problem = ModelHistoryControlNaN(u_history)
        problem.optimize()
        der_u = problem.map_path_expression(problem.der("u"), 0)
        f = ca.Function("f", [problem.solver_input], [der_u])
        return float(f(problem.solver_output)[0]), problem.extract_results()["u"][0]

    def test_missing_t0(self):
        der_u, u0 = self.initial_der_u([0.6, np.nan])
        np.testing.assert_allclose(der_u, (u0 - 0.6) / 0.1, atol=1e-6)

    def test_missing_before_t0(self):
        der_u, _ = self.initial_der_u([np.nan, 0.9])
        np.testing.assert_allclose(der_u, 0.0, atol=1e-6)


class TestModelicaMixinSymbolicParameters(TestCase, unittest.TestCase):
    def setUp(self):
        self.problem = ModelSymbolicParameters()
        self.tolerance = 1e-6

    def test_symbolic_seed(self):
        self.assertTrue(np.all(self.problem.seed(0)["w"].values == 0.2))

    def test_symbolic_initial_state(self):
        history = self.problem.history(0)
        self.assertEqual(history["x"].values[-1], 1.1)
        self.problem.optimize()
        self.assertAlmostEqual(self.problem.extract_results()["x"][0], 1.1, self.tolerance)


class TestModelicaMixinSymbolicParametersResolve(TestCase, unittest.TestCase):
    def test_parameters_resolve_or_not(self):
        """
        We set a 'default' value of u_min = a * b in the Pymoca model. If we
        tell pymoca to replace parameter expressions (default behavior), we can
        no longer override 'u_min' via the parameters() method. If we tell
        Pymoca to _not_ inline, we expect to be able to override 'u_min', but
        for it to also still have the default value of a * b.
        """
        problem = ModelSymbolicParameters()
        problem.optimize()
        parameters = problem.parameters(0)
        bounds = problem.bounds()

        # Check that overriding "u_min" has no effect if parameters are resolved
        self.assertNotEqual(bounds["u"][0], parameters["u_min"])

        # Check that overriding "u_min" has effect if parameters are not resolved
        problem_no_resolved = ModelSymbolicParameters(resolve_parameters=False)
        problem_no_resolved.optimize()
        parameters_no_resolved = problem_no_resolved.parameters(0)
        bounds_no_resolved = problem_no_resolved.bounds()

        self.assertEqual(bounds_no_resolved["u"][0], parameters_no_resolved["u_min"])

        # Check that if we do not override "u_min", it takes the default value a
        # * b, and that overriding the value of 'a' works.
        problem_no_override = ModelSymbolicParameters(
            resolve_parameters=False, override_u_min=False
        )
        problem_no_override.optimize()
        parameters_no_override = problem_no_override.parameters(0)
        bounds_no_override = problem_no_override.bounds()

        self.assertEqual(
            bounds_no_override["u"][0], parameters_no_override["a"] * parameters_no_override["b"]
        )


class ModelAliasBounds(Model):
    def bounds(self):
        bounds = super().bounds()
        bounds["negative_alias"] = (-2.0, 1.0)
        return bounds


class TestAliasBounds(TestCase):
    def test_alias_bounds(self):
        problem = ModelAliasBounds()
        bounds = problem.bounds()
        self.assertEqual(bounds["x"], (-1.0, 2.0))
        self.assertEqual(bounds["negative_alias"], (-2.0, 1.0))


class ModelicaEnsembleBoundsModel(Model):
    """Test model for ModelicaMixin ensemble specific parametric bounds."""

    ensemble_specific_bounds = True

    @property
    def ensemble_size(self):
        return 2

    def parameters(self, ensemble_member: int):
        params = super().parameters(ensemble_member)
        # Note that, in the Modelica model, the upper bound of `u` is a
        # parameter `u_max`.
        if ensemble_member == 0:
            params["u_max"] = 1.0
        elif ensemble_member == 1:
            params["u_max"] = 0.5
        return params

    def bounds(self, ensemble_member: int):
        # NOTE: We skip Model.bounds() in the MRO chain, as it is not
        # ensemble_member aware. We could also reimplement all logic of `Model`,
        # but skipping it is DRYer.
        b = super(Model, self).bounds(ensemble_member)
        return b


class TestModelicaMixinEnsembleSpecificBounds(TestCase):
    def setUp(self):
        self.problem = ModelicaEnsembleBoundsModel()
        self.tolerance = 1e-6

    def test_modelica_ensemble_bounds(self):
        bounds_member_0 = self.problem.bounds(0)

        expected_u_bounds_member_0 = (-2.0, 1.0)
        self.assertEqual(bounds_member_0["u"], expected_u_bounds_member_0)

        bounds_member_1 = self.problem.bounds(1)
        expected_u_bounds_member_1 = (-2.0, 0.5)
        self.assertEqual(bounds_member_1["u"], expected_u_bounds_member_1)


class ModelSIUnits(ModelicaMixin, CollocatedIntegratedOptimizationProblem):
    def __init__(self):
        super().__init__(
            input_folder=data_path(),
            output_folder=data_path(),
            model_name="ModelSIUnits",
            model_folder=data_path(),
        )

    def times(self, variable=None):
        return np.linspace(0.0, 1.0, 21)

    def bounds(self):
        return {"u": (-2.0, 2.0)}

    def objective(self, ensemble_member):
        return self.integral("u")

    def compiler_options(self):
        compiler_options = super().compiler_options()
        compiler_options["cache"] = False
        # NOTE: Do NOT set library_folders = [] here.
        # This exercises the entry-point-based standard library discovery.
        return compiler_options


class TestModelicaMixinSIUnits(TestCase, unittest.TestCase):
    def test_load_model_with_si_units(self):
        """Test that a model using Modelica.Units.SI types can be loaded.

        This test deliberately does NOT set library_folders = [] so that
        it exercises the entry-point-based standard library discovery.
        """
        problem = ModelSIUnits()
        problem.optimize()
        results = problem.extract_results()
        self.assertIsNotNone(results)
        self.assertAlmostEqual(
            results["q"] + results["u"],  # NOSONAR
            np.ones(len(problem.times())) * 1.0,
            1e-6,
        )
