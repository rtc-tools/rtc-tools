Warm-starting with an external seed
===================================

:class:`~rtctools.optimization.seed_mixin.SeedMixin` lets an optimization problem start
from an external timeseries file (for example, the previous operational run's
``timeseries_export.xml`` or ``timeseries_export.csv``) instead of the default seed.

The values in the seed file are used as the initial guess for the solver, and the problem
is then solved once, directly. If the solve fails, the failure is reported in the same way
as without ``SeedMixin``; there is no retry with another seed.

* If the seed file is missing, unreadable, or contains no finite values, a warning is
  logged and the default seed is used.
* If the seed file covers only some variables or timesteps, the seed values are used
  where available and the default seed fills in the rest.

Minimal usage example
---------------------

Add ``SeedMixin`` to the problem class and override
:meth:`~rtctools.optimization.seed_mixin.SeedMixin.seed_options`:

.. code-block:: python

    from pathlib import Path

    from rtctools.optimization.collocated_integrated_optimization_problem import (
        CollocatedIntegratedOptimizationProblem,
    )
    from rtctools.optimization.goal_programming_mixin import GoalProgrammingMixin
    from rtctools.optimization.modelica_mixin import ModelicaMixin
    from rtctools.optimization.pi_mixin import PIMixin
    from rtctools.optimization.seed_mixin import SeedMixin, SeedOptions


    class MyProblem(
        SeedMixin,
        GoalProgrammingMixin,
        PIMixin,
        ModelicaMixin,
        CollocatedIntegratedOptimizationProblem,
    ):
        def seed_options(self) -> SeedOptions:
            return SeedOptions(
                seed_timeseries=Path(self._input_folder) / "timeseries_import_seed.xml",
                tail_extrapolation="hold_last",
            )

With :class:`~rtctools.optimization.goal_programming_mixin.GoalProgrammingMixin`, the
external seed is used for the first priority only. Later priorities are seeded with the
results of the previous priority, as usual.

Solving nonlinear models directly
---------------------------------

``SeedMixin`` cannot be combined with
:class:`~rtctools.optimization.homotopy_mixin.HomotopyMixin`; doing so raises a
``TypeError``. A good initial guess usually allows the nonlinear problem to be solved
directly, without the homotopy steps.

Models written for homotopy typically contain a homotopy parameter (for example
``theta``). Without ``HomotopyMixin``, set this parameter to ``1.0`` yourself, otherwise
the linear approximation of the model is solved:

.. code-block:: python

    def parameters(self, ensemble_member):
        parameters = super().parameters(ensemble_member)
        parameters["theta"] = 1.0
        return parameters

Mixed-integer problems
----------------------

``SeedMixin`` only changes the initial guess passed to the solver, so it can be used for
any problem type. Whether the seed has any effect depends on the solver:

* Ipopt and Bonmin use the seed as their starting point.
* CPLEX uses it as a MIP start only if the ``mip_start`` option is enabled in
  :meth:`~rtctools.optimization.optimization_problem.OptimizationProblem.solver_options`.
* CBC uses it only if the ``hot_start`` option is enabled in ``solver_options()``.
* HiGHS currently ignores the seed.

For mixed-integer linear problems the optimum does not depend on the starting point; a
good seed can only reduce the solution time.

Operational Delft-FEWS workflows
--------------------------------

In rolling-horizon Delft-FEWS setups, FEWS can export the previous optimization run's
output timeseries as an input seed file (for example, ``input/timeseries_import_seed.xml``):

* If the seed file is missing, empty, or malformed, ``SeedMixin`` logs a warning and
  runs the optimization with the default seed, without raising an error.
* Because the previous run's horizon typically ends one or more timesteps earlier than
  the current forecast horizon, setting ``tail_extrapolation="hold_last"`` carries the
  last finite seed value forward across the unseeded tail instead of using the default
  seed value. This includes timestamps where the seed file is missing values after the
  previous forecast end, as in a Delft-FEWS export on the full forecast grid.

Supporting custom IO mixins
---------------------------

``SeedMixin`` inherits from
:class:`~rtctools.optimization.optimization_problem.OptimizationProblem` rather than
:class:`~rtctools.optimization.io_mixin.IOMixin`, and loads the seed file through the
duck-typed method ``read_seed_timeseries(path, **kwargs)``. Built-in implementations
are provided on :class:`~rtctools.optimization.pi_mixin.PIMixin` (PI-XML),
:class:`~rtctools.optimization.csv_mixin.CSVMixin` (CSV) and
:class:`~rtctools.optimization.netcdf_mixin.NetCDFMixin` (NetCDF).

External IO mixins (such as standalone FEWS IO packages) can integrate with
``SeedMixin`` by implementing:

.. code-block:: python

    def read_seed_timeseries(
        self, path: str | Path, **kwargs
    ) -> list[dict[str, Timeseries]] | None:
        ...

returning one ``{variable_name: Timeseries(times_sec, values)}`` dictionary per
ensemble member (with timestamps in seconds relative to ``self.io.reference_datetime``
and all-``NaN`` series omitted), or ``None`` if the file is missing, unreadable, or
contains no finite values. The contents of ``SeedOptions.reader_options`` are passed as
keyword arguments.

API reference
-------------

.. autoclass:: rtctools.optimization.seed_mixin.SeedOptions
    :members:

.. autoclass:: rtctools.optimization.seed_mixin.SeedMixin
    :members: seed_options, using_external_seed, external_seed_path, seed_timeseries
    :show-inheritance:

