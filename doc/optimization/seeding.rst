Warm-starting with external seeds
=================================

:class:`~rtctools.optimization.seed_mixin.SeedMixin` allows an optimization problem to
warm-start from one or more external timeseries files (for example, the previous
operational run's ``timeseries_export.xml`` or ``timeseries_export.csv``) and
automatically fall back to default seeding if the external seed fails to converge.

When combined with :class:`~rtctools.optimization.homotopy_mixin.HomotopyMixin`,
``SeedMixin`` attempts to solve the full non-linear problem directly at
:math:`\theta = 1.0` (controlled by ``SeedOptions.homotopy_theta_start``). If that
seeded solve fails, it automatically retries any remaining configured seed files and
finally falls back to standard homotopy starting from ``homotopy_options()["theta_start"]``
(typically :math:`\theta = 0.0`).

Minimal usage example
---------------------

Place ``SeedMixin`` before ``HomotopyMixin`` and ``GoalProgrammingMixin`` in the
inheritance order, and override :meth:`~rtctools.optimization.seed_mixin.SeedMixin.seed_options`:

.. code-block:: python

    from pathlib import Path

    from rtctools.optimization.collocated_integrated_optimization_problem import (
        CollocatedIntegratedOptimizationProblem,
    )
    from rtctools.optimization.goal_programming_mixin import GoalProgrammingMixin
    from rtctools.optimization.homotopy_mixin import HomotopyMixin
    from rtctools.optimization.modelica_mixin import ModelicaMixin
    from rtctools.optimization.pi_mixin import PIMixin
    from rtctools.optimization.seed_mixin import SeedMixin, SeedOptions


    class MyProblem(
        SeedMixin,
        HomotopyMixin,
        GoalProgrammingMixin,
        PIMixin,
        ModelicaMixin,
        CollocatedIntegratedOptimizationProblem,
    ):
        def seed_options(self) -> SeedOptions:
            return SeedOptions(
                seed_timeseries=Path(self._input_folder) / "timeseries_import_seed.xml",
                fallback=True,
                tail_extrapolation="hold_last",
                max_iter_seeded=100,
            )

Operational Delft-FEWS workflows
--------------------------------

In rolling-horizon Delft-FEWS setups, FEWS can export the previous optimization run's
output timeseries as an input seed file (for example, ``input/timeseries_import_seed.xml``):

* If the seed file is missing, empty, or malformed, ``SeedMixin`` logs a warning and
  automatically runs the standard unseeded optimization without raising an error.
* Because the previous run's horizon typically ends one or more timesteps earlier than
  the current forecast horizon, setting ``tail_extrapolation="hold_last"`` carries the
  last finite seed value forward across the unseeded tail instead of falling back to
  ``0.0``.
* Setting ``max_iter_seeded`` caps the IPOPT/Bonmin iteration budget on the initial
  seeded solve so an unsuitable seed fails fast and triggers homotopy fallback promptly.

Supporting custom IO mixins
---------------------------

``SeedMixin`` inherits from
:class:`~rtctools.optimization.optimization_problem.OptimizationProblem` rather than
:class:`~rtctools.optimization.io_mixin.IOMixin`, and loads seed files through the
duck-typed method ``read_seed_timeseries(path, **kwargs)``. Built-in implementations
are provided on :class:`~rtctools.optimization.pi_mixin.PIMixin` (PI-XML) and
:class:`~rtctools.optimization.csv_mixin.CSVMixin` (CSV).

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
contains no finite values.

API reference
-------------

.. autoclass:: rtctools.optimization.seed_mixin.SeedOptions
    :members:

.. autoclass:: rtctools.optimization.seed_mixin.SeedMixin
    :members: seed_options, using_external_seed, active_seed_path, seed_timeseries, on_seed_fallback
    :show-inheritance:

