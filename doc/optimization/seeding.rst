Seeding from a file
===================

A good initial guess, such as the results of the previous run in a rolling-horizon setup,
can make a nonlinear problem solvable without homotopy. The import timeseries cannot carry
such a seed for states, because their values up to and including the initial time are
taken as history, and thereby as the initial state.

.. autoclass:: rtctools.optimization.seed_mixin.SeedMixin
    :members: seed_options
    :show-inheritance:
