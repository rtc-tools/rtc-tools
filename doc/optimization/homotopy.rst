Treatment of nonconvexities using homotopy
==========================================

Using homotopy, a convex optimization problem can be continuously deformed into a non-convex problem.

For warm-starting homotopy runs directly at :math:`\theta = 1.0` with automatic fallback to
:math:`\theta = 0.0`, see :doc:`seeding`.

.. autoclass:: rtctools.optimization.homotopy_mixin.HomotopyMixin
    :members: homotopy_options, homotopy_theta, is_first_homotopy_step
    :show-inheritance: