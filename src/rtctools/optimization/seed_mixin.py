import logging

import numpy as np

from rtctools.optimization.io_mixin import IOMixin
from rtctools.optimization.timeseries import Timeseries

logger = logging.getLogger("rtctools")


class SeedMixin(IOMixin):
    """
    Seeds the optimization problem from a timeseries file in the input folder.

    The seed file has the same format as the import timeseries, and is read by the IO mixins
    via :py:meth:`IOMixin.read_seed_timeseries`. Its values take precedence over the default
    seed, and are interpolated linearly onto the :py:meth:`times` of each variable. Missing
    values are interpolated over, and outside the time range of the file the first or last
    value is held.

    Put ``SeedMixin`` before :class:`ModelicaMixin`, like the other IO mixins, and after
    :class:`GoalProgrammingMixin` and :class:`HomotopyMixin` in the list of base classes.
    These seed their later priorities or homotopy steps with the results of the previous one,
    so the seed file is then only used for the first solve. To solve directly from the seed,
    set ``theta_start`` to 1.0 in :py:meth:`HomotopyMixin.homotopy_options`.
    """

    def seed_options(self) -> dict[str, str | bool | None]:
        """
        Returns a dictionary of options controlling the seeding from file.

        +-------------------------+------------+---------------+
        | Option                  | Type       | Default value |
        +=========================+============+===============+
        | ``timeseries_basename`` | ``string`` | ``None``      |
        +-------------------------+------------+---------------+
        | ``require_timeseries``  | ``bool``   | ``True``      |
        +-------------------------+------------+---------------+

        ``timeseries_basename`` is the basename of the seed file in the input folder, without
        extension. ``None`` disables seeding from file.

        If the seed file is missing, cannot be read or has unsorted times, :py:meth:`pre`
        raises an error. If ``require_timeseries`` is ``False``, it logs a warning and the
        default seed is used instead. In a rolling-horizon setup, the first run has no seed
        file yet.

        :returns: A dictionary of seed options.
        """
        return {"timeseries_basename": None, "require_timeseries": True}

    def pre(self):
        # Call parent class first for default behaviour.
        super().pre()

        self.__seeds = None
        options = self.seed_options()
        basename = options["timeseries_basename"]
        if basename is None:
            return

        try:
            seeds = self.read_seed_timeseries(basename)
            if not any(seeds):
                raise FileNotFoundError(
                    f"No IO mixin found a seed file '{basename}' in {self._input_folder}."
                )
            for seed in seeds:
                for timeseries in seed.values():
                    if np.any(np.diff(timeseries.times) <= 0):
                        raise ValueError(
                            f"SeedMixin: Time stamps in seed file '{basename}' must be "
                            "strictly increasing."
                        )
        except Exception as e:
            if options["require_timeseries"]:
                raise
            logger.warning(f"SeedMixin: Using the default seed. {e}")
            return
        self.__seeds = seeds

    def seed(self, ensemble_member):
        seed = super().seed(ensemble_member)
        if self.__seeds is None:
            return seed

        for variable, timeseries in self.__seeds[ensemble_member].items():
            finite = np.isfinite(timeseries.values)
            if np.any(finite):
                times = self.times(variable)
                values = np.interp(times, timeseries.times[finite], timeseries.values[finite])
                seed[variable] = Timeseries(times, values)
        return seed
