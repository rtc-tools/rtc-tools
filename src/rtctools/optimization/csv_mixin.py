import logging
import os
from datetime import timedelta
from pathlib import Path

import numpy as np

import rtctools.data.csv as csv
from rtctools._internal.alias_tools import AliasDict
from rtctools._internal.caching import cached
from rtctools.optimization.io_mixin import IOMixin
from rtctools.optimization.timeseries import Timeseries

logger = logging.getLogger("rtctools")


class CSVMixin(IOMixin):
    """
    Adds reading and writing of CSV timeseries and parameters to your optimization problem.

    During preprocessing, files named ``timeseries_import.csv``, ``initial_state.csv``,
    and ``parameters.csv`` are read from the ``input`` subfolder.

    During postprocessing, a file named ``timeseries_export.csv`` is written to the ``output``
    subfolder.

    In ensemble mode, a file named ``ensemble.csv`` is read from the ``input`` folder.  This file
    contains two columns. The first column gives the name of the ensemble member, and the second
    column its probability.  Furthermore, the other XML files appear one level deeper inside the
    filesystem hierarchy, inside subfolders with the names of the ensemble members.

    :cvar csv_initial_state_basename:
        Initial state file basename. Default is ``initial_state``.
    :cvar csv_parameters_basename:
        Parameters file basename. Default is ``parameters``.
    :cvar csv_ensemble_basename:
        Ensemble file basename. Default is ``ensemble``.
    :cvar csv_delimiter:
        Column delimiter used in CSV files.  Default is ``,``.
    :cvar csv_equidistant:
        Whether or not the timeseries data is equidistant.  Default is ``True``.
    :cvar csv_ensemble_mode:
        Whether or not to use ensembles.  Default is ``False``.
    :cvar csv_validate_timeseries:
        Check consistency of timeseries.  Default is ``True``.
    """

    #: Initial state file basename
    csv_initial_state_basename = "initial_state"

    #: Parameters file basename
    csv_parameters_basename = "parameters"

    #: Ensemble file basename
    csv_ensemble_basename = "ensemble"

    #: Column delimiter used in CSV files
    csv_delimiter = ","

    #: Whether or not the timeseries data is equidistant
    csv_equidistant = True

    #: Whether or not to use ensembles
    csv_ensemble_mode = False

    #: Check consistency of timeseries
    csv_validate_timeseries = True

    def __init__(self, **kwargs):
        # Call parent class first for default behaviour.
        super().__init__(**kwargs)

    def read(self):
        # Call parent class first for default behaviour.
        super().read()

        # Helper function to check if initial state array actually defines
        # only the initial state
        def check_initial_state_array(initial_state):
            """
            Check length of initial state array, throw exception when larger than 1.
            """
            if initial_state.shape:
                raise Exception(
                    "CSVMixin: Initial state file {} contains more than one row of data. "
                    "Please remove the data row(s) that do not describe the initial state.".format(
                        os.path.join(self._input_folder, self.csv_initial_state_basename + ".csv")
                    )
                )

        # Read CSV files
        self.__initial_state = []
        if self.csv_ensemble_mode:
            self.__ensemble = np.genfromtxt(
                os.path.join(self._input_folder, self.csv_ensemble_basename + ".csv"),
                delimiter=",",
                deletechars="",
                dtype=None,
                names=True,
                encoding=None,
            )
            if len(self.__ensemble.shape) == 0:
                # If there is only one ensemble member, the array is 0-dimensional.
                self.__ensemble = np.expand_dims(self.__ensemble, 0)

            logger.debug("CSVMixin: Read ensemble description")

            for ensemble_member_index, ensemble_member_name in enumerate(self.__ensemble["name"]):
                _timeseries = csv.load(
                    os.path.join(
                        self._input_folder,
                        ensemble_member_name,
                        self.timeseries_import_basename + ".csv",
                    ),
                    delimiter=self.csv_delimiter,
                    with_time=True,
                )
                self.__timeseries_times = _timeseries[_timeseries.dtype.names[0]]

                self.io.reference_datetime = self.__timeseries_times[0]

                for key in _timeseries.dtype.names[1:]:
                    self.io.set_timeseries(
                        key,
                        self.__timeseries_times,
                        np.asarray(_timeseries[key], dtype=np.float64),
                        ensemble_member_index,
                    )
            logger.debug("CSVMixin: Read timeseries")

            for ensemble_member_index, ensemble_member_name in enumerate(self.__ensemble["name"]):
                try:
                    _parameters = csv.load(
                        os.path.join(
                            self._input_folder,
                            ensemble_member_name,
                            self.csv_parameters_basename + ".csv",
                        ),
                        delimiter=self.csv_delimiter,
                    )
                    for key in _parameters.dtype.names:
                        self.io.set_parameter(key, float(_parameters[key]), ensemble_member_index)
                except OSError:
                    pass
            logger.debug("CSVMixin: Read parameters.")

            for ensemble_member_name in self.__ensemble["name"]:
                try:
                    _initial_state = csv.load(
                        os.path.join(
                            self._input_folder,
                            ensemble_member_name,
                            self.csv_initial_state_basename + ".csv",
                        ),
                        delimiter=self.csv_delimiter,
                    )
                    check_initial_state_array(_initial_state)
                    _initial_state = {
                        key: float(_initial_state[key]) for key in _initial_state.dtype.names
                    }
                except OSError:
                    _initial_state = {}
                self.__initial_state.append(AliasDict(self.alias_relation, _initial_state))
            logger.debug("CSVMixin: Read initial state.")
        else:
            _timeseries = csv.load(
                os.path.join(self._input_folder, self.timeseries_import_basename + ".csv"),
                delimiter=self.csv_delimiter,
                with_time=True,
            )
            self.__timeseries_times = _timeseries[_timeseries.dtype.names[0]]

            self.io.reference_datetime = self.__timeseries_times[0]

            for key in _timeseries.dtype.names[1:]:
                self.io.set_timeseries(
                    key, self.__timeseries_times, np.asarray(_timeseries[key], dtype=np.float64)
                )
            logger.debug("CSVMixin: Read timeseries.")

            try:
                _parameters = csv.load(
                    os.path.join(self._input_folder, self.csv_parameters_basename + ".csv"),
                    delimiter=self.csv_delimiter,
                )
                logger.debug("CSVMixin: Read parameters.")
                for key in _parameters.dtype.names:
                    self.io.set_parameter(key, float(_parameters[key]))
            except OSError:
                pass

            try:
                _initial_state = csv.load(
                    os.path.join(self._input_folder, self.csv_initial_state_basename + ".csv"),
                    delimiter=self.csv_delimiter,
                )
                logger.debug("CSVMixin: Read initial state.")
                check_initial_state_array(_initial_state)
                _initial_state = {
                    key: float(_initial_state[key]) for key in _initial_state.dtype.names
                }
            except OSError:
                _initial_state = {}
            self.__initial_state.append(AliasDict(self.alias_relation, _initial_state))

        # Timestamp check
        if self.csv_validate_timeseries:
            times = self.__timeseries_times
            for i in range(len(times) - 1):
                if times[i] >= times[i + 1]:
                    raise Exception("CSVMixin: Time stamps must be strictly increasing.")

        if self.csv_equidistant:
            # Check if the timeseries are truly equidistant
            if self.csv_validate_timeseries:
                times = self.__timeseries_times
                dt = times[1] - times[0]
                for i in range(len(times) - 1):
                    if times[i + 1] - times[i] != dt:
                        raise Exception(
                            "CSVMixin: Expecting equidistant timeseries, the time step towards "
                            f"{times[i + 1]} is not the same as the time step(s) before. "
                            "Set csv_equidistant = False if this is intended."
                        )

    def ensemble_member_probability(self, ensemble_member):
        if self.csv_ensemble_mode:
            return self.__ensemble["probability"][ensemble_member]
        else:
            return 1.0

    @cached
    def history(self, ensemble_member):
        # Call parent class first for default values.
        history = super().history(ensemble_member)

        initial_time = np.array([self.initial_time])

        # Load parameters from parameter config
        for variable in self.dae_variables["free_variables"]:
            variable = variable.name()
            try:
                history[variable] = Timeseries(
                    initial_time, self.__initial_state[ensemble_member][variable]
                )
            except (KeyError, ValueError):
                pass
            else:
                if logger.getEffectiveLevel() == logging.DEBUG:
                    logger.debug(f"CSVMixin: Read initial state {variable}")
        return history

    def write(self):
        # Call parent class first for default behaviour.
        super().write()

        # Write output
        times = self.times()

        def write_output(ensemble_member, folder):
            results = self.extract_results(ensemble_member)
            names = ["time"] + sorted({sym.name() for sym in self.output_variables})
            formats = ["O"] + (len(names) - 1) * ["f8"]
            dtype = {"names": names, "formats": formats}
            data = np.zeros(len(times), dtype=dtype)
            data["time"] = [self.io.reference_datetime + timedelta(seconds=s) for s in times]
            for output_variable in self.output_variables:
                output_variable = output_variable.name()
                try:
                    values = results[output_variable]
                    if len(values) != len(times):
                        values = self.interpolate(
                            times,
                            self.times(output_variable),
                            values,
                            self.interpolation_method(output_variable),
                        )
                except KeyError:
                    try:
                        ts = self.get_timeseries(output_variable, ensemble_member)
                        if len(ts.times) != len(times):
                            values = self.interpolate(times, ts.times, ts.values)
                        else:
                            values = ts.values
                    except KeyError:
                        logger.error(
                            f"Output requested for non-existent variable {output_variable}"
                        )
                        continue
                data[output_variable] = values

            fname = os.path.join(folder, self.timeseries_export_basename + ".csv")
            csv.save(fname, data, delimiter=self.csv_delimiter, with_time=True)

        if self.csv_ensemble_mode:
            for ensemble_member, ensemble_member_name in enumerate(self.__ensemble["name"]):
                write_output(
                    ensemble_member, os.path.join(self._output_folder, ensemble_member_name)
                )
        else:
            write_output(0, self._output_folder)

    def _load_single_csv_seed(self, csv_path: Path, delimiter: str) -> dict[str, Timeseries] | None:
        try:
            raw = csv.load(
                str(csv_path), delimiter=delimiter, with_time=True, log_level=logging.WARNING
            )
        except Exception as exc:
            logger.warning(f"CSVMixin: Failed to load seed file '{csv_path}': {exc}. Skipping.")
            return None

        if raw.dtype.names is None or len(raw.dtype.names) < 2:
            logger.warning(
                f"CSVMixin: Seed file '{csv_path}' contains no variable columns. Skipping."
            )
            return None

        try:
            raw_times = np.atleast_1d(raw[raw.dtype.names[0]])
            times_sec = np.asarray(
                self.io.datetime_to_sec(raw_times, self.io.reference_datetime),
                dtype=np.float64,
            )

            member_dict: dict[str, Timeseries] = {}
            for key in raw.dtype.names[1:]:
                arr = np.atleast_1d(np.asarray(raw[key], dtype=np.float64))
                if np.any(np.isfinite(arr)):
                    member_dict[key] = Timeseries(times_sec, arr)
        except Exception as exc:
            logger.warning(f"CSVMixin: Failed to parse seed file '{csv_path}': {exc}. Skipping.")
            return None

        return member_dict

    def read_seed_timeseries(
        self,
        path: str | Path,
        *,
        delimiter: str | None = None,
        **kwargs,
    ) -> list[dict[str, Timeseries]] | None:
        """
        Reads external seed timeseries from a CSV file (or ensemble subfolders in ensemble mode).

        :param path: Path to a CSV seed file (with or without ``.csv`` extension). In ensemble
            mode, if ``path`` does not point to a single file directly, per-member CSV files are
            looked up under ``<path.parent>/<member_name>/<path.name>`` (or
            ``<path>/<member_name>/<timeseries_export_basename>.csv`` if ``path`` is a directory).
        :param delimiter: Column delimiter. Defaults to :py:attr:`csv_delimiter`.
        :returns: A list of ``{variable_name: Timeseries}`` dicts per ensemble member, or
            ``None`` if the file is missing, unreadable, or contains no finite values.
        """
        use_delimiter = self.csv_delimiter if delimiter is None else delimiter
        seed_path = Path(path)

        # Single CSV file (works in both non-ensemble and ensemble modes, broadcasting to members)
        csv_path = (
            seed_path if seed_path.suffix or not seed_path.name else seed_path.with_suffix(".csv")
        )
        if csv_path.is_file():
            member_dict = self._load_single_csv_seed(csv_path, use_delimiter)
            if not member_dict:
                if member_dict is not None:
                    logger.warning(
                        f"CSVMixin: Seed file '{csv_path}' contains no finite values. Skipping."
                    )
                return None
            return [member_dict]

        # Ensemble subfolder layout
        if self.csv_ensemble_mode and hasattr(self, "_CSVMixin__ensemble"):
            ensemble_seeds: list[dict[str, Timeseries]] = []
            for member_name in self.__ensemble["name"]:
                member_str = str(member_name)
                if seed_path.is_dir():
                    member_csv = seed_path / member_str / f"{self.timeseries_export_basename}.csv"
                else:
                    member_csv = csv_path.parent / member_str / csv_path.name
                if not member_csv.is_file():
                    logger.warning(
                        f"CSVMixin: Seed file '{member_csv}' does not exist for ensemble "
                        f"member '{member_str}'. Skipping."
                    )
                    return None
                member_dict = self._load_single_csv_seed(member_csv, use_delimiter)
                if member_dict is None:
                    return None
                ensemble_seeds.append(member_dict)

            if not any(ensemble_seeds):
                logger.warning(
                    f"CSVMixin: Seed files for '{seed_path}' contain no finite values. Skipping."
                )
                return None
            return ensemble_seeds

        logger.warning(f"CSVMixin: Seed file '{csv_path}' does not exist. Skipping.")
        return None
