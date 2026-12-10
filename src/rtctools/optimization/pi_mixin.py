import logging
from datetime import datetime, timedelta
from pathlib import Path

import defusedxml.ElementTree as DefusedElementTree
import numpy as np

import rtctools.data.pi as pi
import rtctools.data.rtc as rtc
from rtctools.optimization.io_mixin import IOMixin
from rtctools.optimization.timeseries import Timeseries

logger = logging.getLogger("rtctools")


class PIMixin(IOMixin):
    """
    Adds `Delft-FEWS Published Interface
    <https://publicwiki.deltares.nl/display/FEWSDOC/The+Delft-Fews+Published+Interface>`_
    I/O to your optimization problem.

    During preprocessing, files named ``rtcDataConfig.xml``, ``timeseries_import.xml``,
    ``rtcParameterConfig.xml``, and ``rtcParameterConfig_Numerical.xml`` are read from the
    ``input`` subfolder.  ``rtcDataConfig.xml`` maps tuples of FEWS identifiers, including
    location and parameter ID, to RTC-Tools time series identifiers.

    During postprocessing, a file named ``timeseries_export.xml`` is written to the ``output``
    subfolder.

    :cvar pi_binary_timeseries:
        Whether to use PI binary timeseries format. Default is ``False``.
    :cvar pi_parameter_config_basenames:
        List of parameter config file basenames to read. Default is [``rtcParameterConfig``].
    :cvar pi_parameter_config_numerical_basename:
        Numerical config file basename to read. Default is ``rtcParameterConfig_Numerical``.
    :cvar pi_check_for_duplicate_parameters:
        Check if duplicate parameters are read. Default is ``True``.
    :cvar pi_validate_timeseries:
        Check consistency of timeseries. Default is ``True``.
    """

    #: Whether to use PI binary timeseries format
    pi_binary_timeseries = False

    #: Location of rtcParameterConfig files
    pi_parameter_config_basenames = ["rtcParameterConfig"]
    pi_parameter_config_numerical_basename = "rtcParameterConfig_Numerical"

    #: Check consistency of timeseries
    pi_validate_timeseries = True

    #: Check for duplicate parameters
    pi_check_for_duplicate_parameters = True

    def __init__(self, **kwargs):
        # Call parent class first for default behaviour.
        super().__init__(**kwargs)

        # Load rtcDataConfig.xml.  We assume this file does not change over the
        # life time of this object.
        self.__data_config = rtc.DataConfig(self._input_folder)

    def read(self):
        # Call parent class first for default behaviour.
        super().read()

        # rtcParameterConfig
        self.__parameter_config = []
        try:
            for pi_parameter_config_basename in self.pi_parameter_config_basenames:
                self.__parameter_config.append(
                    pi.ParameterConfig(self._input_folder, pi_parameter_config_basename)
                )
        except OSError:
            raise Exception(
                f"PIMixin: {pi_parameter_config_basename}.xml not found in {self._input_folder}."
            )

        try:
            self.__parameter_config_numerical = pi.ParameterConfig(
                self._input_folder, self.pi_parameter_config_numerical_basename
            )
        except OSError:
            self.__parameter_config_numerical = None

        try:
            self.__timeseries_import = pi.Timeseries(
                self.__data_config,
                self._input_folder,
                self.timeseries_import_basename,
                binary=self.pi_binary_timeseries,
                pi_validate_times=self.pi_validate_timeseries,
            )
        except OSError:
            raise Exception(
                f"PIMixin: {self.timeseries_import_basename}.xml not found in {self._input_folder}."
            )

        self.__timeseries_export = pi.Timeseries(
            self.__data_config,
            self._output_folder,
            self.timeseries_export_basename,
            binary=self.pi_binary_timeseries,
            pi_validate_times=False,
            make_new_file=True,
        )

        # Convert timeseries timestamps to seconds since t0 for internal use
        timeseries_import_times = self.__timeseries_import.times

        # Timestamp check
        if self.pi_validate_timeseries:
            for i in range(len(timeseries_import_times) - 1):
                if timeseries_import_times[i] >= timeseries_import_times[i + 1]:
                    raise Exception("PIMixin: Time stamps must be strictly increasing.")

        if self.__timeseries_import.dt:
            # Check if the timeseries are truly equidistant
            if self.pi_validate_timeseries:
                dt = timeseries_import_times[1] - timeseries_import_times[0]
                for i in range(len(timeseries_import_times) - 1):
                    if timeseries_import_times[i + 1] - timeseries_import_times[i] != dt:
                        raise Exception(
                            "PIMixin: Expecting equidistant timeseries, the time step towards "
                            f"{timeseries_import_times[i + 1]} is not the same as the time step(s) "
                            "before. Set unit to nonequidistant if this is intended."
                        )

        # Offer input timeseries to IOMixin
        self.io.reference_datetime = self.__timeseries_import.forecast_datetime

        for ensemble_member in range(self.__timeseries_import.ensemble_size):
            for variable, values in self.__timeseries_import.items(ensemble_member):
                self.io.set_timeseries(variable, timeseries_import_times, values, ensemble_member)

            # store the parameters in the internal data store. Note that we
            # are effectively broadcasting parameters, as ParameterConfig does
            # not support parameters varying per ensemble member
            for parameter_config in self.__parameter_config:
                for location_id, model_id, parameter_id, value in parameter_config:
                    try:
                        parameter = self.__data_config.parameter(
                            parameter_id, location_id, model_id
                        )
                    except KeyError:
                        parameter = parameter_id

                    self.io.set_parameter(
                        parameter,
                        value,
                        ensemble_member,
                        check_duplicates=self.pi_check_for_duplicate_parameters,
                    )

    def solver_options(self):
        # Call parent
        options = super().solver_options()

        # Only do this if we have a rtcParameterConfig_Numerical
        if self.__parameter_config_numerical is None:
            return options

        # Load solver options from parameter config
        for _location_id, _model, option, value in self.__parameter_config_numerical:
            options[option] = value

        # Done
        return options

    def write(self):
        # Call parent class first for default behaviour.
        super().write()

        # Get time stamps
        times = self.times()
        if len(set(times[1:] - times[:-1])) == 1:
            dt = timedelta(seconds=times[1] - times[0])
        else:
            dt = None

        # Start of write output
        # Write the time range for the export file.
        self.__timeseries_export.times = [
            self.__timeseries_import.times[self.__timeseries_import.forecast_index]
            + timedelta(seconds=s)
            for s in times
        ]

        # Write other time settings
        self.__timeseries_export.forecast_datetime = self.__timeseries_import.forecast_datetime
        self.__timeseries_export.dt = dt
        self.__timeseries_export.timezone = self.__timeseries_import.timezone

        # Write the ensemble properties for the export file.
        if self.ensemble_size > 1:
            self.__timeseries_export.contains_ensemble = True
        self.__timeseries_export.ensemble_size = self.ensemble_size
        self.__timeseries_export.contains_ensemble = self.ensemble_size > 1

        # Start looping over the ensembles for extraction of the output values.
        for ensemble_member in range(self.ensemble_size):
            results = self.extract_results(ensemble_member)

            # For all variables that are output variables the values are
            # extracted from the results.
            for variable in [sym.name() for sym in self.output_variables]:
                for alias in self.alias_relation.aliases(variable):
                    try:
                        values = results[alias]
                        if len(values) != len(times):
                            values = self.interpolate(
                                times, self.times(alias), values, self.interpolation_method(alias)
                            )
                    except KeyError:
                        try:
                            ts = self.get_timeseries(alias, ensemble_member)
                            if len(ts.times) != len(times):
                                values = self.interpolate(times, ts.times, ts.values)
                            else:
                                values = ts.values
                        except KeyError:
                            logger.error(
                                f"PIMixin: Output requested for non-existent alias {alias}. "
                                "Will not be in output file."
                            )
                            continue

                    # Check if ID mapping is present
                    try:
                        self.__data_config.pi_variable_ids(alias)
                    except KeyError:
                        logger.debug(
                            f"PIMixin: variable {alias} has no mapping defined in rtcDataConfig "
                            "so cannot be added to the output file."
                        )
                        continue

                    # Add series to output file.
                    # NOTE: We use the unit of the zeroth ensemble member, as
                    # we might be outputting more ensembles than we read in.
                    self.__timeseries_export.set(
                        alias,
                        values,
                        unit=self.__timeseries_import.get_unit(alias, ensemble_member=0),
                        ensemble_member=ensemble_member,
                    )

        # Write output file to disk
        self.__timeseries_export.write()

    def set_timeseries(self, variable: str, *args, unit: str | None = None, **kwargs):
        if unit is not None:
            self.__timeseries_import.set_unit(variable, unit, 0)

        super().set_timeseries(variable, *args, **kwargs)

    @property
    def timeseries_import(self):
        """
        :class:`pi.Timeseries` object containing the input data.
        """
        return self.__timeseries_import

    @property
    def timeseries_import_times(self):
        """
        List of time stamps for which input data is specified.

        The time stamps are in seconds since t0, and may be negative.
        """
        return self.io.times_sec

    @property
    def timeseries_export(self):
        """
        :class:`pi.Timeseries` object for holding the output data.
        """
        return self.__timeseries_export

    def set_unit(self, variable: str, unit: str):
        """
        Set the unit of a time series.

        :param variable:        Time series ID.
        :param unit:            Unit.
        """
        assert hasattr(self, "_PIMixin__timeseries_import"), (
            "set_unit can only be called after read() in pre() has finished."
        )
        self.__timeseries_import.set_unit(variable, unit, 0)
        self.__timeseries_export.set_unit(variable, unit, 0)

    def _extract_xml_seed_series(
        self, xml_path: Path, pi_ts: pi.Timeseries
    ) -> list[dict[str, Timeseries]] | None:
        xml_root = DefusedElementTree.parse(str(xml_path)).getroot()
        ensemble_seeds: list[dict[str, Timeseries]] = [{} for _ in range(pi_ts.ensemble_size)]
        dt = pi_ts.dt

        for series in xml_root.findall("pi:series", pi.ns):
            header = series.find("pi:header", pi.ns)
            variable = self.__data_config.variable(header)
            miss_val = float(header.find("pi:missVal", pi.ns).text)

            start_el = header.find("pi:startDate", pi.ns)
            end_el = header.find("pi:endDate", pi.ns)
            start_dt = datetime.strptime(
                f"{start_el.get('date')} {start_el.get('time')}", "%Y-%m-%d %H:%M:%S"
            )
            end_dt = datetime.strptime(
                f"{end_el.get('date')} {end_el.get('time')}", "%Y-%m-%d %H:%M:%S"
            )

            el_member = header.find("pi:ensembleMemberIndex", pi.ns)
            if pi_ts.contains_ensemble:
                members = (
                    [int(el_member.text)]
                    if el_member is not None
                    else list(range(pi_ts.ensemble_size))
                )
            else:
                members = [0]

            events = series.findall("pi:event", pi.ns)
            if dt is not None:
                n_values = int(round((end_dt - start_dt).total_seconds() / dt.total_seconds())) + 1
                if n_values < 1 or start_dt + (n_values - 1) * dt != end_dt:
                    logger.warning(
                        f"PIMixin: Seed file '{xml_path}' variable '{variable}' has "
                        "inconsistent startDate/endDate/timeStep. Skipping."
                    )
                    return None
                series_dts = [start_dt + i * dt for i in range(n_values)]
                dt_to_idx = {t: i for i, t in enumerate(series_dts)}
                arr = np.full(n_values, np.nan, dtype=np.float64)
                seen: set[datetime] = set()
                for ev in events:
                    ev_dt = datetime.strptime(
                        f"{ev.get('date')} {ev.get('time')}", "%Y-%m-%d %H:%M:%S"
                    )
                    if ev_dt not in dt_to_idx or ev_dt in seen:
                        logger.warning(
                            f"PIMixin: Seed file '{xml_path}' variable '{variable}' has "
                            f"misaligned or duplicate event timestamp '{ev_dt}'. Skipping."
                        )
                        return None
                    seen.add(ev_dt)
                    val = float(ev.get("value"))
                    arr[dt_to_idx[ev_dt]] = np.nan if val == miss_val else val
            else:
                ev_map: dict[datetime, float] = {}
                for ev in events:
                    ev_dt = datetime.strptime(
                        f"{ev.get('date')} {ev.get('time')}", "%Y-%m-%d %H:%M:%S"
                    )
                    if ev_dt < start_dt or ev_dt > end_dt or ev_dt in ev_map:
                        logger.warning(
                            f"PIMixin: Seed file '{xml_path}' variable '{variable}' has "
                            f"out-of-range or duplicate event timestamp '{ev_dt}'. Skipping."
                        )
                        return None
                    val = float(ev.get("value"))
                    ev_map[ev_dt] = np.nan if val == miss_val else val
                series_dts = sorted(ev_map.keys())
                arr = np.array([ev_map[t] for t in series_dts], dtype=np.float64)

            if np.any(np.isfinite(arr)):
                series_times_sec = np.asarray(
                    self.io.datetime_to_sec(series_dts, self.io.reference_datetime),
                    dtype=np.float64,
                )
                ts = Timeseries(series_times_sec, arr)
                for member in members:
                    ensemble_seeds[member][variable] = ts

        return ensemble_seeds

    def read_seed_timeseries(
        self,
        path: str | Path,
        *,
        binary: bool | None = None,
        pi_validate_times: bool = False,
        **kwargs,
    ) -> list[dict[str, Timeseries]] | None:
        """
        Reads external seed timeseries from a PI-XML file.

        :param path: Path to the PI-XML seed file (with or without ``.xml`` extension).
        :param binary: Whether the PI timeseries uses a companion binary file. Defaults to
            :py:attr:`pi_binary_timeseries`.
        :param pi_validate_times: Whether to enforce strict PI timestamp validation.
            Defaults to ``False``.
        :returns: A list of ``{variable_name: Timeseries}`` dicts per ensemble member, or
            ``None`` if the file is missing, unreadable, or contains no finite values.
        """
        seed_path = Path(path)
        xml_path = (
            seed_path if seed_path.suffix or not seed_path.name else seed_path.with_suffix(".xml")
        )
        if not xml_path.is_file():
            logger.warning(f"PIMixin: Seed file '{xml_path}' does not exist. Skipping.")
            return None

        use_binary = self.pi_binary_timeseries if binary is None else binary
        try:
            pi_ts = pi.Timeseries(
                self.__data_config,
                str(xml_path.parent),
                xml_path.stem,
                binary=use_binary,
                pi_validate_times=pi_validate_times,
            )
            if use_binary:
                times_sec = np.asarray(
                    self.io.datetime_to_sec(pi_ts.times, self.io.reference_datetime),
                    dtype=np.float64,
                )
                ensemble_seeds: list[dict[str, Timeseries]] = []
                for member in range(pi_ts.ensemble_size):
                    member_dict: dict[str, Timeseries] = {}
                    for variable, values in pi_ts.items(member):
                        arr = np.asarray(values, dtype=np.float64)
                        if len(arr) != len(times_sec):
                            logger.warning(
                                f"PIMixin: Seed file '{xml_path}' variable '{variable}' has "
                                f"{len(arr)} sample(s) for {len(times_sec)} timestamp(s). "
                                "Skipping."
                            )
                            return None
                        if np.any(np.isfinite(arr)):
                            member_dict[variable] = Timeseries(times_sec, arr)
                    ensemble_seeds.append(member_dict)
            else:
                extracted = self._extract_xml_seed_series(xml_path, pi_ts)
                if extracted is None:
                    return None
                ensemble_seeds = extracted
        except Exception as exc:
            logger.warning(f"PIMixin: Failed to load seed file '{xml_path}': {exc}. Skipping.")
            return None

        if not any(ensemble_seeds):
            logger.warning(f"PIMixin: Seed file '{xml_path}' contains no finite values. Skipping.")
            return None

        return ensemble_seeds
