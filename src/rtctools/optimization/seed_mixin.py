from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from rtctools._internal.alias_tools import AliasDict
from rtctools.optimization.homotopy_mixin import HomotopyMixin
from rtctools.optimization.optimization_problem import OptimizationProblem
from rtctools.optimization.timeseries import Timeseries

logger = logging.getLogger("rtctools")

TailExtrapolation = Literal["default", "hold_last"]
_VALID_TAIL_EXTRAPOLATIONS = ("default", "hold_last")


@dataclass
class SeedOptions:
    """Configuration options for :class:`SeedMixin`.

    Attributes:
        seed_timeseries: Path to an external seed file. ``None`` disables external
            seeding; an empty path is rejected. If the file is missing, unreadable, or
            contains no finite values, a warning is logged and the default seed is used.
        tail_extrapolation: Strategy for target timestamps strictly after the
            last finite value in the seed file, including timestamps with missing
            values at the end of the seed file. ``"default"`` keeps the
            default seed value (or ``0.0``); ``"hold_last"`` carries the last
            finite seed value forward across the unseeded tail (useful for
            rolling-horizon operational runs).
        reader_options: Optional backend-specific keyword arguments forwarded
            to :meth:`read_seed_timeseries`.
    """

    seed_timeseries: Path | str | None = None
    tail_extrapolation: TailExtrapolation = "default"
    reader_options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.seed_timeseries is not None and not isinstance(
            self.seed_timeseries, (str, os.PathLike)
        ):
            raise TypeError(
                "seed_timeseries must be a single path (str or Path) or None, "
                f"got {type(self.seed_timeseries).__name__}."
            )
        if self.seed_timeseries is not None and not os.fspath(self.seed_timeseries).strip():
            raise ValueError("seed_timeseries must not be an empty path; use None to disable.")
        if self.tail_extrapolation not in _VALID_TAIL_EXTRAPOLATIONS:
            raise ValueError(
                f"Invalid tail_extrapolation {self.tail_extrapolation!r}. "
                f"Expected one of {_VALID_TAIL_EXTRAPOLATIONS}."
            )


class SeedMixin(OptimizationProblem):
    """Mixin that seeds the optimization problem from an external timeseries file.

    :meth:`pre` reads the file configured in :meth:`seed_options`, and :meth:`seed`
    overlays its finite values onto a copy of the default seed. The problem is then
    solved once, directly. If the solve fails, the failure is reported as usual; there
    is no retry with another seed.

    * If the seed file is missing, unreadable, or contains no finite values, a warning
      is logged and the default seed is used.
    * With :class:`GoalProgrammingMixin`, the external seed is used for the first
      priority only. Later priorities are seeded with the results of the previous
      priority, as usual.
    * ``SeedMixin`` cannot be combined with :class:`HomotopyMixin`. To solve a model
      written for homotopy directly, set its homotopy parameter (for example ``theta``)
      to ``1.0`` in :meth:`parameters`.

    ``SeedMixin`` inherits from :class:`OptimizationProblem` rather than
    :class:`IOMixin` and loads the seed file via the duck-typed
    ``read_seed_timeseries(path, **kwargs)`` method, so it works with RTC-Tools's
    built-in IO mixins (:class:`PIMixin`, :class:`CSVMixin`, :class:`NetCDFMixin`)
    as well as external IO mixins that implement ``read_seed_timeseries()``.
    """

    _external_seed_path: Path | None = None
    _loaded_seed: list[dict[str, Timeseries]] | None = None
    _seed_logged: bool = False
    _seed_options: SeedOptions | None = None

    def seed_options(self) -> SeedOptions:
        """Return seeding configuration. Override in subclasses to enable seeding."""
        return SeedOptions()

    @property
    def using_external_seed(self) -> bool:
        """Return ``True`` when :meth:`pre` loaded a usable external seed file."""
        return bool(self._loaded_seed)

    @property
    def external_seed_path(self) -> Path | None:
        """Return the :class:`Path` of the loaded external seed file, or ``None``."""
        if not self.using_external_seed:
            return None
        return self._external_seed_path

    def seed_timeseries(self, ensemble_member: int = 0) -> dict[str, Timeseries] | None:
        """Return the external seed timeseries dict for ``ensemble_member``.

        If the seed file contains fewer ensemble members than the problem, the first
        member's timeseries are returned.
        """
        if not self.using_external_seed:
            return None
        if ensemble_member < len(self._loaded_seed):
            return self._loaded_seed[ensemble_member]
        return self._loaded_seed[0]

    def _load_seed_file(
        self, path: Path, options: SeedOptions
    ) -> list[dict[str, Timeseries]] | None:
        reader = getattr(self, "read_seed_timeseries", None)
        if reader is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not define read_seed_timeseries(). "
                "Use an IO mixin that implements read_seed_timeseries() (such as "
                "PIMixin, CSVMixin, or NetCDFMixin)."
            )
        return reader(path, **options.reader_options)

    def pre(self) -> None:
        if isinstance(self, HomotopyMixin):
            raise TypeError(
                "SeedMixin cannot be combined with HomotopyMixin. SeedMixin solves the "
                "problem directly; set the homotopy parameter to 1.0 in parameters() "
                "instead of using HomotopyMixin."
            )

        super().pre()
        self._external_seed_path = None
        self._loaded_seed = None
        self._seed_logged = False
        self._seed_options = self.seed_options()

        if self._seed_options.seed_timeseries is None:
            return

        path = Path(self._seed_options.seed_timeseries)
        try:
            loaded = self._load_seed_file(path, self._seed_options)
        except (OSError, ValueError) as exc:
            logger.warning(f"SeedMixin: Failed to read seed file '{path}': {exc}")
            loaded = None
        if not loaded:
            logger.warning(
                f"SeedMixin: Seed file '{path}' is missing, unreadable, or contains no "
                "finite values. Using the default seed."
            )
            return

        self._external_seed_path = path
        self._loaded_seed = loaded
        logger.info(f"SeedMixin: Loaded external seed file '{path.name}'.")

    @staticmethod
    def _merge_timeseries_1d(
        target_times: np.ndarray,
        seed_times: np.ndarray,
        seed_values: np.ndarray,
        default_values: np.ndarray,
        tail_extrapolation: TailExtrapolation = "default",
    ) -> np.ndarray:
        merged = np.array(default_values, dtype=np.float64, copy=True)

        if len(seed_times) == 0 or len(target_times) == 0:
            return merged

        # Exact-timestamp matching (preserves NaN holes without interpolating across them)
        idx = np.searchsorted(seed_times, target_times)
        right_idx = np.minimum(idx, len(seed_times) - 1)
        left_idx = np.maximum(idx - 1, 0)
        right_diff = np.abs(seed_times[right_idx] - target_times)
        left_diff = np.abs(seed_times[left_idx] - target_times)
        use_left = (idx > 0) & ((idx >= len(seed_times)) | (left_diff < right_diff))
        nearest_idx = np.where(use_left, left_idx, right_idx)
        nearest_diff = np.where(use_left, left_diff, right_diff)

        matched = nearest_diff <= 1e-6
        if np.any(matched):
            matched_positions = np.nonzero(matched)[0]
            matched_vals = seed_values[nearest_idx[matched_positions]]
            finite_mask = np.isfinite(matched_vals)
            merged[matched_positions[finite_mask]] = matched_vals[finite_mask]

        # Interior interpolation for unmatched timestamps between two finite seed points
        unmatched_positions = np.nonzero(~matched)[0]
        for pos in unmatched_positions:
            t = float(target_times[pos])
            right = int(idx[pos])
            left = right - 1
            if left >= 0 and right < len(seed_times):
                v_l = seed_values[left]
                v_r = seed_values[right]
                if np.isfinite(v_l) and np.isfinite(v_r):
                    dt = seed_times[right] - seed_times[left]
                    if dt > 0.0:
                        frac = (t - seed_times[left]) / dt
                        merged[pos] = v_l + frac * (v_r - v_l)

        # hold_last: every target timestamp after the last finite seed value gets that value,
        # both beyond the end of the seed file and at trailing NaN values on the seed grid.
        if tail_extrapolation == "hold_last":
            finite_indices = np.nonzero(np.isfinite(seed_values))[0]
            if len(finite_indices) > 0:
                last_idx = int(finite_indices[-1])
                tail = target_times > seed_times[last_idx] + 1e-6
                merged[tail] = seed_values[last_idx]

        return merged

    @staticmethod
    def _normalize_seed_values(seed_times: np.ndarray, seed_values: np.ndarray) -> np.ndarray:
        """Restore the timestep axis when ``Timeseries.__init__`` squeezed a 1-sample vector."""
        if len(seed_times) == 1:
            if seed_values.ndim == 0:
                return seed_values.reshape(1)
            if seed_values.ndim == 1 and len(seed_values) > 1:
                return seed_values[np.newaxis, :]
            if seed_values.ndim >= 2 and seed_values.shape[0] != 1:
                return seed_values[np.newaxis, ...]
        return seed_values

    @classmethod
    def _merge_timeseries(
        cls,
        target_times: np.ndarray,
        seed_ts: Timeseries,
        default_values: np.ndarray,
        tail_extrapolation: TailExtrapolation = "default",
    ) -> np.ndarray:
        """Overlay finite values of ``seed_ts`` onto ``default_values`` at ``target_times``.

        * Exact timestamp matches (within ``1e-6`` s) take the finite seed value directly.
        * Unmatched interior timestamps strictly bracketed by two adjacent finite seed
          points are linearly interpolated.
        * Missing (``NaN``) holes before the last finite seed point and timestamps before
          the seed start keep ``default_values``.
        * Timestamps strictly after the last finite seed point (beyond the end of the seed
          or at trailing ``NaN`` values) keep ``default_values`` when
          ``tail_extrapolation == "default"``, or carry the last finite seed value forward
          when ``tail_extrapolation == "hold_last"``.
        """
        merged = np.array(default_values, dtype=np.float64, copy=True)
        seed_times = np.asarray(seed_ts.times, dtype=np.float64)
        seed_values = cls._normalize_seed_values(
            seed_times, np.asarray(seed_ts.values, dtype=np.float64)
        )

        if len(seed_times) == 0 or len(target_times) == 0:
            return merged

        if len(seed_times) > 1 and np.any(seed_times[1:] < seed_times[:-1]):
            order = np.argsort(seed_times, kind="mergesort")
            seed_times = seed_times[order]
            seed_values = seed_values[order]

        if seed_values.ndim == 1 and merged.ndim == 1:
            return cls._merge_timeseries_1d(
                target_times, seed_times, seed_values, merged, tail_extrapolation
            )

        if seed_values.ndim > 1 and merged.ndim > 1 and seed_values.shape[1:] != merged.shape[1:]:
            raise ValueError(
                f"Component shape mismatch between seed {seed_values.shape[1:]} "
                f"and default {merged.shape[1:]}."
            )

        comp_shape = seed_values.shape[1:] if seed_values.ndim > 1 else merged.shape[1:]
        if merged.ndim == 1:
            merged = np.broadcast_to(
                merged.reshape((len(target_times),) + (1,) * len(comp_shape)),
                (len(target_times), *comp_shape),
            ).copy()
        if seed_values.ndim == 1:
            seed_values = np.broadcast_to(
                seed_values.reshape((len(seed_times),) + (1,) * len(comp_shape)),
                (len(seed_times), *comp_shape),
            )

        for comp_idx in np.ndindex(comp_shape):
            sel = (slice(None), *comp_idx)
            merged[sel] = cls._merge_timeseries_1d(
                target_times, seed_times, seed_values[sel], merged[sel], tail_extrapolation
            )

        return merged

    def _variable_component_size(self, variable: str) -> int | None:
        alias_rel = getattr(self, "alias_relation", None)
        canonical = alias_rel.canonical_signed(variable)[0] if alias_rel is not None else variable

        for candidate in (canonical, variable):
            try:
                sym = self.variable(candidate)
            except Exception:
                sym = None
            if sym is not None and hasattr(sym, "size1") and sym.size1() > 0:
                return int(sym.size1())

        for attr in ("path_variables", "extra_variables"):
            try:
                syms = getattr(self, attr)
            except (AttributeError, NotImplementedError):
                continue
            if not syms:
                continue
            for sym in syms:
                sym_name = sym.name()
                sym_canon = (
                    alias_rel.canonical_signed(sym_name)[0] if alias_rel is not None else sym_name
                )
                if sym_name in (variable, canonical) or sym_canon == canonical:
                    return int(sym.size1())

        for attr in ("differentiated_states", "algebraic_states", "controls"):
            try:
                names = getattr(self, attr)
            except (AttributeError, NotImplementedError):
                continue
            if not names:
                continue
            for name in names:
                name_canon = alias_rel.canonical_signed(name)[0] if alias_rel is not None else name
                if name in (variable, canonical) or name_canon == canonical:
                    return 1

        return None

    @staticmethod
    def _coerce_default_values(
        existing: Any,
        n_target: int,
        expected_comp_shape: tuple[int, ...],
        var_size: int | None,
    ) -> np.ndarray:
        existing_arr = np.asarray(existing, dtype=np.float64)
        if existing_arr.ndim == 0:
            return np.full((n_target, *expected_comp_shape), float(existing_arr), dtype=np.float64)

        if existing_arr.ndim == 1:
            if not expected_comp_shape:
                if len(existing_arr) == n_target:
                    return existing_arr.copy()
                if len(existing_arr) == 1:
                    return np.full(n_target, float(existing_arr[0]), dtype=np.float64)
                if var_size is None:
                    return np.broadcast_to(existing_arr, (n_target, *existing_arr.shape)).copy()
                raise ValueError(
                    f"Scalar seed array length {len(existing_arr)} does not match "
                    f"target timestep count {n_target}."
                )

            comp_len = expected_comp_shape[0]
            if len(existing_arr) == comp_len:
                return np.broadcast_to(existing_arr, (n_target, comp_len)).copy()
            if n_target > 1 and len(existing_arr) == n_target * comp_len:
                return existing_arr.reshape((comp_len, n_target)).T.copy()
            if len(existing_arr) == 1:
                return np.full((n_target, comp_len), float(existing_arr[0]), dtype=np.float64)
            return np.broadcast_to(existing_arr, (n_target, *expected_comp_shape)).copy()

        if existing_arr.shape[0] == n_target:
            return existing_arr.copy()
        if existing_arr.shape[0] == 1:
            return np.broadcast_to(existing_arr, (n_target, *existing_arr.shape[1:])).copy()
        return np.broadcast_to(existing_arr, (n_target, *existing_arr.shape)).copy()

    def seed(self, ensemble_member: int):
        base_seed = super().seed(ensemble_member)

        # Only the first solve uses the external seed. With GoalProgrammingMixin, later
        # priorities are seeded with the results of the previous priority.
        if not self.using_external_seed or not getattr(self, "_gp_first_run", True):
            return base_seed

        external_seed = self.seed_timeseries(ensemble_member)
        if not external_seed:
            return base_seed

        # Copy base_seed so cached default seed dictionaries are never mutated.
        try:
            merged_seed = AliasDict(self.alias_relation)
            merged_seed.update(base_seed)
        except (AttributeError, NotImplementedError):
            merged_seed = dict(base_seed)

        options = self._seed_options if self._seed_options is not None else self.seed_options()
        default_times = np.asarray(self.times(), dtype=np.float64)
        interp_method_fn = getattr(self, "interpolation_method", None)

        scalar_time_vars: set[str] = set()
        try:
            scalar_time_vars.update(sym.name() for sym in self.extra_variables)
        except (AttributeError, NotImplementedError):
            pass
        try:
            scalar_time_vars.update(self.integrated_states)
        except (AttributeError, NotImplementedError):
            pass
        alias_rel = getattr(self, "alias_relation", None)
        if alias_rel is not None and scalar_time_vars:
            scalar_time_vars.update(
                alias_rel.canonical_signed(name)[0] for name in list(scalar_time_vars)
            )

        seeded_count = 0

        for variable, seed_ts in external_seed.items():
            is_scalar_time_var = variable in scalar_time_vars or (
                alias_rel is not None
                and alias_rel.canonical_signed(variable)[0] in scalar_time_vars
            )
            if is_scalar_time_var:
                try:
                    t0 = float(self.initial_time)
                except (AttributeError, NotImplementedError):
                    t0 = float(default_times[0]) if len(default_times) > 0 else 0.0
                target_times = np.array([t0], dtype=np.float64)
            else:
                try:
                    target_times = np.asarray(self.times(variable), dtype=np.float64)
                except KeyError:
                    target_times = default_times

            seed_times_arr = np.asarray(seed_ts.times, dtype=np.float64)
            seed_vals_arr = self._normalize_seed_values(
                seed_times_arr, np.asarray(seed_ts.values, dtype=np.float64)
            )
            seed_comp_shape = seed_vals_arr.shape[1:]
            var_size = self._variable_component_size(variable)
            if var_size is not None and var_size > 1:
                expected_comp_shape: tuple[int, ...] = (var_size,)
            elif var_size == 1:
                expected_comp_shape = ()
            else:
                expected_comp_shape = seed_comp_shape

            if variable in merged_seed:
                existing = merged_seed[variable]
                if isinstance(existing, Timeseries):
                    existing_times = np.asarray(existing.times, dtype=np.float64)
                    existing_values = self._normalize_seed_values(
                        existing_times, np.asarray(existing.values, dtype=np.float64)
                    )
                    if len(target_times) > 0 and len(existing_times) > 0:
                        interpolation_method = (
                            interp_method_fn(variable)
                            if interp_method_fn is not None
                            else self.INTERPOLATION_LINEAR
                        )
                        default_values = np.asarray(
                            self.interpolate(
                                target_times,
                                existing_times,
                                existing_values,
                                0.0,
                                0.0,
                                interpolation_method,
                            ),
                            dtype=np.float64,
                        )
                        if default_values.ndim == 1 and expected_comp_shape:
                            default_values = np.broadcast_to(
                                default_values.reshape(
                                    (len(target_times),) + (1,) * len(expected_comp_shape)
                                ),
                                (len(target_times), *expected_comp_shape),
                            ).copy()
                    else:
                        comp_shape = existing_values.shape[1:] or expected_comp_shape
                        default_values = np.zeros(
                            (len(target_times), *comp_shape), dtype=np.float64
                        )
                else:
                    default_values = self._coerce_default_values(
                        existing, len(target_times), expected_comp_shape, var_size
                    )
            else:
                default_values = np.zeros(
                    (len(target_times), *expected_comp_shape), dtype=np.float64
                )

            merged_values = self._merge_timeseries(
                target_times,
                seed_ts,
                default_values,
                tail_extrapolation=options.tail_extrapolation,
            )
            if is_scalar_time_var:
                merged_seed[variable] = (
                    float(merged_values[0]) if merged_values.ndim == 1 else merged_values[0]
                )
            else:
                merged_seed[variable] = Timeseries(target_times, merged_values)
            seeded_count += 1

        if not self._seed_logged:
            seed_path = self.external_seed_path
            seed_label = seed_path.name if seed_path is not None else "<external>"
            logger.info(
                f"SeedMixin: Applied external seed '{seed_label}' "
                f"({seeded_count} variable timeseries)."
            )
            self._seed_logged = True

        return merged_seed
