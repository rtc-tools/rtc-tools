from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from rtctools._internal.alias_tools import AliasDict
from rtctools.optimization.optimization_problem import OptimizationProblem
from rtctools.optimization.timeseries import Timeseries

logger = logging.getLogger("rtctools")

TailExtrapolation = Literal["default", "hold_last"]
_VALID_TAIL_EXTRAPOLATIONS = ("default", "hold_last")


@dataclass
class SeedOptions:
    """Configuration options for :class:`SeedMixin`.

    Attributes:
        seed_timeseries: Path or sequence of paths to external seed files. When
            multiple paths are provided, they are attempted in order until one
            succeeds. ``None`` disables external seeding.
        fallback: If ``True``, fall back to default seeding (no external seed)
            when all configured external seeds fail to converge.
        tail_extrapolation: Strategy for target timestamps strictly after the
            last finite timestamp in the seed file. ``"default"`` keeps the
            default seed value (or ``0.0``); ``"hold_last"`` carries the last
            finite seed value forward across the unseeded tail (useful for
            rolling-horizon operational runs).
        max_iter_seeded: Optional iteration cap applied to IPOPT/Bonmin during
            the initial seeded solve so an unsuitable seed fails fast and
            triggers fallback promptly. ``None`` leaves the solver's configured
            iteration limit unchanged.
        homotopy_theta_start: Starting homotopy parameter value used by
            :class:`HomotopyMixin` while an external seed is active. Defaults
            to ``1.0`` (attempt the full non-linear problem directly when
            seeded, reverting to the model's normal ``theta_start`` on
            fallback). Set to ``None`` to leave :class:`HomotopyMixin`'s
            ``theta_start`` unchanged.
        reader_options: Optional backend-specific keyword arguments forwarded
            to :meth:`read_seed_timeseries`.
    """

    seed_timeseries: Path | str | Sequence[Path | str] | None = None
    fallback: bool = True
    tail_extrapolation: TailExtrapolation = "default"
    max_iter_seeded: int | None = None
    homotopy_theta_start: float | None = 1.0
    reader_options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.tail_extrapolation not in _VALID_TAIL_EXTRAPOLATIONS:
            raise ValueError(
                f"Invalid tail_extrapolation {self.tail_extrapolation!r}. "
                f"Expected one of {_VALID_TAIL_EXTRAPOLATIONS}."
            )
        if self.max_iter_seeded is not None:
            if (
                isinstance(self.max_iter_seeded, bool)
                or not isinstance(self.max_iter_seeded, (int, np.integer))
                or self.max_iter_seeded <= 0
            ):
                raise ValueError(
                    f"max_iter_seeded must be a positive integer, got {self.max_iter_seeded!r}."
                )
            self.max_iter_seeded = int(self.max_iter_seeded)
        if self.homotopy_theta_start is not None and not (0.0 <= self.homotopy_theta_start <= 1.0):
            raise ValueError(
                f"homotopy_theta_start must be in [0.0, 1.0], got {self.homotopy_theta_start!r}."
            )


class SeedMixin(OptimizationProblem):
    """Mixin that provides external timeseries seeding with automatic fallback.

    Place ``SeedMixin`` before ``HomotopyMixin`` and ``GoalProgrammingMixin`` in
    the class inheritance order so that:

    * :meth:`optimize` runs :meth:`pre` once, tries each configured external seed
      in turn, and falls back to default seeding when all external seeds fail
      before running :meth:`post` once on the final result.
    * :meth:`seed` overlays external seed values onto a copy of the default seed
      on the first solve (first goal-programming priority and initial homotopy
      step) without mutating cached default seeds.

    ``SeedMixin`` inherits from :class:`OptimizationProblem` rather than
    :class:`IOMixin` and loads external seed files via the duck-typed
    ``read_seed_timeseries(path, **kwargs)`` method, so it works with RTC-Tools's
    built-in IO mixins (:class:`PIMixin`, :class:`CSVMixin`, :class:`NetCDFMixin`)
    as well as external IO mixins that implement ``read_seed_timeseries()``.
    """

    _loaded_seeds: list[tuple[Path, list[dict[str, Timeseries]]]]
    _active_seed_index: int | None = None
    _seed_logged_for_attempt: bool = False
    _seed_options: SeedOptions | None = None

    def seed_options(self) -> SeedOptions:
        """Return seeding configuration. Override in subclasses to enable seeding."""
        return SeedOptions()

    @property
    def using_external_seed(self) -> bool:
        """Return ``True`` when an external seed is active for the current attempt."""
        return (
            self._active_seed_index is not None
            and hasattr(self, "_loaded_seeds")
            and 0 <= self._active_seed_index < len(self._loaded_seeds)
        )

    @property
    def active_seed_path(self) -> Path | None:
        """Return the :class:`Path` of the currently active external seed, or ``None``."""
        if not self.using_external_seed:
            return None
        return self._loaded_seeds[self._active_seed_index][0]

    def seed_timeseries(self, ensemble_member: int = 0) -> dict[str, Timeseries] | None:
        """Return the active external seed timeseries dict for ``ensemble_member``."""
        if not self.using_external_seed:
            return None
        _, ensemble_seeds = self._loaded_seeds[self._active_seed_index]
        if ensemble_member < len(ensemble_seeds):
            return ensemble_seeds[ensemble_member]
        return ensemble_seeds[0]

    @staticmethod
    def _normalize_seed_paths(
        seed_timeseries: Path | str | Sequence[Path | str] | None,
    ) -> list[Path]:
        if seed_timeseries is None:
            return []
        if isinstance(seed_timeseries, (str, Path)):
            return [Path(seed_timeseries)]
        return [Path(p) for p in seed_timeseries]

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
        super().pre()
        self._loaded_seeds = []
        self._active_seed_index = None
        self._seed_logged_for_attempt = False
        self._seed_options = self.seed_options()

        paths = self._normalize_seed_paths(self._seed_options.seed_timeseries)
        for path in paths:
            loaded = self._load_seed_file(path, self._seed_options)
            if loaded:
                self._loaded_seeds.append((path, loaded))

        if self._loaded_seeds:
            self._active_seed_index = 0
            logger.info(
                f"SeedMixin: Loaded {len(self._loaded_seeds)} external seed file(s): "
                f"{[p.name for p, _ in self._loaded_seeds]}."
            )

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

        # Precompute last finite seed point if hold_last tail extrapolation is enabled
        last_finite_time: float | None = None
        last_finite_val: float | None = None
        if tail_extrapolation == "hold_last":
            finite_indices = np.nonzero(np.isfinite(seed_values))[0]
            if len(finite_indices) > 0:
                last_idx = int(finite_indices[-1])
                last_finite_time = float(seed_times[last_idx])
                last_finite_val = float(seed_values[last_idx])

        # Interior interpolation and optional tail hold for unmatched timestamps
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
                        continue
            if (
                last_finite_time is not None
                and last_finite_val is not None
                and t > last_finite_time + 1e-6
            ):
                merged[pos] = last_finite_val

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
        * Missing (``NaN``) holes and timestamps before the seed start keep
          ``default_values``.
        * Timestamps strictly after the last finite seed point keep ``default_values``
          when ``tail_extrapolation == "default"``, or carry the last finite seed value
          forward when ``tail_extrapolation == "hold_last"``.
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

    def _is_first_homotopy_step(self) -> bool:
        return bool(getattr(self, "is_first_homotopy_step", True))

    def _is_initial_seeded_solve(self) -> bool:
        return bool(getattr(self, "_gp_first_run", True) and self._is_first_homotopy_step())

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

        if not self.using_external_seed or not self._is_initial_seeded_solve():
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
                    existing_values = np.asarray(existing.values, dtype=np.float64)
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

        if not self._seed_logged_for_attempt:
            seed_path = self.active_seed_path
            seed_label = seed_path.name if seed_path is not None else "<external>"
            logger.info(
                f"SeedMixin: Applied external seed '{seed_label}' "
                f"({seeded_count} variable timeseries)."
            )
            self._seed_logged_for_attempt = True

        return merged_seed

    def solver_options(self):
        options = super().solver_options()
        seed_opts = self._seed_options if self._seed_options is not None else self.seed_options()
        max_iter = seed_opts.max_iter_seeded

        if max_iter is not None and self.using_external_seed and self._is_initial_seeded_solve():
            solver_name = str(options.get("solver", "")).lower()
            if solver_name in ("ipopt", "bonmin"):
                sub_opts = dict(options.get(solver_name, {}))
                existing = sub_opts.get("max_iter")
                sub_opts["max_iter"] = (
                    min(int(existing), max_iter) if existing is not None else max_iter
                )
                options = dict(options)
                options[solver_name] = sub_opts

        return options

    def _clear_seed_caches(self) -> None:
        """Invalidate parameter-dependent ``@cached`` entries (seeds, bounds, history, nominals)."""
        prefixes = (
            "__seed",
            "___default_seed",
            "__bounds",
            "__history",
            "____nominals",
        )
        for attr in list(self.__dict__):
            if any(attr == p or attr.startswith(f"{p}[") for p in prefixes):
                delattr(self, attr)

    def on_seed_fallback(self) -> None:
        """Reset cached solver/transcription state before retrying after a seed failure."""
        if hasattr(self, "clear_transcription_cache"):
            self.clear_transcription_cache()
        self._clear_seed_caches()
        if hasattr(self, "check_collocation_linearity"):
            self.check_collocation_linearity = True
        if hasattr(self, "linear_collocation"):
            self.linear_collocation = False
        self._seed_logged_for_attempt = False

    def optimize(
        self,
        preprocessing: bool = True,
        postprocessing: bool = True,
        log_solver_failure_as_error: bool = True,
    ) -> bool:
        if preprocessing:
            self.pre()

        options = self._seed_options if self._seed_options is not None else self.seed_options()
        loaded_seeds = getattr(self, "_loaded_seeds", [])

        if not loaded_seeds:
            self._active_seed_index = None
            success = super().optimize(
                preprocessing=False,
                postprocessing=False,
                log_solver_failure_as_error=log_solver_failure_as_error,
            )
        else:
            success = False
            for idx, (seed_path, _) in enumerate(loaded_seeds):
                self._active_seed_index = idx
                self._seed_logged_for_attempt = False
                has_more_attempts = (idx + 1 < len(loaded_seeds)) or options.fallback

                logger.info(
                    f"SeedMixin: Starting optimization with external seed '{seed_path.name}'."
                )
                success = super().optimize(
                    preprocessing=False,
                    postprocessing=False,
                    log_solver_failure_as_error=(
                        log_solver_failure_as_error and not has_more_attempts
                    ),
                )
                if success:
                    break

                if has_more_attempts:
                    logger.info(
                        f"SeedMixin: Optimization with external seed '{seed_path.name}' failed. "
                        "Triggering fallback."
                    )
                    self.on_seed_fallback()

            if not success and options.fallback:
                self._active_seed_index = None
                logger.info("SeedMixin: Falling back to default seeding.")
                success = super().optimize(
                    preprocessing=False,
                    postprocessing=False,
                    log_solver_failure_as_error=log_solver_failure_as_error,
                )

        if postprocessing:
            self.post()

        return success
