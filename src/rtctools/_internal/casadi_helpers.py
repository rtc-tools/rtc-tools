import logging

import casadi as ca
import numpy as np

logger = logging.getLogger("rtctools")

# Limit the number of times we try to substitute in external functions, e.g. in
# case of infinite recursion. Generally unlikely that we will hit this limit for
# any reasonable use case.
MAX_SUBSTITUTE_DEPTH = 10


def is_affine(expr, symbols):
    try:
        Af = ca.Function("f", [symbols], [ca.jacobian(expr, symbols)]).expand()
    except RuntimeError as error:
        if "'eval_sx' not defined for" in str(error):
            Af = ca.Function("f", [symbols], [ca.jacobian(expr, symbols)])
        else:
            raise
    return Af.sparsity_jac(0, 0).nnz() == 0


def nullvertcat(*L):
    """
    Like vertcat, but creates an MX with consistent dimensions even if L is empty.
    """
    if len(L) == 0:
        return ca.DM(0, 1)
    else:
        return ca.vertcat(*L)


def substitute_in_external(
    expr: list[ca.MX],
    symbols: list[ca.MX],
    values: list[ca.MX | ca.DM | float],
    /,
    resolve_numerically=False,
):
    # We expect expr to be a list of (at most) length 1
    assert len(expr) <= 1

    if not expr or len(symbols) == 0 or all(isinstance(x, ca.DM) for x in expr):
        return expr
    elif not expr:
        return []
    elif not resolve_numerically:
        f = ca.Function("f", symbols, expr)
        return f.call(values, True, False)
    else:
        # CasADi < 3.7 workaround: f.call() with MX values returns wrapped
        # results like f(...){0}. Resolve symbolics with ca.substitute(), and
        # convert resulting MX constants to floats first. Remove when dropping
        # support for CasADi 3.6.x.
        resolved_values = list(values)
        for _ in range(MAX_SUBSTITUTE_DEPTH):
            for i, v in enumerate(resolved_values):
                if isinstance(v, ca.MX) and not v.is_constant():
                    resolved_values[i] = ca.substitute([v], symbols, resolved_values)[0]
                elif isinstance(v, ca.MX):
                    resolved_values[i] = float(v)

            # Substitute in expression using f.call() for external function support
            f = ca.Function("f", symbols, expr).expand()
            expr = f.call(resolved_values, True, False)
            if expr[0].is_constant():
                break

        return expr


def interpolate(ts, xs, t, equidistant, mode=0):
    if mode != 0:
        # Piecewise constant: mode 1 is floor, mode 2 is ceil
        ts = np.asarray(ts)
        if (ts[1:] <= ts[:-1]).any():
            raise ValueError("Time stamps must be strictly increasing.")
        if isinstance(xs, np.ndarray):
            xs = ca.DM(xs)
        if mode == 1:
            knots = np.maximum(np.searchsorted(ts, t, "right") - 1, 0)
        else:
            knots = np.minimum(np.searchsorted(ts, t, "left"), len(ts) - 1)
        return xs[knots.tolist(), :]

    # CasADi fails if there is just a single point. Just "extrapolate" based on
    # that point, just as CasADi would do for entries in 't' outside the range
    # of 'ts'.
    if len(ts) == 1:
        assert xs.size1() == 1
        return ca.vertcat(*[xs] * len(t))

    return ca.interp1d(ts, xs, t, "linear", equidistant)
