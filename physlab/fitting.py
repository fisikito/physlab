"""
physlab.fitting
===============
Curve fitting via Orthogonal Distance Regression (ODR), model creation from
symbolic expressions, and multi-model comparison.

Functions
---------
odr_regression    : Fit a model to data with errors in both X and Y.
model_from_string : Create an ODR-compatible model from a formula string.
compare_models    : Rank multiple fits using AIC, BIC and reduced χ².
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import sympy as sp
from scipy.odr import ODR, Model, RealData
from scipy.stats import chi2 as chi2_stat

from physlab.core import (
    FitResult,
    LabData,
    residuals,
    round_uncertainty_vec,
)


def odr_regression(
    x_data: LabData,
    y_data: LabData,
    model_func: Callable,
    initial_params: List[float],
    *,
    x_min: Optional[float] = None,
    x_max: Optional[float] = None,
    n_plot_points: int = 300,
    model_name: str = "",
    param_names: Optional[List[str]] = None,
) -> FitResult:
    """
    Fit a model to experimental data using Orthogonal Distance Regression.

    ODR minimises the sum of squared orthogonal distances from the data
    points to the model curve, correctly accounting for uncertainties in
    **both** the independent and dependent variables.

    Parameters
    ----------
    x_data, y_data : :class:`~physlab.core.LabData`
        Data with associated uncertainties. If all uncertainties are zero
        for one axis, that axis is treated as exact (standard least squares).
    model_func      : Callable with signature ``f(beta, x) -> y``.
                      Use :func:`model_from_string` to generate one from a
                      symbolic expression.
    initial_params  : Initial guess for the parameter vector ``beta``.
    x_min, x_max    : Optional range for the fitted curve.
                      Defaults to the range of the data.
    n_plot_points   : Number of points in the fitted curve (default 300).
    model_name      : Human-readable model name (used in summaries and LaTeX).
    param_names     : Names of the parameters in order
                      (e.g. ``["a", "b"]`` for a linear fit).

    Returns
    -------
    :class:`~physlab.core.FitResult`
        Rich result object with ``.summary()``, ``.to_dataframe()``,
        ``.to_latex()``, and dict-like ``result["beta"]`` access.

    Raises
    ------
    ValueError : If x_data and y_data have different lengths.

    Examples
    --------
    >>> from physlab import LabData, odr_regression, linear_model
    >>> x = LabData("x", [1, 2, 3, 4, 5], uncertainty=0.1, units="s")
    >>> y = LabData("y", [2.1, 4.0, 5.9, 8.2, 10.0], uncertainty=0.3, units="m")
    >>> result = odr_regression(x, y, linear_model, [0.0, 2.0],
    ...                         model_name="Linear fit", param_names=["a", "b"])
    >>> result.summary()

    >>> # Using a custom model:
    >>> model = model_from_string("A * exp(-b * x) + c", ["A", "b", "c"])
    >>> result = odr_regression(x, y, model, [100.0, 0.5, 0.0])
    """
    if len(x_data) != len(y_data):
        raise ValueError(
            f"x_data and y_data must have the same length "
            f"({len(x_data)} vs {len(y_data)})."
        )

    x  = x_data.values
    y  = y_data.values
    sx = x_data.uncertainties if np.any(x_data.uncertainties > 0) else None
    sy = y_data.uncertainties if np.any(y_data.uncertainties > 0) else None

    output = ODR(
        RealData(x, y, sx=sx, sy=sy),
        Model(model_func),
        initial_params,
        maxit=50_000,
    ).run()

    beta, err = output.beta, output.sd_beta
    dof  = len(x) - len(beta)
    chi2 = float(output.sum_square)
    p    = float(1.0 - chi2_stat.cdf(chi2, dof)) if dof > 0 else float("nan")
    R    = float(np.corrcoef(y, model_func(beta, x))[0, 1])

    beta_r, err_r = round_uncertainty_vec(beta, err)

    x0 = x_min if x_min is not None else x.min()
    x1 = x_max if x_max is not None else x.max()
    xp = np.linspace(x0, x1, n_plot_points)

    norm_res = residuals(
        y, model_func(beta, x),
        y_data.uncertainties if sy is not None else None,
    )

    raw = {
        "beta":          beta_r,
        "err_total":     err_r,
        "R_correlation": R,
        "chi2":          chi2,
        "reduced_chi2":  float(output.res_var),
        "p_value":       p,
        "dof":           dof,
        "plot_data":     (xp, model_func(beta, xp)),
        "residuals":     norm_res,
    }
    return FitResult(
        raw,
        model_name=model_name,
        param_names=param_names,
        x_data=x_data,
        y_data=y_data,
    )


def model_from_string(
    formula: str,
    param_names: List[str],
    var_name: str = "x",
) -> Callable:
    """
    Create an ODR-compatible model function from a SymPy formula string.

    This removes the need to write Python functions for simple custom models.
    The formula is compiled to a NumPy lambda via SymPy's ``lambdify``,
    so numerical performance is equivalent to hand-written functions.

    Parameters
    ----------
    formula     : Mathematical expression as a string. Parameter names must
                  match *param_names* exactly. The independent variable is
                  *var_name* (default ``"x"``).
    param_names : Ordered list of parameter names as they appear in ``beta``.
    var_name    : Name of the independent variable in the formula.

    Returns
    -------
    Callable with signature ``f(beta, x)`` ready for :func:`odr_regression`.

    Raises
    ------
    ValueError : If the formula contains symbols not declared in *param_names*.

    Examples
    --------
    >>> # y = a·exp(-b·x) + c
    >>> model = model_from_string("a * exp(-b * x) + c", ["a", "b", "c"])
    >>> result = odr_regression(x, y, model, [100.0, 0.5, 0.0])

    >>> # Hill / sigmoidal: y = A / (1 + (x/x0)^n)
    >>> model = model_from_string("A / (1 + (x / x0)**n)", ["A", "x0", "n"])

    >>> # Sinusoidal: y = a·sin(ω·x + φ)
    >>> model = model_from_string("a * sin(omega * x + phi)", ["a", "omega", "phi"])

    Notes
    -----
    Supported syntax: ``**``, ``sqrt()``, ``exp()``, ``log()``,
    ``sin()``, ``cos()``, ``tan()``, ``abs()``, ``pi``, ``E``.
    """
    expr   = sp.sympify(formula)
    x_sym  = sp.Symbol(var_name)
    p_syms = [sp.Symbol(p) for p in param_names]

    undeclared = expr.free_symbols - {x_sym} - set(p_syms)
    if undeclared:
        raise ValueError(
            f"model_from_string: undeclared symbols in formula: "
            f"{', '.join(str(s) for s in sorted(undeclared, key=str))}. "
            f"Add them to param_names or check spelling."
        )

    lam = sp.lambdify([x_sym, *p_syms], expr, modules="numpy")

    def model_fn(beta: np.ndarray, x: np.ndarray) -> np.ndarray:
        return lam(x, *beta)

    model_fn.__name__ = f"model({formula})"
    model_fn.__doc__  = (
        f"Auto-generated ODR model.\n"
        f"Formula    : {formula}\n"
        f"Parameters : {param_names}\n"
        f"Variable   : {var_name}"
    )
    return model_fn


def compare_models(
    results: List[FitResult],
    names: Optional[List[str]] = None,
    criterion: str = "aic",
) -> pd.DataFrame:
    """
    Compare multiple ODR fits using information criteria and goodness-of-fit.

    Information criteria (lower is better):

    - **AIC** = χ² + 2·k  (Akaike — penalises free parameters mildly)
    - **BIC** = χ² + k·ln(n)  (Bayesian — penalises more for larger n)

    where k = number of parameters, n = number of data points.

    Parameters
    ----------
    results   : List of :class:`~physlab.core.FitResult` objects.
    names     : Model labels (overrides ``result.model_name``).
    criterion : Column used for sorting: ``"aic"``, ``"bic"``,
                ``"chi2r"``, or ``"p_value"``.

    Returns
    -------
    :class:`~pandas.DataFrame` sorted by *criterion*, with columns:
    model, k, n, χ², χ²ᵣ, p-value, R, AIC, ΔAIC, BIC, ΔBIC, best.

    Examples
    --------
    >>> res_lin = odr_regression(x, y, linear_model,    [0, 1],    model_name="Linear")
    >>> res_par = odr_regression(x, y, parabolic_model, [0, 1, 0], model_name="Parabolic")
    >>> res_pow = odr_regression(x, y, power_law_model, [1, 1.5],  model_name="Power law")
    >>> df = compare_models([res_lin, res_par, res_pow])
    """
    if not results:
        raise ValueError("Provide at least one FitResult.")

    rows = []
    for i, r in enumerate(results):
        label = (
            names[i] if names and i < len(names) else
            r.model_name or f"Model {i + 1}"
        )
        k    = len(r.beta)
        n    = r.dof + k
        aic  = r.chi2 + 2 * k
        bic  = r.chi2 + k * np.log(n)
        rows.append({
            "model":   label,
            "k (β)":  k,
            "n":       n,
            "χ²":      round(r.chi2, 4),
            "χ²ᵣ":     round(r.reduced_chi2, 4),
            "p-value": round(r.p_value, 4),
            "R":       round(r.R, 5),
            "AIC":     round(aic, 3),
            "BIC":     round(bic, 3),
            "_aic":    aic,
            "_bic":    bic,
        })

    sort_map = {
        "aic":     "_aic",
        "bic":     "_bic",
        "chi2r":   "χ²ᵣ",
        "p_value": "p-value",
    }
    sort_col = sort_map.get(criterion, "_aic")

    df = pd.DataFrame(rows).sort_values(sort_col).reset_index(drop=True)
    df["ΔAIC"] = (df["_aic"] - df["_aic"].min()).round(3)
    df["ΔBIC"] = (df["_bic"] - df["_bic"].min()).round(3)
    df["best"]  = ""
    df.loc[df[sort_col].idxmin(), "best"] = "◀ best"
    df = df.drop(columns=["_aic", "_bic"])

    col_order = ["model", "k (β)", "n", "χ²", "χ²ᵣ", "p-value",
                 "R", "AIC", "ΔAIC", "BIC", "ΔBIC", "best"]
    df = df[[c for c in col_order if c in df.columns]]

    width = 72
    print(f"\n{'─' * width}")
    print(f"  Model comparison — sorted by {criterion.upper()}")
    print(f"{'─' * width}")
    print(df.to_string(index=True))
    print(f"{'─' * width}")
    print("  Rule of thumb for ΔAIC: < 2 → weak evidence, 2–10 → considerable, > 10 → decisive")
    print(f"{'─' * width}\n")

    return df
