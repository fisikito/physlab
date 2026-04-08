"""
physlab.latex
=============
LaTeX export utilities for lab reports.

Functions
---------
dataframe_to_latex : Convert a DataFrame to a formatted LaTeX table.
fit_to_latex       : Generate a LaTeX table for ODR fit results.
"""

from __future__ import annotations

import textwrap
from typing import List, Optional, Union

import pandas as pd

from physlab.core import FitResult, round_uncertainty_vec


def dataframe_to_latex(
    df: pd.DataFrame,
    caption: str = "Experimental results",
    label: str = "tab:data",
    apply_rounding: bool = True,
) -> str:
    """
    Convert a DataFrame (values + ``sigma_*`` columns) to a LaTeX table.

    Columns whose uncertainty is constant across all rows have that
    uncertainty moved into the column header, e.g. ``$x \\pm 0.1$``.
    Variable uncertainties appear as a separate ``$\\sigma_x$`` column.

    Parameters
    ----------
    df              : DataFrame produced by :func:`~physlab.core.combine_dataframes`
                      or :func:`~physlab.core.propagate_complex_uncertainty`.
    caption         : Table caption.
    label           : LaTeX ``\\label{}`` value.
    apply_rounding  : If True, apply significant-figure rounding to
                      variable uncertainty columns.

    Returns
    -------
    LaTeX source string (also printed to stdout).

    Examples
    --------
    >>> from physlab import combine_dataframes, dataframe_to_latex
    >>> df = combine_dataframes([x, y, F])
    >>> latex = dataframe_to_latex(df, caption="Position and force measurements")
    """
    final_df  = pd.DataFrame()
    main_vars = [c for c in df.columns if not c.startswith("sigma_")]

    for var in main_vars:
        sigma_col = f"sigma_{var}"
        if sigma_col not in df.columns:
            final_df[f"${var}$"] = df[var]
            continue

        if df[sigma_col].nunique() == 1:
            unc = df[sigma_col].iloc[0]
            final_df[f"${var} \\pm {unc}$"] = df[var]
        else:
            if apply_rounding:
                vr, ur = round_uncertainty_vec(
                    df[var].to_numpy(), df[sigma_col].to_numpy()
                )
                final_df[f"${var}$"]               = vr
                final_df[f"$\\sigma_{{{var}}}$"]   = ur
            else:
                final_df[f"${var}$"]               = df[var]
                final_df[f"$\\sigma_{{{var}}}$"]   = df[sigma_col]

    latex = final_df.to_latex(
        index=False,
        escape=False,
        column_format="c" * len(final_df.columns),
        caption=caption,
        label=label,
        position="htbp",
    )
    print(latex)
    return latex


def fit_to_latex(
    fit_result: Union[FitResult, dict],
    param_names: Optional[List[str]] = None,
    label: str = "tab:fit",
) -> str:
    """
    Generate a LaTeX table summarising an ODR fit.

    Parameters
    ----------
    fit_result  : :class:`~physlab.core.FitResult` or legacy dict.
    param_names : LaTeX names for the parameters
                  (e.g. ``["a_0", r"\\omega", "A"]``).
    label       : LaTeX ``\\label{}`` value.

    Returns
    -------
    LaTeX source string (also printed to stdout).

    Examples
    --------
    >>> result = odr_regression(x, y, linear_model, [0, 1], model_name="Linear")
    >>> fit_to_latex(result, param_names=["a_0", "a_1"])
    """
    if isinstance(fit_result, FitResult):
        return fit_result.to_latex(param_names=param_names, label=label)

    # Backwards compatibility with legacy dict output
    beta  = fit_result["beta"]
    err   = fit_result["err_total"]
    names = param_names or [f"\\beta_{i}" for i in range(len(beta))]

    rows = "\n".join(
        f"  ${names[i]}$ & ${beta[i]}$ & ${err[i]}$ \\\\"
        for i in range(len(beta))
    )
    latex = textwrap.dedent(f"""\
    \\begin{{table}}[htbp]
    \\centering
    \\begin{{tabular}}{{lcc}}
    \\hline
    Parameter & Value & Uncertainty \\\\
    \\hline
    {rows}
    \\hline
      $\\chi^2$ & \\multicolumn{{2}}{{c}}{{${fit_result['chi2']:.4g}$}} \\\\
      $\\chi^2_{{\\nu}}$ & \\multicolumn{{2}}{{c}}{{${fit_result['reduced_chi2']:.4f}$}} \\\\
      $p$-value & \\multicolumn{{2}}{{c}}{{${fit_result['p_value']:.4f}$}} \\\\
    \\hline
    \\end{{tabular}}
    \\caption{{ODR fit results}}
    \\label{{{label}}}
    \\end{{table}}""")
    print(latex)
    return latex
