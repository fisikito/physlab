"""
physlab.plotting
================
Publication-quality plotting for experimental data and ODR fits.

Functions
---------
plot_fit         : Data points with error bars + fitted curve + residuals panel.
set_figure_style : Configure Matplotlib for publication-quality output.
"""

from __future__ import annotations

from typing import Dict, Optional, Union

import matplotlib.pyplot as plt
import numpy as np

from physlab.core import FitResult, LabData

# ---------------------------------------------------------------------------
# Matplotlib style
# ---------------------------------------------------------------------------

_RCPARAMS_BASE: Dict = {
    "font.size":               16.0,
    "text.usetex":             True,
    "figure.subplot.top":      0.9,
    "figure.subplot.right":    0.9,
    "figure.subplot.left":     0.15,
    "figure.subplot.bottom":   0.12,
    "figure.subplot.hspace":   0.4,
    "savefig.dpi":             180,
    "savefig.format":          "png",
    "axes.titlesize":          16.0,
    "axes.labelsize":          18.0,
    "axes.axisbelow":          True,
    "xtick.direction":         "in",
    "ytick.direction":         "in",
    "xtick.major.size":        5.0,
    "xtick.minor.size":        2.25,
    "xtick.major.pad":         7.5,
    "xtick.minor.pad":         7.5,
    "ytick.major.pad":         7.5,
    "ytick.minor.pad":         7.5,
    "ytick.major.size":        5.0,
    "ytick.minor.size":        2.25,
    "xtick.labelsize":         16.0,
    "ytick.labelsize":         16.0,
    "legend.fontsize":         16.0,
    "legend.framealpha":       1.0,
    "figure.titlesize":        16.0,
    "lines.linewidth":         2.0,
}


def set_figure_style(
    tex: bool = True,
    font: str = "serif",
    dpi: int = 180,
    extra: Optional[Dict] = None,
) -> None:
    """
    Configure Matplotlib for publication-quality figures.

    Parameters
    ----------
    tex   : Enable LaTeX text rendering (requires a working LaTeX install).
    font  : Font family (``"serif"``, ``"sans-serif"``, etc.).
    dpi   : Resolution for saved figures.
    extra : Additional ``rcParams`` entries to override defaults.

    Examples
    --------
    >>> set_figure_style(tex=False)          # no LaTeX required
    >>> set_figure_style(tex=True, dpi=300)  # high-res for publication
    >>> set_figure_style(extra={"axes.grid": True})
    """
    params = {
        **_RCPARAMS_BASE,
        "font.family": font,
        "savefig.dpi": dpi,
        "text.usetex": tex,
    }
    if extra:
        params.update(extra)
    plt.rcParams.update(params)


# ---------------------------------------------------------------------------
# Main plot function
# ---------------------------------------------------------------------------

def plot_fit(
    x_data: LabData,
    y_data: LabData,
    fit_result: Union[FitResult, Dict],
    *,
    title: str = "",
    show_residuals: bool = True,
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """
    Plot experimental data with error bars and the fitted model curve.

    Optionally adds a residuals panel below the main plot for visual
    assessment of the fit quality.

    Parameters
    ----------
    x_data, y_data : :class:`~physlab.core.LabData` with uncertainties.
    fit_result     : :class:`~physlab.core.FitResult` (or legacy dict)
                     from :func:`~physlab.fitting.odr_regression`.
    title          : Optional figure title.
    show_residuals : If True (default), add a normalised-residuals panel.
                     Ignored when *ax* is supplied.
    ax             : External :class:`~matplotlib.axes.Axes` to draw into.
                     Useful for multi-panel figures.

    Returns
    -------
    :class:`~matplotlib.figure.Figure`

    Examples
    --------
    >>> result = odr_regression(x, y, linear_model, [0, 1])
    >>> fig = plot_fit(x, y, result, title="Distance vs. time")
    >>> fig.savefig("fit.png")

    >>> # Place two fits side by side:
    >>> fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    >>> plot_fit(x, y, res1, ax=ax1)
    >>> plot_fit(x, y, res2, ax=ax2)
    """
    if ax is not None:
        _draw_fit(ax, x_data, y_data, fit_result, title)
        return ax.get_figure()

    res_arr = (
        fit_result.residuals if isinstance(fit_result, FitResult)
        else fit_result.get("residuals")
    )

    if show_residuals and res_arr is not None:
        fig, (ax_main, ax_res) = plt.subplots(
            2, 1, figsize=(8, 7), sharex=True,
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05},
        )
        _draw_fit(ax_main, x_data, y_data, fit_result, title)
        _draw_residuals(ax_res, x_data, res_arr)
    else:
        fig, ax_main = plt.subplots(figsize=(8, 5))
        _draw_fit(ax_main, x_data, y_data, fit_result, title)

    plt.tight_layout()
    return fig


def _draw_fit(
    ax: plt.Axes,
    x_data: LabData,
    y_data: LabData,
    fit_result: Union[FitResult, Dict],
    title: str,
) -> None:
    """Internal helper: draw data points and fitted curve on *ax*."""
    ax.errorbar(
        x_data.values, y_data.values,
        xerr=x_data.uncertainties,
        yerr=y_data.uncertainties,
        fmt="o", label="Data", capsize=3, markersize=4,
    )

    plot_data  = (
        fit_result.plot_data if isinstance(fit_result, FitResult)
        else fit_result["plot_data"]
    )
    fit_label = (
        fit_result.model_name or "ODR fit"
        if isinstance(fit_result, FitResult) else "ODR fit"
    )
    ax.plot(*plot_data, "-", label=fit_label, color="crimson")

    x_label = f"${x_data.name}$" + (f" [{x_data.units}]" if x_data.units else "")
    y_label = f"${y_data.name}$" + (f" [{y_data.units}]" if y_data.units else "")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    if title:
        ax.set_title(title)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.7)


def _draw_residuals(
    ax: plt.Axes,
    x_data: LabData,
    res_arr: np.ndarray,
) -> None:
    """Internal helper: draw normalised residuals on *ax*."""
    colors = ["#d62728" if abs(r) > 2 else "#1f77b4" for r in res_arr]
    ax.scatter(x_data.values, res_arr, s=22, c=colors, zorder=5)
    ax.axhline(0,  color="gray",   linewidth=1.0, linestyle="--")
    ax.axhline( 2, color="salmon", linewidth=0.8, linestyle=":",  alpha=0.7)
    ax.axhline(-2, color="salmon", linewidth=0.8, linestyle=":",  alpha=0.7)

    x_label = f"${x_data.name}$" + (f" [{x_data.units}]" if x_data.units else "")
    ax.set_xlabel(x_label)
    ax.set_ylabel(r"$(y - \hat{y})\,/\,\sigma$")
    ax.grid(True, linestyle="--", alpha=0.5)
