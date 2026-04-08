"""
physlab.core
============
Core data structures and mathematical utilities.

Classes
-------
LabData   : Experimental dataset with uncertainty propagation.
FitResult : Rich container for ODR regression results.

Functions
---------
weighted_mean              : Weighted mean and its uncertainty.
residuals                  : Normalised or simple residuals.
round_uncertainty          : Round value/uncertainty by significant figures.
detect_outliers            : Flag outliers via Z-score, IQR or sigma distance.
combine_dataframes         : Merge multiple LabData into one DataFrame.
propagate_complex_uncertainty : Symbolic uncertainty propagation via SymPy.
"""

from __future__ import annotations

import io
import math
import textwrap
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import sympy as sp


# ---------------------------------------------------------------------------
# Math utilities
# ---------------------------------------------------------------------------

def round_uncertainty(value: float, uncertainty: float) -> Tuple[float, float]:
    """
    Round a value and its uncertainty using significant-figure rules.

    Rules applied to the leading digit of the uncertainty:
    - 1       → keep 2 significant digits
    - 2       → keep 1 or 2 depending on the second digit
    - 3 – 9  → keep 1 significant digit

    Parameters
    ----------
    value       : Measured value.
    uncertainty : Associated uncertainty (must be > 0).

    Returns
    -------
    (rounded_value, rounded_uncertainty)

    Examples
    --------
    >>> round_uncertainty(9.81234, 0.0456)
    (9.81, 0.046)
    >>> round_uncertainty(1.2345e-3, 1.4e-4)
    (0.00123, 0.00014)
    """
    if uncertainty <= 0:
        return value, uncertainty

    exp          = math.floor(math.log10(uncertainty))
    digits       = f"{uncertainty:.100f}".replace(".", "").lstrip("0")
    first_digit  = int(digits[0])
    second_digit = int(digits[1]) if len(digits) > 1 else 0

    if first_digit == 1:
        decimals = -exp + 1
    elif first_digit == 2:
        decimals = -exp + 1 if second_digit < 5 else -exp
    else:
        decimals = -exp

    return round(value, decimals), round(uncertainty, decimals)


#: Vectorised version of :func:`round_uncertainty` for NumPy arrays.
round_uncertainty_vec = np.vectorize(round_uncertainty)


def weighted_mean(
    values: np.ndarray,
    uncertainties: np.ndarray,
) -> Tuple[float, float]:
    """
    Compute the inverse-variance weighted mean and its uncertainty.

    Parameters
    ----------
    values        : Array of measurements.
    uncertainties : Array of individual uncertainties (all must be > 0).

    Returns
    -------
    (mean, sigma_mean)

    Raises
    ------
    ValueError : If any uncertainty is ≤ 0.

    Examples
    --------
    >>> weighted_mean([9.81, 9.79, 9.83], [0.05, 0.02, 0.10])
    (9.791..., 0.018...)
    """
    values        = np.asarray(values, dtype=float)
    uncertainties = np.asarray(uncertainties, dtype=float)

    if np.any(uncertainties <= 0):
        raise ValueError(
            "All uncertainties must be strictly positive for weighted mean."
        )

    weights    = 1.0 / uncertainties**2
    mean       = np.sum(weights * values) / np.sum(weights)
    sigma_mean = 1.0 / np.sqrt(np.sum(weights))
    return float(mean), float(sigma_mean)


def residuals(
    y_data: np.ndarray,
    y_fit: np.ndarray,
    y_uncertainties: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute normalised (pull) or simple residuals.

    Parameters
    ----------
    y_data          : Measured values.
    y_fit           : Model-predicted values.
    y_uncertainties : Per-point uncertainties. If provided, residuals are
                      normalised: (y_data - y_fit) / sigma.

    Returns
    -------
    Array of residuals.

    Examples
    --------
    >>> residuals([2.1, 4.0], [2.0, 4.0], [0.2, 0.2])
    array([0.5, 0. ])
    """
    diff = np.asarray(y_data, dtype=float) - np.asarray(y_fit, dtype=float)
    if y_uncertainties is not None:
        sigma = np.asarray(y_uncertainties, dtype=float)
        return diff / np.where(sigma == 0, 1e-10, sigma)
    return diff


# ---------------------------------------------------------------------------
# Outlier detection
# ---------------------------------------------------------------------------

def detect_outliers(
    data: Union["LabData", np.ndarray],
    method: str = "zscore",
    threshold: float = 3.0,
    verbose: bool = True,
) -> np.ndarray:
    """
    Detect outliers and return a boolean mask (True = outlier).

    Parameters
    ----------
    data      : :class:`LabData` or plain array of values.
    method    : Detection strategy:

                ``"zscore"``
                    Robust Z-score using median and MAD.
                    Flags |z| > threshold.

                ``"iqr"``
                    Inter-quartile range rule.
                    Flags values outside [Q1 - k·IQR, Q3 + k·IQR].

                ``"sigma"``
                    Uses individual uncertainties (*LabData only*).
                    Flags |value - median| > threshold · sigma_i.

    threshold : Cut-off value (z-score, IQR factor, or number of sigmas).
    verbose   : Print a human-readable report.

    Returns
    -------
    mask : ``np.ndarray`` of bool, True where the point is an outlier.

    Examples
    --------
    >>> x = LabData("x", [1, 2, 100, 3, 4], uncertainty=0.5)
    >>> mask = detect_outliers(x)
    >>> x_clean = LabData("x_clean", x.values[~mask], x.uncertainties[~mask])

    >>> # One-liner shortcut:
    >>> x_clean = x.drop_outliers()
    """
    from scipy.stats import median_abs_deviation

    is_labdata = isinstance(data, LabData)
    values     = np.asarray(data.values if is_labdata else data, dtype=float)

    if method == "zscore":
        med    = np.median(values)
        mad    = median_abs_deviation(values, scale="normal") or values.std() or 1e-10
        scores = np.abs((values - med) / mad)
        mask   = scores > threshold
        label  = "Robust Z-score"

    elif method == "iqr":
        q1, q3 = np.percentile(values, [25, 75])
        iqr    = q3 - q1
        lo, hi = q1 - threshold * iqr, q3 + threshold * iqr
        mask   = (values < lo) | (values > hi)
        scores = np.where(
            values < lo, (lo - values) / (iqr or 1),
            np.where(values > hi, (values - hi) / (iqr or 1), 0.0),
        )
        label = "IQR"

    elif method == "sigma":
        if not is_labdata:
            raise ValueError("method='sigma' requires a LabData instance.")
        med    = np.median(values)
        dist   = np.abs(values - med)
        denom  = np.where(data.uncertainties == 0, 1e-10, data.uncertainties)
        scores = dist / denom
        mask   = scores > threshold
        label  = "σ-distance"

    else:
        raise ValueError(
            f"Unknown method '{method}'. Choose 'zscore', 'iqr', or 'sigma'."
        )

    if verbose:
        n_out = int(mask.sum())
        print(f"Outlier detection  |  method: {method}  |  threshold: {threshold}")
        print("─" * 55)
        if n_out == 0:
            print("  No outliers found.")
        else:
            print(f"  {n_out} outlier{'s' if n_out > 1 else ''} detected:")
            for i in np.where(mask)[0]:
                print(f"    index {i:>3}:  value = {values[i]:.6g}"
                      f"  |  {label} = {scores[i]:.3f}")
        print("─" * 55)
        print(f"  Kept: {int((~mask).sum())} / {len(values)} points")

    return mask


# ---------------------------------------------------------------------------
# LabData
# ---------------------------------------------------------------------------

class LabData:
    """
    An experimental dataset pairing measured values with their uncertainties.

    Supports direct arithmetic (``+``, ``-``, ``*``, ``/``, ``**``) with
    automatic Gaussian error propagation, generic transformations via
    :meth:`apply`, and loading from CSV, clipboard, or DataFrame.

    Parameters
    ----------
    name          : Identifier for the quantity (e.g. ``"x"``, ``"T"``).
    values        : Measured values.
    uncertainty   : Uncertainty — a single scalar (constant for all points)
                    or an array of the same length as *values*.
    units         : Optional unit string used in plot labels and LaTeX export.

    Examples
    --------
    >>> x = LabData("x", [1, 2, 3, 4], uncertainty=0.1, units="m")
    >>> y = LabData("y", [2, 4, 6, 8], uncertainty=[0.2, 0.2, 0.3, 0.2])
    >>> z = x + y           # uncertainty propagated automatically
    >>> t = x ** 2          # (sigma_t = 2|x| sigma_x)
    >>> s = x.apply(np.sin, np.cos, new_name="sin_x")
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(
        self,
        name: str,
        values: Union[Sequence, np.ndarray],
        uncertainty: Union[Sequence, np.ndarray, float],
        units: str = "",
    ) -> None:
        self.name   = name
        self.units  = units
        self.values = np.asarray(values, dtype=float)

        unc = np.asarray(uncertainty, dtype=float).ravel()
        if unc.size == 1:
            self.uncertainties = np.full_like(self.values, unc[0])
        elif unc.size == self.values.size:
            self.uncertainties = unc
        else:
            raise ValueError(
                f"LabData '{name}': 'values' has {self.values.size} elements "
                f"but 'uncertainty' has {unc.size}."
            )

        if np.any(self.uncertainties < 0):
            raise ValueError(
                f"LabData '{name}': uncertainties must be non-negative."
            )

    # ------------------------------------------------------------------
    # Alternative constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_dataframe(
        cls,
        df: pd.DataFrame,
        value_col: str,
        uncertainty_col: str,
        name: Optional[str] = None,
        units: str = "",
    ) -> "LabData":
        """
        Build a :class:`LabData` from a Pandas :class:`~pandas.DataFrame`.

        Parameters
        ----------
        df              : Source DataFrame.
        value_col       : Column name for values.
        uncertainty_col : Column name for uncertainties.
        name            : Dataset name (defaults to *value_col*).
        units           : Unit string.

        Examples
        --------
        >>> df = pd.read_csv("measurements.csv")
        >>> x = LabData.from_dataframe(df, "position", "sigma_position", units="m")
        """
        for col in (value_col, uncertainty_col):
            if col not in df.columns:
                raise KeyError(f"Column '{col}' not found in DataFrame.")
        return cls(
            name or value_col,
            df[value_col].to_numpy(),
            df[uncertainty_col].to_numpy(),
            units=units,
        )

    @classmethod
    def from_csv(
        cls,
        filepath: str,
        value_col: Union[str, int] = 0,
        uncertainty_col: Union[str, int] = 1,
        name: Optional[str] = None,
        units: str = "",
        **csv_kwargs,
    ) -> "LabData":
        """
        Build a :class:`LabData` by reading a CSV file directly.

        Parameters
        ----------
        filepath        : Path to the CSV file.
        value_col       : Column name or integer index for values (default: 0).
        uncertainty_col : Column name or integer index for uncertainties (default: 1).
        name            : Dataset name.
        units           : Unit string.
        **csv_kwargs    : Forwarded to :func:`pandas.read_csv`
                          (e.g. ``sep=";"``, ``decimal=","``).

        Examples
        --------
        >>> x = LabData.from_csv("data.csv", value_col="x", uncertainty_col="sigma_x")
        >>> # European CSV (semicolon separator, comma decimal):
        >>> x = LabData.from_csv("data.csv", sep=";", decimal=",")
        >>> # File without header:
        >>> x = LabData.from_csv("data.csv", value_col=0, uncertainty_col=1, header=None)
        """
        df   = pd.read_csv(filepath, **csv_kwargs)
        cols = df.columns.tolist()
        vc   = cols[value_col]       if isinstance(value_col, int)       else value_col
        uc   = cols[uncertainty_col] if isinstance(uncertainty_col, int) else uncertainty_col
        _name = name or (vc if isinstance(vc, str) else f"col_{vc}")
        return cls.from_dataframe(df, vc, uc, name=_name, units=units)

    @classmethod
    def from_clipboard(
        cls,
        name: str,
        value_col: Union[str, int] = 0,
        uncertainty_col: Union[str, int] = 1,
        units: str = "",
        sep: str = r"\s+",
        decimal: str = ".",
    ) -> "LabData":
        """
        Build a :class:`LabData` from data copied to the clipboard.

        Designed for pasting columns directly from a spreadsheet
        (LibreOffice Calc, Excel, Google Sheets) into a notebook cell.

        Parameters
        ----------
        name            : Dataset name.
        value_col       : Column index or name for values.
        uncertainty_col : Column index or name for uncertainties.
        units           : Unit string.
        sep             : Column separator regex (default: any whitespace/tab).
        decimal         : Decimal character (``"."`` or ``","``).

        Examples
        --------
        >>> # 1. Select two columns in your spreadsheet and copy them.
        >>> # 2. Run:
        >>> x = LabData.from_clipboard("x", units="m")
        """
        try:
            text = pd.io.clipboard.clipboard_get()
        except Exception as exc:
            raise RuntimeError(
                "Could not read the clipboard. Make sure data is copied."
            ) from exc

        if decimal == ",":
            text = text.replace(",", ".").replace(";", "\t")

        df = pd.read_csv(io.StringIO(text), sep=sep, engine="python", header="infer")
        # Re-read without header if the first row appears to be numeric
        try:
            float(df.columns[0])
            df = pd.read_csv(io.StringIO(text), sep=sep, engine="python", header=None)
        except (ValueError, IndexError):
            pass

        cols = df.columns.tolist()
        vc   = cols[value_col]       if isinstance(value_col, int)       else value_col
        uc   = cols[uncertainty_col] if isinstance(uncertainty_col, int) else uncertainty_col
        return cls(name, df[vc].to_numpy(), df[uc].to_numpy(), units=units)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def mean(self) -> float:
        """Arithmetic mean of the values."""
        return float(np.mean(self.values))

    @property
    def std(self) -> float:
        """Sample standard deviation of the values (ddof=1)."""
        return float(np.std(self.values, ddof=1))

    @property
    def weighted_mean(self) -> Tuple[float, float]:
        """Inverse-variance weighted mean and its uncertainty."""
        return weighted_mean(self.values, self.uncertainties)

    @property
    def relative_uncertainties(self) -> np.ndarray:
        """Relative uncertainties σ/|value|. Returns NaN where value is zero."""
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                self.values == 0, np.nan,
                self.uncertainties / np.abs(self.values),
            )

    def __len__(self) -> int:
        return len(self.values)

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        unit_str = f" [{self.units}]" if self.units else ""
        n        = len(self)
        col_w    = 14
        sep      = "─" * (col_w * 3 + 7)
        MAX_ROWS = 10

        lines = [
            f"LabData '{self.name}'{unit_str}  (n={n})",
            sep,
            f"  {'#':>4}  {'value':>{col_w}}  {'± uncertainty':>{col_w}}  {'rel. [%]':>{col_w}}",
            sep,
        ]
        for i in range(min(n, MAX_ROWS)):
            v, u = self.values[i], self.uncertainties[i]
            rel  = f"{100 * u / abs(v):.2f}" if v != 0 else "—"
            lines.append(f"  {i:>4}  {v:>{col_w}.6g}  {u:>{col_w}.4g}  {rel:>{col_w}}")
        if n > MAX_ROWS:
            lines.append(f"  ... ({n - MAX_ROWS} more rows)")
        lines.append(sep)

        try:
            wm, ws = self.weighted_mean
            lines.append(
                f"  mean={self.mean:.4g}  std={self.std:.3g}"
                f"  weighted_mean={wm:.4g}±{ws:.3g}"
                f"  min={self.values.min():.4g}  max={self.values.max():.4g}"
            )
        except Exception:
            lines.append(f"  mean={self.mean:.4g}  std={self.std:.3g}")

        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Rich HTML table for Jupyter notebooks."""
        unit_str = f" [{self.units}]" if self.units else ""
        n        = len(self)
        MAX_ROWS = 12

        try:
            wm, ws = self.weighted_mean
            stats_extra = (
                f"<td><b>Weighted mean</b> {wm:.4g} ± {ws:.3g}</td>"
                f"<td><b>Std</b> {self.std:.3g}</td>"
            )
        except Exception:
            stats_extra = f"<td><b>Std</b> {self.std:.3g}</td>"

        rows_html = ""
        for i in range(min(n, MAX_ROWS)):
            v, u  = self.values[i], self.uncertainties[i]
            rel   = f"{100 * u / abs(v):.2f}%" if v != 0 else "—"
            rel_v = u / abs(v) if v != 0 else 0.0
            bg    = (
                "#e6f9f0" if rel_v < 0.05 else
                "#fff8e6" if rel_v < 0.15 else
                "#fdecea"
            )
            rows_html += (
                f"<tr style='background:{bg}'>"
                f"<td style='color:#888;text-align:right'>{i}</td>"
                f"<td style='text-align:right'>{v:.6g}</td>"
                f"<td style='text-align:right;color:#555'>{u:.4g}</td>"
                f"<td style='text-align:right;color:#888'>{rel}</td>"
                "</tr>"
            )
        if n > MAX_ROWS:
            rows_html += (
                f"<tr><td colspan='4' style='text-align:center;color:#aaa;"
                f"font-style:italic'>… {n - MAX_ROWS} more rows …</td></tr>"
            )

        return f"""
        <div style='font-family:monospace;font-size:13px;display:inline-block;
                    border:1px solid #ddd;border-radius:6px;overflow:hidden;margin:4px'>
          <div style='background:#1a1a2e;color:#00e5a0;padding:6px 14px;font-weight:bold'>
            LabData &nbsp;<em style='color:#aaa'>'{self.name}'</em>{unit_str}
            &nbsp;<span style='color:#666;font-weight:normal;font-size:11px'>n={n}</span>
          </div>
          <table style='border-collapse:collapse;width:100%'>
            <thead>
              <tr style='background:#f5f5f5;border-bottom:2px solid #ddd'>
                <th style='padding:5px 12px;color:#888;font-weight:normal'>#</th>
                <th style='padding:5px 12px;text-align:right'>value</th>
                <th style='padding:5px 12px;text-align:right;color:#555'>± σ</th>
                <th style='padding:5px 12px;text-align:right;color:#888'>σ/|v| [%]</th>
              </tr>
            </thead>
            <tbody>{rows_html}</tbody>
          </table>
          <div style='background:#f9f9f9;padding:5px 14px;font-size:11px;
                      color:#555;border-top:1px solid #eee'>
            <table style='border:none'><tr>
              <td><b>n</b> {n}</td>
              <td style='padding-left:16px'><b>Mean</b> {self.mean:.4g}</td>
              {stats_extra}
              <td style='padding-left:16px'><b>Min</b> {self.values.min():.4g}</td>
              <td style='padding-left:16px'><b>Max</b> {self.values.max():.4g}</td>
            </tr></table>
          </div>
        </div>
        """

    # ------------------------------------------------------------------
    # Conversion
    # ------------------------------------------------------------------

    def to_dataframe(self) -> pd.DataFrame:
        """Return values and uncertainties as a :class:`~pandas.DataFrame`."""
        return pd.DataFrame({
            self.name:               self.values,
            f"sigma_{self.name}":    self.uncertainties,
        })

    def summary(self) -> pd.Series:
        """Return a concise statistical summary as a :class:`~pandas.Series`."""
        return pd.Series(
            {
                "n":                len(self),
                "mean":             self.mean,
                "std":              self.std,
                "min":              float(self.values.min()),
                "max":              float(self.values.max()),
                "mean_uncertainty": float(self.uncertainties.mean()),
            },
            name=self.name,
        )

    # ------------------------------------------------------------------
    # Outlier handling
    # ------------------------------------------------------------------

    def detect_outliers(
        self,
        method: str = "zscore",
        threshold: float = 3.0,
        verbose: bool = True,
    ) -> np.ndarray:
        """
        Detect outliers. Convenience wrapper around :func:`detect_outliers`.

        Returns a boolean mask (True = outlier).
        """
        return detect_outliers(
            self, method=method, threshold=threshold, verbose=verbose
        )

    def drop_outliers(
        self,
        method: str = "zscore",
        threshold: float = 3.0,
        verbose: bool = True,
    ) -> "LabData":
        """
        Return a new :class:`LabData` with outliers removed.

        Examples
        --------
        >>> x_clean = x.drop_outliers()
        >>> x_clean = x.drop_outliers(method="iqr", threshold=2.0)
        """
        mask = self.detect_outliers(method=method, threshold=threshold, verbose=verbose)
        return LabData(
            f"{self.name}_clean",
            self.values[~mask],
            self.uncertainties[~mask],
            units=self.units,
        )

    # ------------------------------------------------------------------
    # Symbolic propagation (instance method shortcut)
    # ------------------------------------------------------------------

    def propagate(
        self,
        *others: "LabData",
        formula: str,
        name: str,
        units: str = "",
    ) -> "LabData":
        """
        Convenience wrapper around :func:`propagate` called on this dataset.

        Equivalent to ``propagate(self, *others, formula=..., name=...)``.
        Useful for chaining or when one of the datasets is the "primary" one.

        Parameters
        ----------
        *others : additional :class:`LabData` objects referenced in *formula*.
        formula : SymPy expression string (variable names must match dataset names).
        name    : Name of the resulting :class:`LabData`.
        units   : Unit string for the result.

        Examples
        --------
        >>> a   = F.propagate(m, formula="F/m", name="a", units="m/s²")
        >>> E_k = m.propagate(v, formula="(1/2)*m*v**2", name="E_k", units="J")
        >>> g   = L.propagate(T, formula="4*pi**2*L/T**2", name="g", units="m/s²")
        """
        return propagate(self, *others, formula=formula, name=name, units=units)

    # ------------------------------------------------------------------
    # Generic transformation
    # ------------------------------------------------------------------

    def apply(
        self,
        func: Callable,
        dfunc: Callable,
        new_name: str,
        units: str = "",
    ) -> "LabData":
        """
        Apply a transformation f(x) with automatic error propagation.

        The uncertainty of the result is σ_f = |f'(x)| · σ_x.

        Parameters
        ----------
        func      : ``f(values)``        → transformed values.
        dfunc     : ``|df/dx|(values)``  → propagation factor (absolute derivative).
        new_name  : Name of the resulting :class:`LabData`.
        units     : Units of the result.

        Examples
        --------
        >>> sin_t = t.apply(np.sin, np.cos, new_name="sin_t", units="")
        >>> log_x = x.apply(np.log, lambda v: 1.0 / v, new_name="ln_x")
        """
        new_vals = func(self.values)
        new_unc  = np.abs(dfunc(self.values)) * self.uncertainties
        return LabData(new_name, new_vals, new_unc, units=units)

    # ------------------------------------------------------------------
    # Arithmetic operators  (Gaussian error propagation)
    # ------------------------------------------------------------------

    @staticmethod
    def _relative_uncertainty(values: np.ndarray, uncertainties: np.ndarray) -> np.ndarray:
        """σ / |value|, avoiding division by zero."""
        return uncertainties / np.where(values == 0, 1e-10, np.abs(values))

    def _make_result(self, other, values, uncertainties, op: str) -> "LabData":
        other_name = other.name if isinstance(other, LabData) else str(other)
        return LabData(f"({self.name}{op}{other_name})", values, uncertainties)

    def __add__(self, other: Union["LabData", float]) -> "LabData":
        if isinstance(other, LabData):
            return self._make_result(
                other,
                self.values + other.values,
                np.hypot(self.uncertainties, other.uncertainties),
                "+",
            )
        if isinstance(other, (int, float)):
            return LabData(f"({self.name}+{other})", self.values + other,
                           self.uncertainties.copy())
        return NotImplemented

    def __radd__(self, other: float) -> "LabData":
        return self.__add__(other)

    def __sub__(self, other: Union["LabData", float]) -> "LabData":
        if isinstance(other, LabData):
            return self._make_result(
                other,
                self.values - other.values,
                np.hypot(self.uncertainties, other.uncertainties),
                "-",
            )
        if isinstance(other, (int, float)):
            return LabData(f"({self.name}-{other})", self.values - other,
                           self.uncertainties.copy())
        return NotImplemented

    def __rsub__(self, other: float) -> "LabData":
        if isinstance(other, (int, float)):
            return LabData(f"({other}-{self.name})", other - self.values,
                           self.uncertainties.copy())
        return NotImplemented

    def __mul__(self, other: Union["LabData", float]) -> "LabData":
        if isinstance(other, LabData):
            new_val = self.values * other.values
            rel     = np.hypot(
                self._relative_uncertainty(self.values, self.uncertainties),
                self._relative_uncertainty(other.values, other.uncertainties),
            )
            return self._make_result(other, new_val, np.abs(new_val) * rel, "*")
        if isinstance(other, (int, float)):
            return LabData(f"({self.name}*{other})", self.values * other,
                           self.uncertainties * abs(other))
        return NotImplemented

    def __rmul__(self, other: float) -> "LabData":
        return self.__mul__(other)

    def __truediv__(self, other: Union["LabData", float]) -> "LabData":
        if isinstance(other, LabData):
            new_val = self.values / other.values
            rel     = np.hypot(
                self._relative_uncertainty(self.values, self.uncertainties),
                self._relative_uncertainty(other.values, other.uncertainties),
            )
            return self._make_result(other, new_val, np.abs(new_val) * rel, "/")
        if isinstance(other, (int, float)):
            return LabData(f"({self.name}/{other})", self.values / other,
                           self.uncertainties / abs(other))
        return NotImplemented

    def __rtruediv__(self, other: float) -> "LabData":
        if isinstance(other, (int, float)):
            new_val = other / self.values
            rel     = self._relative_uncertainty(self.values, self.uncertainties)
            return LabData(f"({other}/{self.name})", new_val, np.abs(new_val) * rel)
        return NotImplemented

    def __pow__(self, exponent: float) -> "LabData":
        """x**n with propagation: σ_{x^n} = |n| · |x|^(n-1) · σ_x."""
        new_val = self.values**exponent
        new_unc = (np.abs(exponent) * np.abs(self.values)**(exponent - 1)
                   * self.uncertainties)
        return LabData(f"({self.name}**{exponent})", new_val, new_unc)

    def __neg__(self) -> "LabData":
        return LabData(f"-{self.name}", -self.values, self.uncertainties.copy())

    def __abs__(self) -> "LabData":
        return LabData(f"|{self.name}|", np.abs(self.values),
                       self.uncertainties.copy())


# ---------------------------------------------------------------------------
# FitResult
# ---------------------------------------------------------------------------

class FitResult:
    """
    Container for the output of :func:`~physlab.fitting.odr_regression`.

    Provides human-readable summaries, DataFrame conversion, and LaTeX export.
    Maintains backwards-compatible dict-like access (``result["beta"]``).

    Attributes
    ----------
    beta         : Fitted parameters (rounded by significant figures).
    err          : Parameter uncertainties (rounded).
    R            : Pearson correlation coefficient.
    chi2         : Chi-squared statistic.
    reduced_chi2 : Reduced chi-squared (χ²/dof).
    p_value      : p-value of the χ² goodness-of-fit test.
    dof          : Degrees of freedom.
    plot_data    : ``(x_array, y_array)`` of the fitted curve for plotting.
    residuals    : Normalised residuals array.
    model_name   : Descriptive name of the model.
    param_names  : Names of the parameters.
    x_data       : Original X :class:`LabData`.
    y_data       : Original Y :class:`LabData`.
    """

    def __init__(
        self,
        raw: dict,
        model_name: str = "",
        param_names: Optional[List[str]] = None,
        x_data: Optional[LabData] = None,
        y_data: Optional[LabData] = None,
    ) -> None:
        self.beta         = raw["beta"]
        self.err          = raw["err_total"]
        self.R            = raw["R_correlation"]
        self.chi2         = raw["chi2"]
        self.reduced_chi2 = raw["reduced_chi2"]
        self.p_value      = raw["p_value"]
        self.dof          = raw["dof"]
        self.plot_data    = raw["plot_data"]
        self.residuals    = raw["residuals"]
        self.model_name   = model_name
        self.param_names  = param_names or [f"beta_{i}" for i in range(len(self.beta))]
        self.x_data       = x_data
        self.y_data       = y_data
        self._raw         = raw  # kept for dict-like backwards compatibility

    # dict-like access for backwards compatibility
    def __getitem__(self, key: str):
        return self._raw[key]

    def __repr__(self) -> str:
        return self.summary(return_str=True)

    def _repr_html_(self) -> str:
        chi2_color = (
            "#2ecc71" if 0.5 < self.reduced_chi2 < 2 else
            "#f39c12" if self.reduced_chi2 < 3 else "#e74c3c"
        )
        p_color = (
            "#2ecc71" if self.p_value > 0.05 else
            "#f39c12" if self.p_value > 0.01 else "#e74c3c"
        )
        r_color = "#2ecc71" if abs(self.R) > 0.99 else "#f39c12"

        param_rows = "".join(
            f"<tr>"
            f"<td style='padding:4px 12px;color:#555'><em>{self.param_names[i]}</em></td>"
            f"<td style='padding:4px 12px;text-align:right;font-weight:bold'>{self.beta[i]:.6g}</td>"
            f"<td style='padding:4px 12px;text-align:right;color:#888'>± {self.err[i]:.4g}</td>"
            f"</tr>"
            for i in range(len(self.beta))
        )
        title = self.model_name or "ODR Fit"
        return f"""
        <div style='font-family:monospace;font-size:13px;display:inline-block;
                    border:1px solid #ddd;border-radius:6px;overflow:hidden;margin:4px'>
          <div style='background:#1a1a2e;color:#00e5a0;padding:6px 14px;font-weight:bold'>
            FitResult — <em style='color:#aaa'>{title}</em>
          </div>
          <table style='border-collapse:collapse'>
            <tr style='background:#f5f5f5;border-bottom:2px solid #ddd'>
              <th style='padding:5px 12px;font-weight:normal;color:#888'>Parameter</th>
              <th style='padding:5px 12px;font-weight:normal'>Value</th>
              <th style='padding:5px 12px;font-weight:normal;color:#888'>Uncertainty</th>
            </tr>
            {param_rows}
          </table>
          <div style='background:#f9f9f9;padding:6px 14px;font-size:11px;border-top:1px solid #eee'>
            <span><b>R</b> <span style='color:{r_color}'>{self.R:.5f}</span></span> &nbsp;|&nbsp;
            <span><b>χ²</b> {self.chi2:.4g}</span> &nbsp;|&nbsp;
            <span><b>χ²ᵣ</b> <span style='color:{chi2_color}'>{self.reduced_chi2:.4f}</span></span> &nbsp;|&nbsp;
            <span><b>p</b> <span style='color:{p_color}'>{self.p_value:.4f}</span></span> &nbsp;|&nbsp;
            <span><b>dof</b> {self.dof}</span>
          </div>
        </div>
        """

    def summary(self, return_str: bool = False) -> Optional[str]:
        """
        Print (or return) a formatted summary of the fit results.

        Parameters
        ----------
        return_str : If True, return the text instead of printing.

        Examples
        --------
        >>> result = odr_regression(x, y, linear_model, [0, 1])
        >>> result.summary()
        """
        title = self.model_name or "ODR"
        w     = 54
        chi2_mark = "✓" if 0.5 < self.reduced_chi2 < 2 else ("△" if self.reduced_chi2 < 3 else "✗")
        p_mark    = "✓" if self.p_value > 0.05 else ("△" if self.p_value > 0.01 else "✗")
        r_mark    = "✓" if abs(self.R) > 0.99 else ("△" if abs(self.R) > 0.95 else "✗")

        lines = [
            f"╔{'═'*w}╗",
            f"║  Fit results — {title:<{w-17}}║",
            f"╠{'═'*w}╣",
            f"║  {'Parameter':<16}{'Value':>14}  {'± Uncertainty':>14}  ║",
            f"╠{'─'*w}╣",
        ]
        for i, (b, e) in enumerate(zip(self.beta, self.err)):
            name = self.param_names[i] if i < len(self.param_names) else f"beta_{i}"
            lines.append(f"║  {name:<16}{b:>14.6g}  {e:>14.4g}  ║")

        lines += [
            f"╠{'═'*w}╣",
            f"║  {'Statistic':<20}{'Value':>16}  {'':>12}  ║",
            f"╠{'─'*w}╣",
            f"║  {'R (correlation)':<20}{self.R:>16.5f}  {r_mark:>12}  ║",
            f"║  {'χ²':<20}{self.chi2:>16.4g}  {'':>12}  ║",
            f"║  {'χ²ᵣ (reduced)':<20}{self.reduced_chi2:>16.4f}  {chi2_mark:>12}  ║",
            f"║  {'p-value':<20}{self.p_value:>16.4f}  {p_mark:>12}  ║",
            f"║  {'Degrees of freedom':<20}{self.dof:>16}  {'':>12}  ║",
            f"╠{'═'*w}╣",
            f"║  Legend: ✓ good  △ acceptable  ✗ problematic{' '*(w-46)}║",
            f"╚{'═'*w}╝",
        ]
        text = "\n".join(lines)
        if return_str:
            return text
        print(text)
        return None

    def to_dataframe(self) -> pd.DataFrame:
        """Return parameters and uncertainties as a :class:`~pandas.DataFrame`."""
        return pd.DataFrame({
            "parameter":   self.param_names[: len(self.beta)],
            "value":       self.beta,
            "uncertainty": self.err,
        })

    def to_latex(
        self,
        param_names: Optional[List[str]] = None,
        label: str = "tab:fit",
    ) -> str:
        """
        Generate a LaTeX table with fit parameters and goodness-of-fit statistics.

        Parameters
        ----------
        param_names : LaTeX names for the parameters
                      (e.g. ``["a_0", r"\\omega", "A"]``).
                      Defaults to ``self.param_names``.
        label       : Value for ``\\label{}``.

        Returns
        -------
        LaTeX source string (also printed to stdout).
        """
        names = param_names or self.param_names
        title = self.model_name or "ODR Fit"
        rows  = "\n".join(
            f"  ${names[i] if i < len(names) else 'beta_' + str(i)}$ "
            f"& ${self.beta[i]:.6g}$ & ${self.err[i]:.4g}$ \\\\"
            for i in range(len(self.beta))
        )
        latex = textwrap.dedent(f"""\
        \\begin{{table}}[htbp]
        \\centering
        \\caption{{ODR fit results --- {title}}}
        \\label{{{label}}}
        \\begin{{tabular}}{{lcc}}
        \\hline
        Parameter & Value & Uncertainty \\\\
        \\hline
        {rows}
        \\hline
          $\\chi^2$ & \\multicolumn{{2}}{{c}}{{${self.chi2:.6g}$}} \\\\
          $\\chi^2_{{\\nu}}$ & \\multicolumn{{2}}{{c}}{{${self.reduced_chi2:.4f}$}} \\\\
          $p$-value & \\multicolumn{{2}}{{c}}{{${self.p_value:.4f}$}} \\\\
          $R$ & \\multicolumn{{2}}{{c}}{{${self.R:.5f}$}} \\\\
        \\hline
        \\end{{tabular}}
        \\end{{table}}""")
        print(latex)
        return latex


# ---------------------------------------------------------------------------
# DataFrame helpers
# ---------------------------------------------------------------------------

def combine_dataframes(datasets: List[LabData]) -> pd.DataFrame:
    """
    Concatenate a list of :class:`LabData` objects into a single DataFrame.

    Each dataset contributes two columns: ``<name>`` and ``sigma_<name>``.

    Examples
    --------
    >>> df = combine_dataframes([F, m, v])
    """
    return pd.concat([ds.to_dataframe() for ds in datasets], axis=1)


@lru_cache(maxsize=64)
def _build_propagation_lambdas(formula: str):
    """
    Compile (and LRU-cache) SymPy lambdas for uncertainty propagation.

    The compilation cost (SymPy parsing + lambdify) is paid only once
    per unique formula string; subsequent calls are O(1) cache lookups.

    Returns
    -------
    (lambda_f, lambda_sigma, variable_names)
    """
    expr   = sp.sympify(formula)
    v_syms = sorted(expr.free_symbols, key=str)
    d_syms = [sp.Symbol(f"sigma_{s}") for s in v_syms]
    prop   = sp.sqrt(
        sum((sp.diff(expr, v) * ds)**2 for v, ds in zip(v_syms, d_syms))
    )
    lf  = sp.lambdify(v_syms, expr, modules="numpy")
    ldf = sp.lambdify(v_syms + d_syms, prop, modules="numpy")
    return lf, ldf, [str(s) for s in v_syms]


def propagate_complex_uncertainty(
    dataframe: pd.DataFrame,
    formula: str,
    result_name: str,
) -> pd.DataFrame:
    """
    Symbolic uncertainty propagation for arbitrary non-linear formulas.

    For simple operations (``+``, ``-``, ``*``, ``/``), prefer the
    arithmetic operators of :class:`LabData` directly — they are faster
    and do not require a DataFrame.

    .. note::
        Consider using :func:`propagate` instead — it accepts
        :class:`LabData` objects directly and returns a :class:`LabData`,
        without needing to build a DataFrame first.

    Parameters
    ----------
    dataframe   : DataFrame with columns ``<var>`` and ``sigma_<var>``
                  for every variable in the formula.
    formula     : SymPy-compatible expression string, e.g.
                  ``"F/m"``, ``"(1/2)*m*v**2"``, ``"sqrt(a**2 + b**2)"``.
    result_name : Name of the output column.

    Returns
    -------
    Original DataFrame extended with ``result_name`` and
    ``sigma_<result_name>`` columns.

    Examples
    --------
    >>> df = combine_dataframes([F, m])
    >>> df = propagate_complex_uncertainty(df, "F/m", "a")

    >>> df = combine_dataframes([m, v])
    >>> df = propagate_complex_uncertainty(df, "(1/2)*m*v**2", "E_k")
    """
    lf, ldf, var_names = _build_propagation_lambdas(formula)

    missing = [v for v in var_names if v not in dataframe.columns]
    if missing:
        raise KeyError(f"Columns not found in DataFrame: {missing}")

    vals  = [dataframe[v].to_numpy() for v in var_names]
    uncs  = [dataframe[f"sigma_{v}"].to_numpy() for v in var_names]
    fv_r, fu_r = round_uncertainty_vec(lf(*vals), ldf(*vals, *uncs))

    return pd.concat(
        [dataframe,
         pd.DataFrame({result_name: fv_r, f"sigma_{result_name}": fu_r})],
        axis=1,
    )


def propagate(
    *datasets: "LabData",
    formula: str,
    name: str,
    units: str = "",
) -> "LabData":
    """
    Symbolic uncertainty propagation that works directly with
    :class:`LabData` objects and returns a :class:`LabData`.

    This is the preferred high-level interface.  Each variable name in
    *formula* must match the :attr:`~LabData.name` attribute of one of
    the supplied datasets.  SymPy computes all partial derivatives
    automatically; the compiled lambdas are LRU-cached so the symbolic
    work is only done once per unique formula.

    For simple operations (``+``, ``-``, ``*``, ``/``, ``**``), the
    arithmetic operators on :class:`LabData` are even faster and require
    no formula string.

    Parameters
    ----------
    *datasets : :class:`LabData`
        Any number of input datasets.  Their :attr:`~LabData.name`
        attributes must match the variable names used in *formula*.
    formula   : SymPy-compatible expression string.  Supported syntax:
                ``**``, ``sqrt()``, ``exp()``, ``log()``, ``sin()``,
                ``cos()``, ``tan()``, ``abs()``, ``pi``, ``E``.
    name      : Name of the resulting :class:`LabData`.
    units     : Optional unit string for the result.

    Returns
    -------
    :class:`LabData`
        Dataset whose values are ``f(...)`` and whose uncertainties are
        the Gaussian-propagated combined uncertainty.

    Raises
    ------
    KeyError
        If a variable in *formula* does not match any dataset name.
    ValueError
        If the datasets do not all have the same length.

    Examples
    --------
    Basic usage — pass the datasets, the formula, and the result name:

    >>> F = LabData("F", [10, 12, 14], uncertainty=0.5, units="N")
    >>> m = LabData("m", [2.0, 2.5, 3.0], uncertainty=0.05, units="kg")
    >>> a = propagate(F, m, formula="F/m", name="a", units="m/s²")
    >>> a.values
    array([5. , 4.8, 4.667])

    More complex formulas:

    >>> E_k = propagate(m, v, formula="(1/2)*m*v**2", name="E_k", units="J")
    >>> g   = propagate(T, L, formula="4*pi**2*L/T**2", name="g", units="m/s²")
    >>> r   = propagate(a, b, formula="sqrt(a**2 + b**2)", name="r")
    >>> phi = propagate(a, b, formula="atan(b/a)", name="phi", units="rad")

    It also works as an instance method on any of the datasets:

    >>> a = F.propagate(m, formula="F/m", name="a")
    """
    # Build a name → LabData lookup
    ds_map: Dict[str, "LabData"] = {ds.name: ds for ds in datasets}

    lf, ldf, var_names = _build_propagation_lambdas(formula)

    # Validate: every formula variable must correspond to a dataset
    missing = [v for v in var_names if v not in ds_map]
    if missing:
        raise KeyError(
            f"propagate(): no dataset found for variable(s) {missing}. "
            f"Available names: {list(ds_map.keys())}."
        )

    # Validate: all datasets must have the same length
    lengths = {v: len(ds_map[v]) for v in var_names}
    if len(set(lengths.values())) > 1:
        raise ValueError(
            f"propagate(): datasets have different lengths: {lengths}."
        )

    vals = [ds_map[v].values       for v in var_names]
    uncs = [ds_map[v].uncertainties for v in var_names]

    fv_r, fu_r = round_uncertainty_vec(lf(*vals), ldf(*vals, *uncs))

    return LabData(name, fv_r, fu_r, units=units)
