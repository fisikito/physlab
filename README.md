# physlab

**Uncertainty propagation, ODR curve fitting, and publication-quality plotting for experimental physics.**

`physlab` is a Python toolkit designed for physics students and researchers who need to analyse experimental data rigorously — without boilerplate. It handles Gaussian error propagation symbolically, fits models with errors in both axes (ODR), detects outliers, and exports results directly to LaTeX for lab reports.

---

## Features

| Feature | Details |
|---|---|
| **LabData** | Pairs values with uncertainties; arithmetic operators propagate errors automatically |
| **`propagate()`** | Symbolic propagation for any formula — pass `LabData` directly, get `LabData` back |
| **`propagate_complex_uncertainty()`** | DataFrame-based symbolic propagation (legacy, still supported) |
| **ODR regression** | Errors in X *and* Y; 10 built-in models; custom models from a string |
| **Model comparison** | AIC / BIC ranking across multiple fits |
| **Outlier detection** | Robust Z-score, IQR, or individual-σ methods |
| **LaTeX export** | Tables for data and fit results, ready to paste into reports |
| **Jupyter-friendly** | Rich HTML display for `LabData` and `FitResult` |
| **Publication plots** | Matplotlib style presets and fit+residuals plots ready for reports |

---

## Installation

```bash
# From the repository root:
pip install .

# Development install (editable):
pip install -e ".[dev]"

# With Jupyter support:
pip install -e ".[notebook]"
```

**Requirements:** Python ≥ 3.9, NumPy, SciPy, SymPy, Pandas, Matplotlib.

---

## Quick start

```python
from physlab import (
    LabData, odr_regression, linear_model,
    plot_fit, set_figure_style, compare_models,
    model_from_string,
)

# 1. Create datasets with uncertainties
x = LabData("x", [1, 2, 3, 4, 5, 6], uncertainty=0.1, units="s")
y = LabData("y", [2.1, 3.9, 6.2, 7.8, 10.1, 12.0],
            uncertainty=[0.2, 0.15, 0.3, 0.2, 0.25, 0.2], units="m")

# 2. Fit a model (errors in both x and y)
result = odr_regression(
    x, y, linear_model, initial_params=[0.0, 2.0],
    model_name="Linear fit", param_names=["a", "b"],
)

# 3. Inspect the results
result.summary()

# 4. Plot with residuals panel
set_figure_style(tex=False)
fig = plot_fit(x, y, result, title="Position vs. time")
fig.savefig("fit.png")
```

---

## Core concepts

### LabData — automatic error propagation

```python
F = LabData("F", [10.0, 12.0, 14.0], uncertainty=0.5, units="N")
m = LabData("m", [2.0, 2.5, 3.0], uncertainty=0.05, units="kg")

# Arithmetic propagates errors automatically (Gaussian quadrature)
a = F / m           # σ_a from σ_F and σ_m
E = 0.5 * m * F     # scalar multiplication

# Power operator
x2 = x ** 2         # σ_{x²} = 2|x|·σ_x

# Arbitrary transformation — supply f and f'
import numpy as np
sin_x = x.apply(np.sin, np.cos, new_name="sin_x")
log_x = x.apply(np.log, lambda v: 1.0 / v, new_name="ln_x")
```

### Load data directly from files or clipboard

```python
# From CSV
x = LabData.from_csv("measurements.csv", value_col="x", uncertainty_col="sigma_x")

# European CSV (semicolon, comma decimal)
x = LabData.from_csv("data.csv", sep=";", decimal=",")

# Paste from spreadsheet — copy two columns, then run:
x = LabData.from_clipboard("x", units="m")

# From a Pandas DataFrame
x = LabData.from_dataframe(df, "position", "sigma_position", units="m")
```

### Symbolic uncertainty propagation

```python
from physlab import propagate, combine_dataframes, propagate_complex_uncertainty

# ── Recommended: propagate() works directly with LabData ──────────────────
F = LabData("F", [10.0, 12.0, 14.0], uncertainty=0.5, units="N")
m = LabData("m", [2.0,  2.5,  3.0],  uncertainty=0.05, units="kg")
v = LabData("v", [3.0,  4.0,  5.0],  uncertainty=0.2,  units="m/s")

a   = propagate(F, m,    formula="F/m",             name="a",   units="m/s²")
E_k = propagate(m, v,    formula="(1/2)*m*v**2",    name="E_k", units="J")
r   = propagate(F, m,    formula="sqrt(F**2+m**2)",  name="r")
phi = propagate(F, m,    formula="atan(m/F)",        name="phi", units="rad")

# ── Also available as an instance method ──────────────────────────────────
T = LabData("T", [1.0, 1.5, 2.0], uncertainty=0.02, units="s")
L = LabData("L", [0.25, 0.56, 1.0], uncertainty=0.005, units="m")

g = L.propagate(T, formula="4*pi**2*L/T**2", name="g", units="m/s²")
# equivalent to:
# g = propagate(L, T, formula="4*pi**2*L/T**2", name="g", units="m/s²")

# ── Legacy: DataFrame-based API (still supported) ─────────────────────────
df = combine_dataframes([F, m])
df = propagate_complex_uncertainty(df, "F/m", "a")
```

### ODR regression with a custom model

```python
# No need to write a Python function — pass a formula string:
model = model_from_string("A * exp(-b * x) + c", param_names=["A", "b", "c"])
result = odr_regression(x, y, model, initial_params=[100.0, 0.5, 0.0],
                         model_name="Damped exponential", param_names=["A", "b", "c"])
result.summary()
result.to_latex()
```

### Model comparison

```python
from physlab import parabolic_model, power_law_model

res_lin  = odr_regression(x, y, linear_model,    [0, 2],    model_name="Linear")
res_par  = odr_regression(x, y, parabolic_model, [0, 2, 0], model_name="Parabolic")
res_pow  = odr_regression(x, y, power_law_model, [1, 1.5],  model_name="Power law")

compare_models([res_lin, res_par, res_pow])
```

Output:
```
────────────────────────────────────────────────────────────────────────
  Model comparison — sorted by AIC
────────────────────────────────────────────────────────────────────────
   model       k (β)   n     χ²     χ²ᵣ   p-value      R       AIC   ΔAIC    BIC   ΔBIC   best
0  Linear          2   6  0.82   0.2050    0.9371  0.99981    4.82   0.00   4.23   0.00  ◀ best
1  Parabolic       3   6  0.81   0.4050    0.8481  0.99982    6.81   2.00   5.93   1.70
2  Power law       2   6  1.24   0.3100    0.8718  0.99969    5.24   0.42   4.65   0.42
────────────────────────────────────────────────────────────────────────
  Rule of thumb for ΔAIC: < 2 → weak evidence, 2–10 → considerable, > 10 → decisive
```

### Outlier detection

```python
# Methods: "zscore" (robust), "iqr", or "sigma" (uses individual uncertainties)
mask    = x.detect_outliers(method="zscore", threshold=3.0)
x_clean = x.drop_outliers()   # returns a new LabData

# Or use the standalone function:
from physlab import detect_outliers
mask = detect_outliers(x, method="iqr", threshold=1.5)
x_clean = LabData("x_clean", x.values[~mask], x.uncertainties[~mask])
```

### LaTeX export

```python
from physlab import dataframe_to_latex, fit_to_latex

# Data table
latex = dataframe_to_latex(df, caption="Measured quantities", label="tab:data")

# Fit parameters table
latex = result.to_latex(param_names=["a_0", "a_1"])
# or
latex = fit_to_latex(result, param_names=["a_0", "a_1"])
```

---

## Built-in models

| Function | Equation |
|---|---|
| `linear_model` | y = β₀ + β₁·x |
| `parabolic_model` | y = β₀ + β₁·x + β₂·x² |
| `power_law_model` | y = β₀ · \|x\|^β₁ |
| `exponential_model` | y = β₀ · exp(β₁·x) |
| `lorentzian_model` | y = A / (1 + ((x−x₀)/γ)²) |
| `lorentzian_model_2` | y = A / ((ω₀²−x²)² + γ²·x²) |
| `logarithmic_model` | y = −10·log₁₀(1 + (β₀·x)²) |
| `arctan_model` | y = arctan(β₀·x) |
| `sqrt_inverse_model` | y = β₀ + β₁·x^(−½) |
| `relativistic_beta_model` | β = sqrt(x²/c²·ε_r − (π/a)²) |

---

## Project structure

```
physlab/
├── physlab/
│   ├── __init__.py     # Public API
│   ├── core.py         # LabData, FitResult, math utilities
│   ├── fitting.py      # odr_regression, model_from_string, compare_models
│   ├── models.py       # Built-in regression models
│   ├── plotting.py     # plot_fit, set_figure_style
│   └── latex.py        # LaTeX export
├── examples/
│   └── examples.ipynb  # Complete walkthrough notebook
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Contributing

Pull requests are welcome. Please run `ruff check .` and `pytest` before submitting.

---

## License

MIT License. See `LICENSE` for details.
