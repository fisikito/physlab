"""
physlab
=======
A Python toolkit for experimental physics data analysis.

Provides uncertainty propagation, ODR curve fitting, outlier detection,
and publication-quality plotting — designed for use in lab reports and
Jupyter notebooks.

Quick start
-----------
>>> from physlab import LabData, odr_regression, linear_model
>>> x = LabData("x", [1, 2, 3, 4], uncertainty=0.1, units="s")
>>> y = LabData("y", [2.1, 4.0, 5.9, 8.2], uncertainty=[0.2, 0.2, 0.3, 0.2], units="m")
>>> result = odr_regression(x, y, linear_model, initial_params=[0.0, 2.0])
>>> result.summary()
"""

from physlab.core import (
    LabData,
    FitResult,
    weighted_mean,
    residuals,
    round_uncertainty,
    round_uncertainty_vec,
    detect_outliers,
    combine_dataframes,
    propagate,
    propagate_complex_uncertainty,
)
from physlab.fitting import (
    odr_regression,
    model_from_string,
    compare_models,
)
from physlab.models import (
    linear_model,
    parabolic_model,
    power_law_model,
    exponential_model,
    lorentzian_model,
    lorentzian_model_2,
    logarithmic_model,
    arctan_model,
    sqrt_inverse_model,
    relativistic_beta_model,
)
from physlab.plotting import (
    plot_fit,
    set_figure_style,
)
from physlab.latex import (
    dataframe_to_latex,
    fit_to_latex,
)

__version__ = "1.0.0"
__author__  = "physlab contributors"
__all__ = [
    # Core data class
    "LabData",
    "FitResult",
    # Math utilities
    "weighted_mean",
    "residuals",
    "round_uncertainty",
    "round_uncertainty_vec",
    "detect_outliers",
    # DataFrame helpers
    "combine_dataframes",
    "propagate",
    "propagate_complex_uncertainty",
    # Fitting
    "odr_regression",
    "model_from_string",
    "compare_models",
    # Models
    "linear_model",
    "parabolic_model",
    "power_law_model",
    "exponential_model",
    "lorentzian_model",
    "lorentzian_model_2",
    "logarithmic_model",
    "arctan_model",
    "sqrt_inverse_model",
    "relativistic_beta_model",
    # Plotting
    "plot_fit",
    "set_figure_style",
    # LaTeX export
    "dataframe_to_latex",
    "fit_to_latex",
]
