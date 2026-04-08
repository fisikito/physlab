"""
physlab.models
==============
Built-in regression model functions compatible with :func:`~physlab.fitting.odr_regression`.

Every model follows the ``f(beta, x)`` signature required by ``scipy.odr``.

Quick reference
---------------
+------------------------+----------------------------------------------+
| Function               | Equation                                     |
+========================+==============================================+
| linear_model           | y = β₀ + β₁·x                               |
+------------------------+----------------------------------------------+
| parabolic_model        | y = β₀ + β₁·x + β₂·x²                      |
+------------------------+----------------------------------------------+
| power_law_model        | y = β₀ · |x|^β₁                             |
+------------------------+----------------------------------------------+
| exponential_model      | y = β₀ · exp(β₁·x)                          |
+------------------------+----------------------------------------------+
| lorentzian_model       | y = A / (1 + ((x-x₀)/γ)²)                   |
+------------------------+----------------------------------------------+
| lorentzian_model_2     | y = A / ((ω₀²-x²)² + γ²·x²)                |
+------------------------+----------------------------------------------+
| logarithmic_model      | y = -10·log₁₀(1 + (β₀·x)²)                 |
+------------------------+----------------------------------------------+
| arctan_model           | y = arctan(β₀·x)                             |
+------------------------+----------------------------------------------+
| sqrt_inverse_model     | y = β₀ + β₁·x^(-½)                          |
+------------------------+----------------------------------------------+
| relativistic_beta_model| β = sqrt(x²/c²·β₀ - (π/a)²)               |
+------------------------+----------------------------------------------+
"""

from __future__ import annotations

from typing import Union

import numpy as np

#: Type alias for model inputs.
_Numeric = Union[float, np.ndarray]


def linear_model(beta: list, x: _Numeric) -> _Numeric:
    """
    Straight line: ``y = β₀ + β₁·x``.

    Parameters
    ----------
    beta : [intercept, slope]

    Examples
    --------
    >>> result = odr_regression(x, y, linear_model, initial_params=[0.0, 1.0])
    """
    return beta[0] + beta[1] * x


def parabolic_model(beta: list, x: _Numeric) -> _Numeric:
    """
    Second-degree polynomial: ``y = β₀ + β₁·x + β₂·x²``.

    Parameters
    ----------
    beta : [constant, linear, quadratic]
    """
    return beta[0] + beta[1] * x + beta[2] * x**2


def power_law_model(beta: list, x: _Numeric) -> _Numeric:
    """
    Power law: ``y = A · |x|^n``.

    Parameters
    ----------
    beta : [A, n]

    Notes
    -----
    Uses ``|x|`` to avoid issues with negative x values and non-integer exponents.
    """
    return beta[0] * np.abs(x) ** beta[1]


def exponential_model(beta: list, x: _Numeric) -> _Numeric:
    """
    Exponential decay / growth: ``y = A · exp(b·x)``.

    Parameters
    ----------
    beta : [A, b]

    Examples
    --------
    >>> # Radioactive decay:
    >>> model = exponential_model
    >>> result = odr_regression(t, N, model, initial_params=[N0, -lambda_])
    """
    return beta[0] * np.exp(beta[1] * x)


def lorentzian_model(beta: list, x: _Numeric) -> _Numeric:
    """
    Standard Lorentzian (Cauchy) peak: ``y = A / (1 + ((x - x₀) / γ)²)``.

    Parameters
    ----------
    beta : [A, x0, gamma]
        - A     : peak amplitude
        - x0    : peak centre
        - gamma : half-width at half-maximum (HWHM)
    """
    return beta[0] / (1 + ((x - beta[1]) / beta[2])**2)


def lorentzian_model_2(beta: list, x: _Numeric) -> _Numeric:
    """
    Second-order Lorentzian (driven harmonic oscillator):
    ``y = A / ((ω₀² - x²)² + γ²·x²)``.

    Parameters
    ----------
    beta : [A, omega0, gamma]
        - A      : amplitude factor
        - omega0 : resonance frequency
        - gamma  : damping coefficient
    """
    return beta[0] / ((beta[1]**2 - x**2)**2 + beta[2]**2 * x**2)


def logarithmic_model(beta: list, x: _Numeric) -> _Numeric:
    """
    First-order Butterworth filter response:
    ``y = -10 · log₁₀(1 + (β₀·x)²)``.

    Parameters
    ----------
    beta : [f_c]  (f_c = cut-off frequency)
    """
    return -10 * np.log10(1 + (beta[0] * x)**2)


def arctan_model(beta: list, x: _Numeric) -> _Numeric:
    """
    Arc-tangent phase response: ``y = arctan(β₀·x)``.

    Parameters
    ----------
    beta : [k]
    """
    return np.arctan(beta[0] * x)


def sqrt_inverse_model(beta: list, x: _Numeric) -> _Numeric:
    """
    Inverse square-root: ``y = β₀ + β₁ · x^(-½)``.

    Parameters
    ----------
    beta : [offset, scale]
    """
    return beta[0] + beta[1] * x**(-0.5)


def relativistic_beta_model(beta: list, x: _Numeric) -> _Numeric:
    """
    Relativistic dispersion relation for a rectangular waveguide:
    ``β = sqrt(x²/c² · β₀ - (π/a)²)``

    Parameters
    ----------
    beta : [epsilon_r]
        - epsilon_r : relative permittivity
    x    : frequency [Hz]

    Notes
    -----
    Hard-coded for the standard WR-90 waveguide (a = 22.86 mm).
    Replace the constant if using a different waveguide.
    """
    c = 299_792_458.0          # speed of light [m/s]
    a = 22.86e-3               # WR-90 broad dimension [m]
    return np.sqrt(x**2 / c**2 * beta[0] - (np.pi / a)**2)
