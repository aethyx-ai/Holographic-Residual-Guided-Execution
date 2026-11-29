"""Independent standard-library Lloyd-Max check for symmetric Gaussian codebooks.

Uses composite Simpson quadrature on [-10, 10] and the centroid/threshold
fixed-point equations. This is a numerical check under a standard-normal
assumption, not evidence about real model residual distributions.
"""
from __future__ import annotations

import math


def simpson(function, start: float, stop: float, intervals: int = 200_000) -> float:
    if intervals <= 0 or intervals % 2:
        raise ValueError("Simpson interval count must be positive and even")
    h = (stop - start) / intervals
    result = function(start) + function(stop)
    result += 4.0 * sum(function(start + (2 * i - 1) * h)
                         for i in range(1, intervals // 2 + 1))
    result += 2.0 * sum(function(start + 2 * i * h)
                         for i in range(1, intervals // 2))
    return result * h / 3.0


def fit_four_level_standard_normal(tolerance: float = 1e-14,
                                  intervals: int = 200_000) -> tuple[float, float, float, float]:
    """Return inner level, outer level, positive threshold and total MSE."""
    pdf = lambda x: math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)
    threshold = 1.0
    for _ in range(1000):
        mass_inner = simpson(pdf, 0.0, threshold, intervals)
        first_inner = simpson(lambda x: x * pdf(x), 0.0, threshold, intervals)
        mass_outer = simpson(pdf, threshold, 10.0, intervals)
        first_outer = simpson(lambda x: x * pdf(x), threshold, 10.0, intervals)
        inner = first_inner / mass_inner
        outer = first_outer / mass_outer
        updated = (inner + outer) / 2.0
        if abs(updated - threshold) < tolerance:
            threshold = updated
            break
        threshold = updated
    else:
        raise ArithmeticError("Lloyd-Max iteration failed to converge")

    # Assign by the optimal decision boundaries -t, 0, t.
    levels = (-outer, -inner, inner, outer)
    bounds = (-10.0, -threshold, 0.0, threshold, 10.0)
    distortion = 0.0
    for lo, hi, level in zip(bounds[:-1], bounds[1:], levels):
        distortion += simpson(lambda x: (x - level) ** 2 * pdf(x), lo, hi)
    return inner, outer, threshold, distortion


def main() -> None:
    inner, outer, threshold, mse = fit_four_level_standard_normal()
    alpha = (inner + outer) / 2.0
    gamma = (outer - inner) / (outer + inner)
    one_bit_level = math.sqrt(2.0 / math.pi)
    print(f"L1={inner:.9f} sigma; L2={outer:.9f} sigma")
    print(f"threshold={threshold:.9f} sigma; MSE={mse:.9f} sigma^2")
    print(f"alpha={alpha:.9f} sigma; gamma={gamma:.9f}")
    print(f"one-bit level={one_bit_level:.9f} sigma; ratio_to_alpha={one_bit_level / alpha:.9f}")


if __name__ == "__main__":
    main()
