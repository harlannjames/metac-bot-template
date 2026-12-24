"""Turns Claude's 11 values into the curve Metaculus wants for a number or date.

forecasting-tools 0.3.8 moves every value inside the first 1% next to a closed edge
out to that 1% mark, and it crashes on some equal values. This draws straight lines
through the values instead, and spreads the outer 5% on each side as the library
does. It ends with the library's own last step, which applies Metaculus's limits on
how little and how much the curve may rise at each point.
"""

import numpy as np

from forecasting_tools import NumericDistribution, Percentile


class PlainCurve(NumericDistribution):
    heights: list[float]

    def get_cdf(self) -> list[Percentile]:
        last = len(self.heights) - 1
        return [
            Percentile(
                value=self._cdf_location_to_nominal_location(i / last),
                percentile=height,
            )
            for i, height in enumerate(self.heights)
        ]


def plain_curve(chances: list[float], values: list[float], question) -> PlainCurve:
    """`values` run from low to high, in seconds for date questions."""
    # Used for its bounds, its scale and its checks only.
    middle = len(values) // 2
    shell = NumericDistribution.from_question(
        [
            Percentile(percentile=0.4, value=values[middle - 1]),
            Percentile(percentile=0.6, value=values[middle + 1]),
        ],
        question,
    )
    low, high = shell.lower_bound, shell.upper_bound
    hair = (high - low) * 1e-6

    # Equal values are common in counts. Move them a hair apart.
    x, y = [values[0]], list(chances)
    for value in values[1:]:
        x.append(max(value, x[-1] + hair))
    declared = [Percentile(percentile=c, value=v) for c, v in zip(y, x)]

    # A closed edge holds everything. Past an open edge goes half of what is left.
    if not question.open_lower_bound:
        x, y = [min(low, x[0] - hair), *x], [0.0, *y]
    elif x[0] > low:
        x, y = [low, *x], [y[0] / 2, *y]
    if not question.open_upper_bound:
        x, y = [*x, max(high, x[-1] + hair)], [*y, 1.0]
    elif x[-1] < high:
        x, y = [*x, high], [*y, (1 + y[-1]) / 2]

    last = shell.cdf_size - 1
    points = [shell._cdf_location_to_nominal_location(i / last) for i in range(last + 1)]
    heights = np.interp(points, x, y)
    if not question.open_lower_bound:
        heights[0] = 0.0
    if not question.open_upper_bound:
        heights[-1] = 1.0

    kept = {name: getattr(shell, name) for name in NumericDistribution.model_fields}
    kept["declared_percentiles"] = declared
    return PlainCurve(**kept, heights=shell._standardize_cdf(heights.tolist()))


def median_curve(curves: list[PlainCurve]) -> PlainCurve:
    """The middle height at every point, which keeps every limit the curves meet."""
    middle = np.median([curve.heights for curve in curves], axis=0).tolist()
    return curves[0].model_copy(update={"heights": middle})
