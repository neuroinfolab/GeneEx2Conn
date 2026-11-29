"""Shared horizontal layout of the Ch9 results slide: bar chart (ch9_results_bars.py, panel A) above the subset
reconstructions (ch9_subset_qual.py, panel B). Both figures use the same canvas width W and are saved without
tight cropping, so placed at the same width and left edge on the slide, each reconstruction sits exactly under its
model's bar group (centre(k)); the held-out target sits to the right, under the bar legend.
All values in inches.
"""
X0 = 1.6            # left margin (bar y label / ticks; empty in panel B)
AW = 12.6           # bar axes width
STEP = 1.5          # bar-group spacing in data units
XLIM = (-0.75, 3 * STEP + 0.75)
U = AW / (XLIM[1] - XLIM[0])  # inches per data unit
S = 2.8             # reconstruction panel side (pitch = STEP * U = 3.15)
GA = 1.0            # gap SMT panel -> target
W = X0 + AW + 6.6   # canvas width (bar legend / target + colourbar on the right)


def centre(k):
    """x (inches) of model k's bar-group centre = reconstruction panel centre."""
    return X0 + (k * STEP - XLIM[0]) * U
