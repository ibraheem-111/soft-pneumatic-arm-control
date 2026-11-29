"""Run softarm.experiments.excitation_levels: multisines at several biases and amplitudes, and slow
nested triangles, on make_sim and make_calibrated_sim (all commands within 0-9 psi).

Writes docs/figures/excitation_levels/ (excitation_levels.json, triangles.npz, frf_by_bias_<plant>.png,
triangle_loops.png) and prints the per-run fits.

Usage:
    uv run python scripts/excitation_levels.py [--workers 8]
"""

import matplotlib

matplotlib.use("Agg")

from softarm.experiments.excitation_levels import main  # noqa: E402

if __name__ == "__main__":
    main()
