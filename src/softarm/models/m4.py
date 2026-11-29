"""M4: M3's second-order mechanics times one slow pole-zero pair, identified on make_sim (four segments).

    tau p_s' = -p_s + G_s u_s                                         (actuator, s = 1..4, no dead time)
    nu = P^T p,  nu_x = p_1 - p_3,  nu_y = p_2 - p_4                   (channel pressure)
    q_i(s) / nu_i(s) = K_i w_i^2 / (s^2 + 2 zeta_i w_i s + w_i^2) * (s/z_l + 1) / (s/p_l + 1)

The lead-lag splits into a direct and a lagged path, (s/z_l + 1)/(s/p_l + 1) = p_l/z_l +
((z_l - p_l)/z_l) p_l/(s + p_l); the lagged path is the slow-mode state lambda:

    lambda_i' = -p_l lambda_i + p_l nu_i
    q_i'' = -w_i^2 q_i - 2 zeta_i w_i q_i' + w_i^2 K_i [ (p_l/z_l) nu_i + ((z_l - p_l)/z_l) lambda_i ]

State X = (q_x, q_y, v_x, v_y, lambda_x, lambda_y, p_1..p_4) in R^10, input u = the four segment
commands (deviations), output q (mm). At steady state lambda = nu, so q = K nu: the static map is
diag(K) P^T. lambda is not measured; a controller carries it from the model (lambda_step).

Parameters: docs/figures/excitation_levels/pooled_model_make_sim.json ("proposed", per axis), fitted to
the frequency response of the multisine grid of softarm.experiments.excitation_levels. The actuator
(tau = 0.600 s, G = 1) is the one of notebooks/Soft_robotic_arm_MPC_M2sim.ipynb and _M3sim.ipynb.
"""

import json
from pathlib import Path

import numpy as np

from softarm.constants import DT, FIG
from softarm.models.base import LinearModel

M4_JSON = FIG / "excitation_levels" / "pooled_model_make_sim.json"
P = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], float)      # nu = P^T p


class M4(LinearModel):
    name = "M4"
    label = "M4 (M3 mechanics x slow pole-zero, make_sim)"
    inputs = "segments4"              # the four make_sim segment commands S1-S4 (deviations)
    outputs = ("x", "y")
    delay_steps = 0

    def __init__(self, K, wn, zeta, zero, pole, tau_s: float = 0.600, gain=(1.0, 1.0, 1.0, 1.0)):
        self.K, self.wn, self.zeta = (np.asarray(v, float) for v in (K, wn, zeta))
        self.zero, self.pole = np.asarray(zero, float), np.asarray(pole, float)
        self.tau_s, self.gain = float(tau_s), np.asarray(gain, float)

    @classmethod
    def load(cls, path: Path = M4_JSON) -> "M4":
        pr = {ax: v["proposed"] for ax, v in json.loads(Path(path).read_text())["pooled"].items()}
        return cls(*([pr[a][k] for a in "xy"] for k in ("K", "wn", "zeta", "zero", "pole")))

    def continuous(self):
        w, z, K, zl, pl = self.wn, self.zeta, self.K, self.zero, self.pole
        O2, I2 = np.zeros((2, 2)), np.eye(2)
        c = w**2 * K * (zl - pl) / zl                    # lagged path into v'
        d = w**2 * K * pl / zl                           # direct path into v'
        Ac = np.block([
            [O2, I2, O2, np.zeros((2, 4))],
            [-np.diag(w**2), -np.diag(2 * z * w), np.diag(c), np.diag(d) @ P.T],
            [O2, O2, -np.diag(pl), np.diag(pl) @ P.T],
            [np.zeros((4, 6)), -np.eye(4) / self.tau_s]])
        Bc = np.vstack([np.zeros((6, 4)), np.diag(self.gain) / self.tau_s])
        return Ac, Bc, np.hstack([I2, np.zeros((2, 8))])

    def static_map(self) -> np.ndarray:
        """Tip (mm) per psi of steady segment pressure: diag(K) P^T."""
        return np.diag(self.K) @ P.T

    def lambda_step(self, lam: np.ndarray, p_psi: np.ndarray) -> np.ndarray:
        """Advance the slow-mode state one control step (ZOH) from the measured segment pressures."""
        a = np.exp(-self.pole * DT)
        return a * lam + (1 - a) * (P.T @ p_psi)

    def state(self, q_mm: np.ndarray, v_mm_s: np.ndarray, lam: np.ndarray, p_psi: np.ndarray) -> np.ndarray:
        return np.concatenate([q_mm, v_mm_s, lam, p_psi])

    def params(self) -> dict:
        return dict(K=self.K.tolist(), wn=self.wn.tolist(), zeta=self.zeta.tolist(), zero=self.zero.tolist(),
                    pole=self.pole.tolist(), tau_s=self.tau_s, gain=self.gain.tolist())
