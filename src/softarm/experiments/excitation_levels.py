"""Excitation at several amplitudes and bias pressures, and slow nested triangles, on both simulators.

Question: is one linear model (M2 or M3 structure) enough across the operating range, or do gain, lag
or mode change with the bias pressure or the excitation amplitude, and is there hysteresis?

Inputs act on the two planar channels around a common bias b (psi), every command kept in 0-9 psi:
    make_sim             u = b + (dx, dy, -dx, -dy)           (S1/S3 pair for x, S2/S4 pair for y)
    make_calibrated_sim  u = b + (dy, -dx, -dy)  on S2-S4     (S1 is sealed, so x is driven by S3 alone)
Channel inputs and outputs are measured, never commanded or privileged:
    nu_x = p_S1 - p_S3, nu_y = p_S2 - p_S4 (segment pressure sensors, above their value at the start),
    y = tip position above its value at the start (mm).

1. Multisine grid. Biases B_GRID x peak amplitudes A_GRID, with A <= min(b, 9 - b). One random-phase
   multisine per channel with period 100 s (f0 = 0.01 Hz), log-thinned lines up to 2 Hz; x uses lines
   k = 1 (mod 4) and y uses k = 3 (mod 4) (interleaved, so one run separates the channels), and the even
   lines are left empty to measure even-order distortion. Three periods; the first is discarded.
   Per run: the actuator (tau, gain, dead time, per segment, command -> measured pressure), the
   frequency response nu -> y at the excited lines, a first-order (M2 form) and a second-order (M3 form)
   tip model per axis fitted by least squares on the last two periods, and the output power at the
   non-excited lines relative to the excited ones (nonlinear distortion, dB).
2. Nested triangles. At b = 4.5 psi, triangles of peak 4.5, 3.0 and 1.5 psi on one channel at a time,
   one cycle each, at periods 100 s, 20 s and 5 s (0.01, 0.05, 0.2 Hz). The loop of tip against measured
   channel pressure at 0.01 Hz shows quasi-static hysteresis; the reference model (the M2-form fit at
   b = 4.5, A = 1.5) is run on the same measured pressure, so the loop it produces is the part the
   linear dynamics already explain.

3. Pooled make_sim model (compare): the frequency response of the whole multisine grid is fitted with
   M3's second-order mechanics times one slow pole-zero pair,
       tip_i / nu_i = K wn^2 / (s^2 + 2 zeta wn s + wn^2) * (s/z + 1) / (s/p + 1),
   because the response droops about 5 % between DC and the resonance, which neither a first- nor a
   second-order model can follow. It is validated with first/second-order fits on the same data and the
   submitted M2sim / M3sim mechanics on the nested triangles, which none of the models was fitted on.

Runner: scripts/excitation_levels.py.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from softarm import plotting as P
from softarm.constants import DT, FIG, HZ, LIMIT_PSI

B_GRID = (2.5, 4.5, 6.5)
A_GRID = (0.5, 1.5, 2.5)
PERIOD_S, N_PERIODS, F_MAX, F0 = 100.0, 3, 2.0, 0.01
SETTLE_S = 15.0
TRI_PERIODS_S = (100.0, 20.0, 5.0)
TRI_AMPS = (4.5, 3.0, 1.5)
TRI_BIAS = 4.5
PLANTS = ("make_sim", "make_calibrated_sim")
REF_B, REF_A = 4.5, 1.5
OUT = FIG / "excitation_levels"


# ------------------------------------------------------------------ signals

def lines(residue: int, n_keep: int = 32) -> np.ndarray:
    """Harmonics k = residue (mod 4) up to F_MAX, thinned to about n_keep log-spaced lines."""
    k = np.arange(residue, int(F_MAX / F0) + 1, 4)
    pick = np.unique(np.round(np.geomspace(1, len(k), n_keep)).astype(int) - 1)
    return k[pick]


def multisine(k: np.ndarray, seed: int) -> np.ndarray:
    """One period (PERIOD_S at HZ) of a unit-peak random-phase multisine on harmonics k."""
    n = int(round(PERIOD_S * HZ))
    t = np.arange(n) * DT
    ph = np.random.default_rng(seed).uniform(0, 2 * np.pi, len(k))
    x = np.sin(2 * np.pi * F0 * np.outer(t, k) + ph).sum(1)
    return x / np.abs(x).max()


KX, KY = lines(1), lines(3)


def commands(plant: str, b: float, dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
    if plant == "make_sim":
        u = np.column_stack([b + dx, b + dy, b - dx, b - dy])
    else:
        u = np.column_stack([b + dy, b - dx, b - dy])
    assert u.min() >= -1e-9 and u.max() <= LIMIT_PSI + 1e-9, (plant, b, u.min(), u.max())
    return np.clip(u, 0.0, LIMIT_PSI)


def multisine_run(plant: str, b: float, a: float) -> np.ndarray:
    assert a <= min(b, LIMIT_PSI - b) + 1e-9
    dx = np.tile(a * multisine(KX, seed=11), N_PERIODS)
    dy = np.tile(a * multisine(KY, seed=12), N_PERIODS)
    return commands(plant, b, dx, dy)


def triangle_wave(period: float, amp: float) -> np.ndarray:
    """One cycle 0 -> +amp -> -amp -> 0, slope 4 amp / period."""
    t = np.arange(int(round(period * HZ))) * DT / period
    return amp * np.where(t < 0.25, 4 * t, np.where(t < 0.75, 2 - 4 * t, 4 * t - 4))


def triangle_run(plant: str, channel: str) -> tuple[np.ndarray, list]:
    segs, marks = [], []
    for per in TRI_PERIODS_S:
        for amp in TRI_AMPS:
            w = triangle_wave(per, amp)
            marks.append(dict(period_s=per, amp=amp, start=sum(len(s) for s in segs), n=len(w)))
            segs.append(w)
    d = np.concatenate(segs)
    z = np.zeros_like(d)
    return commands(plant, TRI_BIAS, d if channel == "x" else z, d if channel == "y" else z), marks


# ------------------------------------------------------------------ simulation

def simulate(plant: str, u: np.ndarray, seed: int = 0) -> dict:
    """Hold the bias for SETTLE_S, then apply u. Returns command, measured segment pressures (4,),
    tip (mm), all relative to the end of the settle, at the control rate."""
    from soft_robotic_arm import make_calibrated_sim, make_sim
    sim = (make_sim if plant == "make_sim" else make_calibrated_sim)(control_hz=HZ, seed=seed)
    obs = sim.reset()
    for _ in range(int(SETTLE_S * HZ)):
        obs = sim.step(u[0])
    p0 = np.asarray(obs["segment_pressures"], float).copy()
    y0 = 1000.0 * np.asarray(obs["tip_pos"], float)
    P_, Y = np.empty((len(u), 4)), np.empty((len(u), 3))
    for k, c in enumerate(u):
        obs = sim.step(c)
        P_[k] = np.asarray(obs["segment_pressures"], float) - p0
        Y[k] = 1000.0 * np.asarray(obs["tip_pos"], float) - y0
    sim.close()
    return dict(u=u, p=P_, y=Y)


def channels(p: np.ndarray) -> np.ndarray:
    return np.column_stack([p[:, 0] - p[:, 2], p[:, 1] - p[:, 3]])


# ------------------------------------------------------------------ identification

def fit_actuator(u: np.ndarray, p: np.ndarray, max_delay: int = 80) -> list:
    """Per commanded segment: p[k+1] = phi p[k] + (1 - phi) G du[k - N], N by grid search."""
    out = []
    cols = range(4) if u.shape[1] == 4 else (1, 2, 3)
    for j, s in enumerate(cols):
        du = u[:, j] - u[0, j]
        best = None
        for n in range(0, max_delay + 1, 2):
            ud = np.concatenate([np.zeros(n), du])[: len(du)]
            A = np.column_stack([p[:-1, s], ud[:-1]])
            th, res, *_ = np.linalg.lstsq(A, p[1:, s], rcond=None)
            r = float(np.sum((A @ th - p[1:, s]) ** 2))
            if best is None or r < best[0]:
                best = (r, n, th)
        _, n, (phi, c) = best
        out.append(dict(segment=f"S{s + 1}", tau_s=float(-DT / np.log(phi)), gain=float(c / (1 - phi)),
                        dead_time_s=n * DT))
    return out


def fit_first(nu: np.ndarray, y: np.ndarray) -> dict:
    """y[k+1] = phi y[k] + (1 - phi) h nu[k]  ->  a = -ln(phi)/dt, static gain h (mm/psi)."""
    A = np.column_stack([y[:-1], nu[:-1]])
    (phi, c), *_ = np.linalg.lstsq(A, y[1:], rcond=None)
    return dict(a=float(-np.log(phi) / DT), gain=float(c / (1 - phi)))


def fit_second(nu: np.ndarray, y: np.ndarray) -> dict:
    """y[k+2] = a1 y[k+1] + a2 y[k] + b nu[k+1]  ->  wn, zeta, static gain."""
    A = np.column_stack([y[1:-1], y[:-2], nu[1:-1]])
    (a1, a2, b), *_ = np.linalg.lstsq(A, y[2:], rcond=None)
    poles = np.log(np.roots([1, -a1, -a2]).astype(complex)) / DT
    wn = float(np.sqrt(np.prod(np.abs(poles))))
    return dict(wn=wn, zeta=float(-poles.real.sum() / (2 * wn)), gain=float(b / (1 - a1 - a2)),
                a1=float(a1), a2=float(a2), b=float(b))


def run_first(par: dict, nu: np.ndarray) -> np.ndarray:
    phi = np.exp(-par["a"] * DT)
    y = np.zeros(len(nu))
    for k in range(len(nu) - 1):
        y[k + 1] = phi * y[k] + (1 - phi) * par["gain"] * nu[k]
    return y


def run_second(par: dict, nu: np.ndarray) -> np.ndarray:
    a1, a2, b = par["a1"], par["a2"], par["b"]
    y = np.zeros(len(nu))
    for k in range(len(nu) - 2):
        y[k + 2] = a1 * y[k + 1] + a2 * y[k] + b * nu[k + 1]
    return y


def spectrum(x: np.ndarray) -> np.ndarray:
    """Average over the last N_PERIODS-1 periods, then FFT of one period (harmonic k at index k)."""
    n = int(round(PERIOD_S * HZ))
    seg = x[n:n * N_PERIODS].reshape(N_PERIODS - 1, n, *x.shape[1:]).mean(0)
    return np.fft.rfft(seg, axis=0) / n


def analyse_multisine(plant: str, b: float, a: float) -> dict:
    u = multisine_run(plant, b, a)
    r = simulate(plant, u)
    nu, y = channels(r["p"]), r["y"]
    n = int(round(PERIOD_S * HZ))
    keep = slice(n, None)
    out = dict(plant=plant, bias=b, amp=a, actuator=fit_actuator(u, r["p"]), axes={})
    Nu, Yf = spectrum(nu), spectrum(y)
    excited = set(KX) | set(KY)
    kmax = int(F_MAX / F0)
    for i, ax in enumerate("xy"):
        kk = KX if ax == "x" else KY
        frf = Yf[kk, i] / Nu[kk, i]
        others = [k for k in range(1, kmax + 1) if k not in excited]
        even = [k for k in others if k % 2 == 0]
        p_exc = np.mean(np.abs(Yf[kk, i]) ** 2)
        dist = lambda ks: float(10 * np.log10(np.mean(np.abs(Yf[ks, i]) ** 2) / p_exc))  # noqa: E731
        f1, f2 = fit_first(nu[keep, i], y[keep, i]), fit_second(nu[keep, i], y[keep, i])
        out["axes"][ax] = dict(first=f1, second=f2, frf_f=(kk * F0).tolist(), frf_mag=np.abs(frf).tolist(),
                               frf_phase_deg=np.degrees(np.unwrap(np.angle(frf))).tolist(),
                               distortion_db_nonexcited=dist(others), distortion_db_even=dist(even),
                               nu_rms=float(np.std(nu[keep, i])), y_rms=float(np.std(y[keep, i])))
    out["_series"] = dict(nu=nu[keep].tolist(), y=y[keep, :2].tolist())
    return out


def analyse_triangles(plant: str, channel: str) -> dict:
    u, marks = triangle_run(plant, channel)
    r = simulate(plant, u)
    i = 0 if channel == "x" else 1
    return dict(plant=plant, channel=channel, marks=marks, nu=channels(r["p"])[:, i].tolist(),
                y=r["y"][:, i].tolist())


def loop_width(nu: np.ndarray, y: np.ndarray, n_bins: int = 40) -> float:
    """Largest gap between the rising and falling branches at the same channel pressure (mm)."""
    rising = np.gradient(nu) > 0
    edges = np.linspace(nu.min(), nu.max(), n_bins + 1)
    gaps = []
    for lo, hi in zip(edges[1:-2], edges[2:-1]):
        m = (nu >= lo) & (nu < hi)
        up, dn = y[m & rising], y[m & ~rising]
        if len(up) and len(dn):
            gaps.append(abs(up.mean() - dn.mean()))
    return float(max(gaps)) if gaps else float("nan")


# ------------------------------------------------------------------ runner

def _ms(job):
    return analyse_multisine(*job)


def _tri(job):
    return analyse_triangles(*job)


def main() -> None:
    ap = argparse.ArgumentParser(description="Multisines at several biases and amplitudes, and slow triangles.")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(pl, b, a) for pl in PLANTS for b in B_GRID for a in A_GRID if a <= min(b, LIMIT_PSI - b)]
    tjobs = [(pl, ch) for pl in PLANTS for ch in "xy"]
    with ProcessPoolExecutor(args.workers) as ex:
        ms = list(ex.map(_ms, jobs))
        tri = list(ex.map(_tri, tjobs))
    series = {f"{r['plant']}|{r['bias']}|{r['amp']}": r.pop("_series") for r in ms}

    # reference model per plant and axis: the fit at REF_B, REF_A; score every run with it and with its own fit
    ref = {pl: next(r for r in ms if r["plant"] == pl and r["bias"] == REF_B and r["amp"] == REF_A) for pl in PLANTS}
    for r in ms:
        s = series[f"{r['plant']}|{r['bias']}|{r['amp']}"]
        nu, y = np.array(s["nu"]), np.array(s["y"])
        for i, ax in enumerate("xy"):
            A = r["axes"][ax]
            R = ref[r["plant"]]["axes"][ax]
            rm = lambda yh: float(np.sqrt(np.mean((yh - y[:, i]) ** 2)))  # noqa: E731
            A["free_run_rmse_mm"] = dict(own_first=rm(run_first(A["first"], nu[:, i])),
                                         own_second=rm(run_second(A["second"], nu[:, i])),
                                         ref_first=rm(run_first(R["first"], nu[:, i])),
                                         ref_second=rm(run_second(R["second"], nu[:, i])))
    for t in tri:
        R = ref[t["plant"]]["axes"][t["channel"]]
        nu, y = np.array(t["nu"]), np.array(t["y"])
        yh = run_second(R["second"], nu)
        t["loops"] = []
        for m in t["marks"]:
            sl = slice(m["start"], m["start"] + m["n"])
            t["loops"].append(dict(period_s=m["period_s"], amp=m["amp"], width_mm=loop_width(nu[sl], y[sl]),
                                   model_width_mm=loop_width(nu[sl], yh[sl]),
                                   range_mm=float(np.ptp(y[sl]))))
    (OUT / "excitation_levels.json").write_text(json.dumps(dict(
        description=__doc__.splitlines()[0], biases=B_GRID, amps=A_GRID, period_s=PERIOD_S, f0=F0, f_max=F_MAX,
        lines_x=KX.tolist(), lines_y=KY.tolist(), triangle_periods_s=TRI_PERIODS_S, triangle_amps=TRI_AMPS,
        reference=dict(bias=REF_B, amp=REF_A), multisine=ms,
        triangles=[{k: v for k, v in t.items() if k not in ("nu", "y")} for t in tri]), indent=1))
    np.savez_compressed(OUT / "triangles.npz", **{f"{t['plant']}_{t['channel']}_{k}": np.array(t[k])
                                                   for t in tri for k in ("nu", "y")})
    figures(ms, tri)
    summary(ms, tri)
    compare(args.workers)


def summary(ms: list, tri: list) -> None:
    for pl in PLANTS:
        print(f"\n== {pl}")
        print(f"{'bias':>5}{'amp':>5} | {'axis':>4} {'gain1':>7}{'a':>7} | {'gain2':>7}{'wn':>7}{'zeta':>6} |"
              f"{'dist dB':>8} | rmse own1/own2/ref1/ref2 (mm) | tau / G / T")
        for r in (r for r in ms if r["plant"] == pl):
            act = r["actuator"]
            for ax in "xy":
                A = r["axes"][ax]
                f = A["free_run_rmse_mm"]
                print(f"{r['bias']:>5}{r['amp']:>5} | {ax:>4} {A['first']['gain']:>7.3f}{A['first']['a']:>7.2f} | "
                      f"{A['second']['gain']:>7.3f}{A['second']['wn']:>7.2f}{A['second']['zeta']:>6.2f} |"
                      f"{A['distortion_db_nonexcited']:>8.1f} | {f['own_first']:.3f}/{f['own_second']:.3f}/"
                      f"{f['ref_first']:.3f}/{f['ref_second']:.3f} | "
                      + " ".join(f"{s['tau_s']:.2f}/{s['gain']:.2f}/{s['dead_time_s']:.2f}" for s in act))
        for t in (t for t in tri if t["plant"] == pl):
            print(f"  triangles {t['channel']}: " + "; ".join(
                f"{L['period_s']:.0f}s/{L['amp']}psi w={L['width_mm']:.3f} (model {L['model_width_mm']:.3f}) of "
                f"{L['range_mm']:.1f}" for L in t["loops"]))


def figures(ms: list, tri: list) -> None:
    import matplotlib.pyplot as plt
    P.apply()
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8})
    styles = {2.5: dict(color=P.BLUE, ls=P.SOLID, marker="o"), 4.5: dict(color=P.ORANGE, ls=P.DASHED, marker="s"),
              6.5: dict(color=P.PURPLE, ls=P.DASHDOT, marker="^")}
    for pl in PLANTS:
        fig, axs = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained", sharex=True)
        for j, ax in enumerate("xy"):
            for r in (r for r in ms if r["plant"] == pl and r["amp"] == REF_A):
                A = r["axes"][ax]
                kw = dict(styles[r["bias"]], ms=3, lw=1.2, label=f"bias {r['bias']} psi")
                axs[0, j].loglog(A["frf_f"], A["frf_mag"], **kw)
                axs[1, j].semilogx(A["frf_f"], A["frf_phase_deg"], **kw)
            axs[0, j].set(title=f"{pl}: {ax} channel, amplitude {REF_A} psi", ylabel="|tip / channel pressure| (mm/psi)")
            axs[1, j].set(xlabel="frequency (Hz)", ylabel="phase (deg)")
        axs[0, 0].legend()
        P.save(fig, OUT / f"frf_by_bias_{pl}.png")
        plt.close(fig)
    fig, axs = plt.subplots(len(PLANTS), 2, figsize=(10, 7), layout="constrained")
    for i, pl in enumerate(PLANTS):
        for j, ch in enumerate("xy"):
            t = next(t for t in tri if t["plant"] == pl and t["channel"] == ch)
            nu, y = np.array(t["nu"]), np.array(t["y"])
            ax = axs[i, j]
            for m, st in zip([m for m in t["marks"] if m["amp"] == TRI_AMPS[0]],
                             (dict(color=P.BLUE, ls=P.SOLID), dict(color=P.ORANGE, ls=P.DASHED),
                              dict(color=P.PURPLE, ls=P.DASHDOT))):
                sl = slice(m["start"], m["start"] + m["n"])
                ax.plot(nu[sl], y[sl], lw=1.2, label=f"period {m['period_s']:.0f} s", **st)
            ax.set(title=f"{pl}: {ch}, triangle peak {TRI_AMPS[0]} psi", xlabel=f"channel pressure nu_{ch} (psi)",
                   ylabel=f"tip {ch} (mm)")
            ax.legend()
    P.save(fig, OUT / "triangle_loops.png")
    plt.close(fig)


if __name__ == "__main__":
    main()


# ------------------------------------------------------------------ pooled model and comparison (make_sim)

# Mechanics of the submitted make_sim models (notebooks/Soft_robotic_arm_MPC_M2sim.ipynb and _M3sim.ipynb),
# driven here by the measured segment pressures (the actuator is not needed for this comparison).
SUBMITTED = {
    "M2sim (submitted)": dict(kind="first", a=(4.662, 4.694),
                              H=((1.837, 0.011, -1.847, -0.002), (0.004, 1.838, -0.001, -1.839))),
    "M3sim (companion)": dict(kind="second", wn=(7.081, 7.101), zeta=(0.699, 0.702),
                              H=((1.794, -0.009, -1.792, 0.008), (0.005, 1.794, 0.003, -1.803))),
}


def pooled_fit(runs: list[dict], i: int, kind: str) -> dict:
    """Least squares over all runs at once (regressor rows stacked per run, no rows across run edges)."""
    rows, rhs = [], []
    for r in runs:
        nu, y = r["nu"][:, i], r["y"][:, i]
        if kind == "first":
            rows.append(np.column_stack([y[:-1], nu[:-1]]))
            rhs.append(y[1:])
        else:
            rows.append(np.column_stack([y[1:-1], y[:-2], nu[1:-1]]))
            rhs.append(y[2:])
    th, *_ = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)
    if kind == "first":
        phi, c = th
        return dict(a=float(-np.log(phi) / DT), gain=float(c / (1 - phi)))
    a1, a2, b = th
    poles = np.log(np.roots([1, -a1, -a2]).astype(complex)) / DT
    wn = float(np.sqrt(np.prod(np.abs(poles))))
    return dict(wn=wn, zeta=float(-poles.real.sum() / (2 * wn)), gain=float(b / (1 - a1 - a2)),
                a1=float(a1), a2=float(a2), b=float(b))


def run_submitted(par: dict, i: int, p: np.ndarray) -> np.ndarray:
    from softarm.models import lsim
    h = np.array(par["H"][i]) @ p.T
    if par["kind"] == "first":
        a = par["a"][i]
        A, B, C = np.array([[-a]]), np.array([[a]]), np.array([[1.0]])
    else:
        w, z = par["wn"][i], par["zeta"][i]
        A, B, C = np.array([[0.0, 1.0], [-w * w, -2 * z * w]]), np.array([[0.0], [w * w]]), np.array([[1.0, 0.0]])
    return lsim(A, B, C, h[:, None])[:, 0]


def compare(workers: int = 8) -> dict:
    """make_sim: pooled first- and second-order tip models from the whole multisine grid, validated with the
    submitted M2sim and M3sim mechanics on the nested triangles (a signal none of them was fitted on)."""
    plant = "make_sim"
    jobs = [(plant, b, a) for b in B_GRID for a in A_GRID if a <= min(b, LIMIT_PSI - b)]
    n = int(round(PERIOD_S * HZ))
    with ProcessPoolExecutor(workers) as ex:
        sims = list(ex.map(_sim_ms, jobs))
        tris = list(ex.map(_sim_tri, [(plant, ch) for ch in "xy"]))
    runs = [dict(nu=channels(s["p"])[n:], y=s["y"][n:]) for s in sims]
    out = dict(plant=plant, pooled={}, validation={})
    for i, ax in enumerate("xy"):
        out["pooled"][ax] = dict(first=pooled_fit(runs, i, "first"), second=pooled_fit(runs, i, "second"))
        out["pooled"][ax]["proposed"] = fit_slow_mode(sims, i)
    for (s, marks), ch in zip(tris, "xy"):
        i = "xy".index(ch)
        nu, y, p = channels(s["p"])[:, i], s["y"][:, i], s["p"]
        preds = {"pooled first order (M2 form)": run_first(out["pooled"][ch]["first"], nu),
                 "pooled second order (M3 form)": run_second(out["pooled"][ch]["second"], nu),
                 PROPOSED: run_slow_mode(out["pooled"][ch]["proposed"], nu)}
        preds.update({k: run_submitted(v, i, p) for k, v in SUBMITTED.items()})
        res = {}
        for name, yh in preds.items():
            res[name] = {"all": float(np.sqrt(np.mean((yh - y) ** 2)))}
            for per in TRI_PERIODS_S:
                ms = [m for m in marks if m["period_s"] == per]
                sl = slice(ms[0]["start"], ms[-1]["start"] + ms[-1]["n"])
                res[name][f"{per:.0f}s"] = float(np.sqrt(np.mean((yh[sl] - y[sl]) ** 2)))
        out["validation"][ch] = res
    (OUT / "pooled_model_make_sim.json").write_text(json.dumps(out, indent=1))
    figure_compare(out, sims)
    for ax in "xy":
        print(f"\n{ax} proposed:", {k: round(v, 4) for k, v in out["pooled"][ax]["proposed"].items()})
        for name, v in out["validation"][ax].items():
            print(f"  {name:<34}", "  ".join(f"{k} {e:.3f}" for k, e in v.items()))
    return out


PROPOSED = "M3 + slow mode (proposed)"


def slow_mode_tf(par: dict) -> tuple[np.ndarray, np.ndarray]:
    """K wn^2 / (s^2 + 2 zeta wn s + wn^2) * (s/z + 1) / (s/p + 1): numerator, denominator."""
    K, w, z, zz, pp = par["K"], par["wn"], par["zeta"], par["zero"], par["pole"]
    return np.polymul([K * w * w], [1 / zz, 1]), np.polymul([1, 2 * z * w, w * w], [1 / pp, 1])


def fit_slow_mode(sims: list, i: int) -> dict:
    """Fit the slow-mode model to the frequency response of every multisine run (relative complex error)."""
    from scipy.optimize import least_squares
    k = KX if i == 0 else KY
    f, h = [], []
    for s in sims:
        f.append(k * F0)
        h.append(spectrum(s["y"])[k, i] / spectrum(channels(s["p"]))[k, i])
    f, h = np.concatenate(f), np.concatenate(h)
    jw = 2j * np.pi * f

    def resid(th):
        num, den = slow_mode_tf(dict(zip(("K", "wn", "zeta", "zero", "pole"), th)))
        e = (np.polyval(num, jw) / np.polyval(den, jw) - h) / np.abs(h)
        return np.r_[e.real, e.imag]
    sol = least_squares(resid, [1.82, 7.0, 0.68, 0.5, 0.55], bounds=([1, 3, 0.2, 0.01, 0.01], [3, 15, 1.5, 20, 20]))
    par = dict(zip(("K", "wn", "zeta", "zero", "pole"), map(float, sol.x)))
    par["frf_fit_rel_rms"] = float(np.sqrt(np.mean(sol.fun ** 2)))
    return par


def run_slow_mode(par: dict, nu: np.ndarray) -> np.ndarray:
    from scipy.signal import tf2ss
    from softarm.models import lsim
    A, B, C, D = tf2ss(*slow_mode_tf(par))
    return lsim(A, B, C, nu[:, None])[:, 0] + D[0, 0] * nu


def figure_compare(out: dict, sims: list) -> None:
    import matplotlib.pyplot as plt
    P.apply()
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8})
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained", sharex=True)
    fg = np.geomspace(0.008, 2.5, 300)
    jw = 2j * np.pi * fg
    for j, ax in enumerate("xy"):
        k = KX if j == 0 else KY
        h = np.mean([spectrum(s["y"])[k, j] / spectrum(channels(s["p"]))[k, j] for s in sims], axis=0)
        num, den = slow_mode_tf(out["pooled"][ax]["proposed"])
        curves = {"simulator (multisine grid, mean)": None, PROPOSED: np.polyval(num, jw) / np.polyval(den, jw)}
        m2, m3 = SUBMITTED["M2sim (submitted)"], SUBMITTED["M3sim (companion)"]
        g2 = 0.5 * (abs(m2["H"][j][j]) + abs(m2["H"][j][j + 2]))
        g3 = 0.5 * (abs(m3["H"][j][j]) + abs(m3["H"][j][j + 2]))
        curves["M2sim (submitted)"] = g2 * m2["a"][j] / (jw + m2["a"][j])
        w, z = m3["wn"][j], m3["zeta"][j]
        curves["M3sim (companion)"] = g3 * w * w / (jw ** 2 + 2 * z * w * jw + w * w)
        st = {PROPOSED: dict(color=P.ORANGE, ls=P.SOLID), "M2sim (submitted)": dict(color=P.BLUE, ls=P.DASHED),
              "M3sim (companion)": dict(color=P.PURPLE, ls=P.DASHDOT)}
        axs[0, j].plot(k * F0, np.abs(h), "ko", ms=3, label="simulator (multisine grid, mean)")
        axs[1, j].plot(k * F0, np.degrees(np.unwrap(np.angle(h))), "ko", ms=3)
        for name, c in curves.items():
            if c is None:
                continue
            axs[0, j].plot(fg, np.abs(c), lw=1.4, label=name, **st[name])
            axs[1, j].plot(fg, np.degrees(np.unwrap(np.angle(c))), lw=1.4, **st[name])
        axs[0, j].set(xscale="log", title=f"make_sim, {ax}: tip / channel pressure", ylabel="gain (mm/psi)",
                      ylim=(1.55, 2.0))
        axs[1, j].set(xscale="log", xlabel="frequency (Hz)", ylabel="phase (deg)")
    axs[0, 0].legend(loc="lower left")
    P.save(fig, OUT / "frf_models_make_sim.png")
    plt.close(fig)


def _sim_ms(job):
    return simulate(job[0], multisine_run(*job))


def _sim_tri(job):
    u, marks = triangle_run(*job)
    return simulate(job[0], u), marks
