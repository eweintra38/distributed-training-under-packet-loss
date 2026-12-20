"""Does bf16 rounding of the replicas explain the low late-window drift?

Per coordinate: fp32 master x_t moves by eta * u_t, where u_t is a momentum update
(m_t = beta m_{t-1} + (1 - beta) xi_t, scaled to unit variance, with correlation beta^k at lag k,
as AdamW forms its update from noisy gradients). Workers hold bf16 copies, modelled as rounding
to a uniform grid of spacing q (the local bf16 spacing). Broadcasts are lost i.i.d. with p = 0.4.
Measured as in the simulator: owner-copy error and pair drift of the ROUNDED copies, in units of
the mean squared ROUNDED update. Real-valued theory (verification.pdf, Appendix A.1, momentum): owner 1.417
and pair 2.024, uncorrelated values 0.667 and 0.952.

Usage: py -3.14 bf16_momentum_check.py
"""
import numpy as np

P, BETA, R, T, BURN = 0.4, 0.9, 20_000, 3_000, 300


def run(eta_over_q, beta=BETA, seed=0):
    rng = np.random.default_rng(seed)
    q = 1.0
    eta = eta_over_q * q
    x = rng.uniform(0, q, R)                          # random rounding phase per coordinate
    m = np.sqrt((1 - beta) / (1 + beta)) * rng.standard_normal(R)
    scale = np.sqrt((1 + beta) / (1 - beta))          # unit-variance momentum update
    rnd = lambda v: np.round(v / q) * q
    own_prev = rnd(x)
    ci, ck = own_prev.copy(), own_prev.copy()         # two non-owner copies
    acc = dict(upd=0.0, own=0.0, pair=0.0, n=0)
    for t in range(T):
        m = beta * m + (1 - beta) * rng.standard_normal(R)
        x = x - eta * scale * m
        own = rnd(x)                                  # bf16 value broadcast by the owner
        ci = np.where(rng.random(R) >= P, own, ci)
        ck = np.where(rng.random(R) >= P, own, ck)
        if t >= BURN:
            acc["upd"] += np.mean((own - own_prev) ** 2)
            acc["own"] += np.mean((own - ci) ** 2)
            acc["pair"] += np.mean((ci - ck) ** 2)
            acc["n"] += 1
        own_prev = own
    return acc["own"] / acc["upd"], acc["pair"] / acc["upd"]


if __name__ == "__main__":
    print("step/spacing | owner-copy error | pair drift   (momentum beta = 0.9, p = 0.4)")
    for r in (10, 3, 1, 0.5, 0.3, 0.1, 0.03):
        o, pr = run(r)
        print(f"{r:12g} | {o:16.3f} | {pr:10.3f}")
    # Without momentum (AdamW beta1 = 0) a step is about lr instead of sqrt((1-beta)/(1+beta)) lr = 0.23 lr,
    # so at the same learning rate the step/spacing ratio is 4.4x larger: about 4.4 early, 1.3 late.
    for r in (4.4, 1.3):
        o, pr = run(r, beta=0.0)
        print(f"no momentum, step/spacing {r:g}: owner {o:.3f}, pair {pr:.3f}")
    print("real-valued: momentum 1.417 / 2.024; uncorrelated 0.667 / 0.952")
