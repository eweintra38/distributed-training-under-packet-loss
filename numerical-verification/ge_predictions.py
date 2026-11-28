"""Predictions for the Gilbert-Elliott runs of the pinned simulator (HL_DROP_MODEL=ge, defaults).

Each link follows a stationary GE chain stepped once per iteration (receiver's chain for parameters,
sender's chain for gradients); the chains of different workers are independent. Staleness-age law from
Corollary 3.5: P(A >= a) = alpha L (P L)^(a-1) 1. Drift for stationary updates with lag correlation rho:
E[sum_{u,v<=L} rho(|u-v|)], L = A (owner copy) or |A_i - A_k| (pair). Compared with i.i.d. loss at the
same mean rate. Usage: py -3.14 ge_predictions.py
"""
import numpy as np

PGB, PBG, DG, DB, N = 0.01, 0.10, 0.01, 0.70, 8
M = 400


def age_law_ge():
    P = np.array([[1 - PGB, PGB], [PBG, 1 - PBG]])
    L = np.diag([DG, DB])
    a = np.array([PBG, PGB]) / (PGB + PBG)
    tail, v = [1.0], a @ L
    for _ in range(M):
        tail.append(v.sum())
        v = v @ P @ L
    tail = np.array(tail)                               # P(A >= a), a = 0..M
    return tail[:-1] - tail[1:], float(a @ np.array([DG, DB]))


def age_law_iid(p):
    a = np.arange(M)
    return (1 - p) * p ** a


def window(m, rho):
    return m + 2 * sum((m - k) * rho(k) for k in range(1, m))


def drift(pa, rho):
    ages = np.arange(len(pa))
    own = sum(pa[a] * window(a, rho) for a in range(1, len(pa)))
    pair_m = {}
    for i, x in enumerate(pa):
        if x < 1e-15:
            continue
        for j, y in enumerate(pa):
            if y < 1e-15:
                continue
            d = abs(i - j)
            pair_m[d] = pair_m.get(d, 0.0) + x * y
    pair = sum(w * window(d, rho) for d, w in pair_m.items() if d > 0)
    return float(ages @ pa), own, pair


models = {"uncorrelated": lambda k: 0.0, "AdamW momentum (beta 0.9)": lambda k: 0.9 ** k, "constant": lambda k: 1.0}
pa_ge, pbar = age_law_ge()
pa_iid = age_law_iid(pbar)
vf = (1 - pbar ** N) / (1 - pbar)
print(f"mean loss rate {pbar:.4f}; variance factor (both) {vf:.4f}; owner weight {vf / N:.4f}")
for name, pa in (("Gilbert-Elliott", pa_ge), (f"i.i.d. p = {pbar:.4f}", pa_iid)):
    print(f"\n{name}")
    for mname, rho in models.items():
        ea, own, pair = drift(pa, rho)
        print(f"  {mname:28s} mean age {ea:.4f} | owner-copy {own:.4f} | pair drift {pair:.4f}")
