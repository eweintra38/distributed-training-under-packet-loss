"""Corollary 3.5 for a Fritchman-type channel: closed-form age moments against a direct simulation.

Three states: one error-free state (loss probability 0) and two error states (loss probability 1)
for short and long bursts. Appendix A.4 of the supplement verification.pdf. The Gilbert-Elliott case is in appendix_checks.py (A5).

Usage: python fritchman_check.py   (NumPy only, fixed seed)
"""
import numpy as np

rng = np.random.default_rng(7)
P = np.array([[0.95, 0.04, 0.01],
              [0.50, 0.50, 0.00],
              [0.05, 0.00, 0.95]])
d = np.array([0.0, 1.0, 1.0])

w, v = np.linalg.eig(P.T)
alpha = np.real(v[:, np.argmax(np.real(w))])
alpha /= alpha.sum()
Lam, one = np.diag(d), np.ones(3)
inv = np.linalg.inv(np.eye(3) - P @ Lam)
m1 = alpha @ Lam @ inv @ one
m2 = 2 * alpha @ Lam @ inv @ inv @ one - m1
rate = alpha @ d
print(f"mean loss rate {rate:.4f}, spectral radius of P*Lambda {max(abs(np.linalg.eigvals(P @ Lam))):.3f}")
print(f"closed form:  m1 = {m1:.4f}  m2 = {m2:.4f}")

links, iters, burn = 20_000, 6_000, 1_000
cum = P.cumsum(axis=1)
state = rng.choice(3, size=links, p=alpha)
age = np.zeros(links)
s1 = s2 = 0.0
for t in range(iters):
    age = np.where(rng.random(links) < d[state], age + 1, 0)
    state = (rng.random(links)[:, None] > cum[state]).sum(axis=1)
    if t >= burn:
        s1 += age.mean()
        s2 += (age ** 2).mean()
n = iters - burn
print(f"simulation:   E[A] = {s1 / n:.4f}  E[A^2] = {s2 / n:.4f}  ({links} links, {n} iterations)")
print(f"independent losses at the same rate: m1 = {rate / (1 - rate):.4f}  m2 = {rate * (1 + rate) / (1 - rate) ** 2:.4f}")
