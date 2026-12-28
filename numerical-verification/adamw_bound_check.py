"""Assumption A3 for AdamW: the bound on the update size (Appendix A of the thesis, "Update size under AdamW").

Claims checked (beta1 = 0.9, beta2 = 0.95, weight decay 0.1, the settings of Appendix A):
1. If beta1^2 < beta2, every coordinate of m_hat_t / sqrt(v_hat_t) is at most
   c = (1 - beta1) / sqrt((1 - beta2) (1 - beta1^2 / beta2)) in absolute value, for every t and
   every gradient sequence, with or without bias correction. c = 1.165.
   The bound is tight: a gradient sequence that grows like (beta2 / beta1)^t comes close to it.
2. With decoupled weight decay lam and lr_t * lam <= 1, every weight stays below
   M = max(|theta_0|, c / lam) in absolute value, so every coordinate of the update
   lr_t * (ratio + lam * theta) is at most lr_t * (c + lam * M) <= lr_max (2c + lam |theta_0|).
3. For a random initialization with mean zero and standard deviation s = 0.02, the Minkowski
   inequality bounds the root-mean-square of every coordinate of the update by
   (2c + lam s) lr_max = 2.332 lr_max, the constant stated in the thesis.

Usage: python adamw_bound_check.py   (standard library only, fixed seeds)
"""
import math
import random

b1, b2, lam = 0.9, 0.95, 0.1
r = b1 * b1 / b2
c = (1 - b1) / math.sqrt((1 - b2) * (1 - r))
print(f"c = {c:.6f}  (beta1^2 / beta2 = {r:.6f} < 1)")

# 1a. Cauchy-Schwarz bound at each t, with and without bias correction, never exceeds c
worst_bc = worst_nobc = 0.0
for t in range(1, 100001):
    s = math.sqrt((1 - r**t) / (1 - r))
    bc = (1 - b1) / (1 - b1**t) * math.sqrt((1 - b2**t) / (1 - b2)) * s
    nobc = (1 - b1) / math.sqrt(1 - b2) * s
    worst_bc, worst_nobc = max(worst_bc, bc), max(worst_nobc, nobc)
print(f"max over t <= 1e5 of the bound: bias-corrected {worst_bc:.6f}, uncorrected {worst_nobc:.6f}")
assert worst_bc <= c + 1e-12 and worst_nobc <= c + 1e-12


def adam_ratio(grads, eps=0.0, bias_correction=True):
    m = v = 0.0
    out = []
    for t, g in enumerate(grads, start=1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh, vh = (m / (1 - b1**t), v / (1 - b2**t)) if bias_correction else (m, v)
        out.append(abs(mh) / (math.sqrt(vh) + eps))
    return out


# 1b. Random gradient sequences (signs, scales over six decades, spikes) stay below c
random.seed(0)
worst = 0.0
for trial in range(20000):
    T = random.randint(1, 400)
    grads = [random.choice((-1, 1)) * 10 ** random.uniform(-6, 0) for _ in range(T)]
    for bc in (True, False):
        worst = max(worst, max(adam_ratio(grads, bias_correction=bc)))
print(f"random sequences: largest |m_hat / sqrt(v_hat)| = {worst:.6f}")
assert worst <= c

# 1c. Tightness: the equality case of Cauchy-Schwarz, g_s proportional to (beta2 / beta1)^s
T = 600
grads = [(b2 / b1) ** s for s in range(T)]
tight = adam_ratio(grads)[-1]
print(f"growing sequence, t = {T}: ratio = {tight:.6f}")
assert c - 1e-3 < tight <= c

# 2. Weight bound and update bound under decoupled weight decay, cosine schedule with warmup
def run_exact(theta0, lr_max, iters=10000, warmup=200, lr_min_frac=0.1, adversary="away"):
    """theta_{t+1} = theta_t - lr_t (u_t + lam theta_t), |u_t| <= c. 'away' picks u_t = -c sign(theta_t),
    which pushes the weight away from zero as hard as possible."""
    theta, M = theta0, max(abs(theta0), c / lam)
    worst_theta, worst_step = abs(theta0), 0.0
    for t in range(iters):
        if t < warmup:
            lr = lr_max * (t + 1) / warmup
        else:
            q = (t - warmup) / (iters - warmup)
            lr = lr_max * (lr_min_frac + (1 - lr_min_frac) * 0.5 * (1 + math.cos(math.pi * q)))
        assert lr * lam <= 1
        if adversary == "away":
            u = -c if theta >= 0 else c
        else:
            u = random.uniform(-c, c)
        step = lr * (u + lam * theta)
        theta -= step
        worst_theta = max(worst_theta, abs(theta))
        worst_step = max(worst_step, abs(step))
    assert worst_theta <= M + 1e-12, (theta0, lr_max, worst_theta, M)
    assert worst_step <= lr_max * (c + lam * M) + 1e-12
    return worst_theta, worst_step / lr_max


print(f"weight bound c / lam = {c / lam:.4f}, update bound 2c = {2 * c:.4f} times lr_max")
for theta0 in (0.0, 0.02, 0.12, 5.0, 11.65, 20.0):
    for lr_max in (6e-4, 2e-4, 0.5, 5.0):
        for adv in ("away", "random"):
            wt, ws = run_exact(theta0, lr_max, adversary=adv)
            M = max(abs(theta0), c / lam)
            if theta0 <= c / lam:
                assert ws <= 2 * c + 1e-12
print("all weight and update bounds hold (theta_0 in [0, 20], lr_max in {2e-4, 6e-4, 0.5, 5})")
print(f"for |theta_0| <= {c / lam:.2f}: every coordinate of the update is at most {2 * c:.3f} lr_max")

# 3. Examples for simple gradient sequences (bias-corrected AdamW)
print()
print("examples of m_hat / sqrt(v_hat) after the given gradients:")
examples = [
    ("always 5 (50 steps)", [5.0] * 50),
    ("always 1000 (50 steps)", [1000.0] * 50),
    ("+1, -1, +1, ... (200 steps)", [(-1.0) ** k for k in range(200)]),
    ("99 x 0.001, then one spike of 1000", [0.001] * 99 + [1000.0]),
    (f"each gradient {b2 / b1:.4f} times the last (600 steps)", [(b2 / b1) ** s for s in range(600)]),
]
for name, grads in examples:
    print(f"  {name}: {adam_ratio(grads)[-1]:.4f}")
print(f"memory of m and v in steps, 1/(1-beta): {1 / (1 - b1):.0f} and {1 / (1 - b2):.0f}")

lr_peak = 6e-4
print(f"push against pull at the peak learning rate {lr_peak} (largest push lr * c, pull lr * lam * w):")
for w in (0.02, 5.0, c / lam, 15.0):
    print(f"  w = {w:.2f}: push {lr_peak * c:.7f}, pull {lr_peak * lam * w:.7f}")
print(f"lr * lam = {lr_peak * lam:.0e}, largest update per coordinate 2c * lr = {2 * c * lr_peak:.6f}")

# The bound depends on the betas: the ablation run main_b10 of the repository uses beta1 = 0
c0 = 1 / math.sqrt(1 - b2)
print(f"beta1 = 0, beta2 = {b2}: c = {c0:.4f}, weight bound c / lam = {c0 / lam:.2f}, update bound {2 * c0:.3f} lr_max")

# 4. Random initialization. Since max(|x0|, c/lam) <= |x0| + c/lam, every
#    coordinate moves by at most lr_max (2c + lam |x0|) in every iteration. The weights with weight
#    decay are N(0, s^2) with s <= 0.02, so by the Minkowski inequality the root-mean-square of the
#    update is at most (2c + lam s) lr_max, with no hard bound on x0.
s = 0.02
rms_bound = 2 * c + lam * s
rms_gauss = math.sqrt(4 * c * c + 4 * c * lam * s * math.sqrt(2 / math.pi) + (lam * s) ** 2)
print()
print(f"random initialization, std {s}: rms bound 2c + lam s = {rms_bound:.6f} (exact for a normal x0: {rms_gauss:.6f})")
assert rms_gauss <= rms_bound


def lr_at(t, lr_max, iters, warmup, lr_min_frac=0.1):
    if t < warmup:
        return lr_max * (t + 1) / warmup
    q = (t - warmup) / (iters - warmup)
    return lr_max * (lr_min_frac + (1 - lr_min_frac) * 0.5 * (1 + math.cos(math.pi * q)))


# Monte Carlo: normal x0, pushes away from zero for the first half (weights grow towards c/lam),
# then towards zero (decay and push add up, the largest steps). Root-mean-square over coordinates.
random.seed(1)
for lr_max in (6e-4, 0.5):
    n, iters, warmup = 400, 4000, 100
    xs = [random.gauss(0.0, s) for _ in range(n)]
    worst = 0.0
    for t in range(iters):
        lr = lr_at(t, lr_max, iters, warmup)
        toward = t >= iters // 2
        sq = 0.0
        for i, x in enumerate(xs):
            u = (c if x >= 0 else -c) if toward else (-c if x >= 0 else c)
            step = lr * (u + lam * x)
            xs[i] = x - step
            sq += step * step
            assert abs(step) <= lr_max * (2 * c + lam * abs(xs[i] + step)) + 1e-12
        worst = max(worst, math.sqrt(sq / n) / lr_max)
    print(f"  lr_max = {lr_max}: largest rms update over coordinates = {worst:.4f} lr_max (bound {rms_bound:.4f})")
    assert worst <= rms_bound
