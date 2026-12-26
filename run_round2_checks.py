"""
Checks added for the second-round referee report (CMA, SID 3737).

1. Weighted coercivity (Lemma 2.1(i), comment 6.1): the weights a2, a3 and the
   constant delta_A for the parameters of the simulations; the bound
   xi^T (A D)_s xi >= delta_A |xi|^2 is checked by test_closed_forms.py.
2. Unequal diffusivities (comment 6.3): reference kinetics with
   (delta_1, delta_2, delta_3) = (1, 0.01, 1): stationary instability without
   taxis, and its persistence under zooplankton attraction chi_z < 0.
3. Negative zooplankton with flow (comment 6.6): minimum and share of
   negative cells of the stored c3 fields of run_peclet.py.
Writes results/round2.json.   Usage: python3 run_round2_checks.py  (~1 min)
"""
import json
import os
import numpy as np
import npz_model as m

OUT = os.path.join(os.path.dirname(__file__), "results")


def weights(chip, chiz, delta):
    """a2 = min(1, d1 d2/chip^2), a3 = a2 min(1, d2 d3/chiz^2) and delta_A."""
    d1, d2, d3 = delta
    a2 = 1.0 if chip == 0 else min(1.0, d1 * d2 / chip ** 2)
    a3 = a2 * (1.0 if chiz == 0 else min(1.0, d2 * d3 / chiz ** 2))
    lam = max(d1 + a2 * abs(chip) / 2, a2 * d2 + (a2 * abs(chip) + a3 * abs(chiz)) / 2,
              a3 * d3 + a3 * abs(chiz) / 2)
    return a2, a3, a2 * a3 * d1 * d2 * d3 / (2 * lam ** 2)


def min_eig_weighted(chip, chiz, delta, s1, s2):
    a2, a3, _ = weights(chip, chiz, delta)
    A = np.diag([1.0, a2, a3])
    D = np.array([[delta[0], 0, 0], [chip * s1, delta[1], 0], [0, chiz * s2, delta[2]]])
    AD = A @ D
    return float(np.linalg.eigvalsh(0.5 * (AD + AD.T)).min())


def growth(k, delta, chip=0.0, chiz=0.0):
    J, *_ = m.jacobian_closed()
    c = m.equilibrium()
    D = np.array([[delta[0], 0, 0], [chip * m.sigma(c[0]), delta[1], 0],
                  [0, chiz * m.sigma(c[1]), delta[2]]])
    return np.array([np.linalg.eigvals(J - kk ** 2 * D).real.max() for kk in np.atleast_1d(k)])


def a3_min(delta, chiz):
    """min over k of a3 = det(-M(k^2)); negative iff a stationary instability."""
    J, *_ = m.jacobian_closed()
    c = m.equilibrium()
    ks = np.linspace(1e-3, 20, 20001)
    D = np.array([[delta[0], 0, 0], [0, delta[1], 0], [0, chiz * m.sigma(c[1]), delta[2]]])
    return min(np.linalg.det(-(J - kk ** 2 * D)) for kk in ks)


if __name__ == "__main__":
    d = (m.DELTA,) * 3
    coer = {}
    for tag, chip, chiz in (("avoidance_chiz4", 0.0, 4.0), ("attraction_chip8", -8.0, 0.0)):
        a2, a3, dA = weights(chip, chiz, d)
        lo = min(min_eig_weighted(chip, chiz, d, s1, s2)
                 for s1 in np.linspace(m.sigma(m.K_TRUNC), 1, 41)
                 for s2 in np.linspace(m.sigma(m.K_TRUNC), 1, 41))
        coer[tag] = dict(chip=chip, chiz=chiz, a2=a2, a3=a3, delta_A=dA, min_eig_sampled=lo)

    dU = (1.0, 0.01, 1.0)
    ks = np.linspace(1e-3, 12, 24001)
    uneq = []
    for chiz in (0.0, -0.1, -0.5, -1.0):
        g = growth(ks, dU, chiz=chiz)
        i = int(np.argmax(g))
        band = (float(ks[g > 0].min()), float(ks[g > 0].max())) if g.max() > 0 else None
        uneq.append(dict(chiz=chiz, max_growth=float(g[i]), k_max=float(ks[i]), band=band))
    # attraction needed to remove the instability (bisection on min_k a3)
    lo_, hi_ = -1.0, -1e4
    if a3_min(dU, hi_) < 0:
        chi_kill = float("nan")
    else:
        for _ in range(60):
            mid = 0.5 * (lo_ + hi_)
            lo_, hi_ = (mid, hi_) if a3_min(dU, mid) < 0 else (lo_, mid)
        chi_kill = hi_

    pe = json.load(open(os.path.join(OUT, "peclet.json")))
    flds = np.load(os.path.join(OUT, "peclet_fields.npz"))
    neg = {}
    for tag in ("coarse", "fine"):
        rows = []
        for r in pe[tag]:
            x = flds[f"{tag}_A{r['A']}"]
            rows.append(dict(A=r["A"], Pe=r["Pe"], min_final=float(x.min()),
                             neg_share_final=float((x < 0).mean()),
                             min_all_times=r["min_all_times"]))
        neg[tag] = rows

    res = dict(coercivity=coer, unequal=dict(delta=dU, runs=uneq, chiz_removes=chi_kill),
               peclet_negative=neg)
    with open(os.path.join(OUT, "round2.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res["coercivity"], indent=1))
    print(json.dumps(res["unequal"], indent=1))
    for tag in neg:
        for r in neg[tag]:
            print(tag, f"Pe={r['Pe']:.0f} min_final={r['min_final']:.2f} share={100*r['neg_share_final']:.1f}% min_all={r['min_all_times']:.2f}")
