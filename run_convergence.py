"""
Referee comment 6.8 (second round): grid convergence on a smooth solution.

Box (0,20) x (0,8), zooplankton avoidance chi_z = 4, delta_i = 0.1, smooth
datum c* + perturbation built from the first four cosine modes per axis
(rms 0.2), integrated to T = 5, before nonlinear saturation, on four nested
grids 40x16 ... 320x128 with the same time step dt = 1e-3, so that the
differences between grids measure the spatial error. Three cases: no flow,
overturning cell A = 2 with first-order upwind, and with MUSCL / van Leer.
Error e_h = || c_h - R c_{h/2} || / || c_{h/2} - c* || (discrete L2 over the
three species, R = average over 2x2 children); observed order log2(e_h/e_{h/2}).
Writes results/convergence.json.   Usage: python3 run_convergence.py (~10 min)
"""
import json
import os
import numpy as np
import fv_solver as fv
import npz_model as m

L, T, DT, CHIZ, SEED = (20.0, 8.0), 5.0, 1e-3, 4.0, 11
GRIDS = [(40, 16), (80, 32), (160, 64), (320, 128)]
OUT = os.path.join(os.path.dirname(__file__), "results")


def solve(N, A, order):
    g = fv.Grid(L, N)
    flow = fv.Streamfunction2D(g, A, order=order) if A else None
    s = fv.Solver(g, DT, chiz=CHIZ, flow=flow)
    cs = m.equilibrium()
    c = [cs[i] + fv.smooth_perturbation(g, 0.2, SEED + i, kmax=4) for i in range(3)]
    return np.array(s.run(c, T)), cs


def restrict(c):
    return 0.25 * (c[:, 0::2, 0::2] + c[:, 1::2, 0::2] + c[:, 0::2, 1::2] + c[:, 1::2, 1::2])


if __name__ == "__main__":
    res = {}
    for tag, A, order in (("no_flow", 0.0, 1), ("flow_upwind", 2.0, 1), ("flow_muscl", 2.0, 2)):
        sols = [solve(N, A, order) for N in GRIDS]
        cs = np.asarray(sols[0][1])[:, None, None]
        errs = []
        for (ch, _), (cf, _) in zip(sols[:-1], sols[1:]):
            ref = np.sqrt(np.mean((cf - cs) ** 2))
            errs.append(float(np.sqrt(np.mean((ch - restrict(cf)) ** 2)) / ref))
        orders = [float(np.log2(e0 / e1)) for e0, e1 in zip(errs[:-1], errs[1:])]
        res[tag] = dict(grids=GRIDS[:-1], errors=errs, orders=orders)
        print(tag, res[tag], flush=True)
    with open(os.path.join(OUT, "convergence.json"), "w") as f:
        json.dump(res, f, indent=2)
