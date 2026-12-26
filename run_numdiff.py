"""
Referee comment 6.5 (second round): effect of the numerical diffusion of the
first-order upwind flux at large Peclet numbers.

The three largest flows of run_peclet.py (A = 4, 6, 8, Pe = 52, 77, 103) are
rerun with the second-order MUSCL / van Leer advection (fv_solver, order=2) on
both grids, everything else identical (seed, data, dt, T, averaging window).
Writes results/numdiff.json, results/numdiff_fields.npz.
Usage: python3 run_numdiff.py   (about 50 minutes)
"""
import json
import os
import numpy as np
import fv_solver as fv
import npz_model as m
import run_peclet as rp

A_LIST = [4.0, 6.0, 8.0]
OUT = rp.OUT


def run(A, N, dt, order):
    g = fv.Grid((rp.LX, rp.LZ), N)
    flow = fv.Streamfunction2D(g, A, order=order)
    s = fv.Solver(g, dt, chiz=rp.CHIZ, flow=flow)
    cs = m.equilibrium()
    c = [cs[i] + fv.smooth_perturbation(g, 1e-2, rp.SEED + i) for i in range(3)]
    amps, fracs = [], []

    def cb(t, c):
        if t > rp.T - rp.TAVG - 1e-9:
            amps.append(c[2].std() / cs[2]); fracs.append(rp.band_fraction(c[2], g))
    c = s.run(c, rp.T, cb, every=int(round(1.0 / dt)))
    Pe = flow.Umax * rp.LAMBDA_F / m.DELTA
    return c, dict(A=A, Pe=float(Pe), order=order, h=float(g.h[0]),
                   num_diff=float(flow.Umax * g.h[0] / 2),
                   amp=float(np.mean(amps)), amp_sd=float(np.std(amps)),
                   frac=float(np.mean(fracs)), frac_sd=float(np.std(fracs)),
                   min_c3=float(c[2].min()), neg_share_c3=float((c[2] < 0).mean()))


if __name__ == "__main__":
    out, fields = {}, {}
    for tag, N, dt in (("coarse", (128, 52), 0.01), ("fine", (256, 104), 0.005)):
        rows = []
        for A in A_LIST:
            c, info = run(A, N, dt, order=2)
            rows.append(info); fields[f"{tag}_A{A}"] = c[2]
            print(tag, info, flush=True)
        out[tag] = rows
    with open(os.path.join(OUT, "numdiff.json"), "w") as f:
        json.dump(out, f, indent=2)
    np.savez_compressed(os.path.join(OUT, "numdiff_fields.npz"), **fields)
