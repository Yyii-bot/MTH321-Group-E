"""Two short live demonstrations using the production solvers in src/."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from burgers import step
from diagnostics import modal_projection
from heat import run_heat
from references import sine_mode


def heat_demo(args):
    mode = args.mode if args.mode is not None else args.N - 1
    phi = sine_mode(args.N, mode)
    rcrit = 0.5 / np.cos(np.pi / (2 * args.N)) ** 2
    print(f"N={args.N} intervals, mode={mode}, r={args.r:g}, finite-grid spectral limit={rcrit:.9f}")
    print("method   step     signed mode       norm ratio   status")
    for method in ("FTCS", "BE", "CN"):
        result = run_heat(method, args.N, args.steps, phi, r=args.r, stress=True, backend=args.backend, save_steps=range(args.steps + 1))
        for i, values in result.snapshots.items():
            coef = modal_projection(values, phi)
            print(f"{method:5} {i:7d} {coef:15.8f} {np.linalg.norm(values) / np.linalg.norm(phi):16.8f}   {result.status}")
        if result.stop_step is not None:
            print(f"First rejected step: {result.stop_step}")


def flux_demo(args):
    states = np.array([args.left, args.left, args.right, args.right])
    A = max(abs(args.left), abs(args.right)) or 1.0
    ratio = args.cfl / A
    print(f"Initial cell means: {states}; far-field states=({args.left:g},{args.right:g})")
    print(f"Global A={A:g}, A*dt/h={args.cfl:g}, dt/h={ratio:g}")
    for flux in ("Godunov", "GLF"):
        new, faces = step(states, "J", flux, ratio, ghost=(args.left, args.right), speed_bound=A)
        print(f"\n{flux}: shared face fluxes {np.array2string(faces, precision=6)}")
        print("cell        old          F_left         F_right           new")
        for i, u in enumerate(states):
            print(f"{i + 1:4d} {u:10.5f} {faces[i]:15.6f} {faces[i + 1]:15.6f} {new[i]:13.6f}")
        residual = np.sum(new - states) - ratio * (faces[0] - faces[-1])
        print(f"Mass-budget residual divided by cell width: {residual:.3e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    heat = commands.add_parser("heat")
    heat.add_argument("--N", type=int, default=32, help="number of grid intervals")
    heat.add_argument("--r", type=float, default=0.51)
    heat.add_argument("--mode", type=int, help="default: highest discrete sine mode")
    heat.add_argument("--steps", type=int, default=4)
    heat.add_argument("--backend", choices=["thomas", "lapack"], default="thomas")
    heat.set_defaults(func=heat_demo)
    flux = commands.add_parser("flux")
    flux.add_argument("--left", type=float, default=1.0)
    flux.add_argument("--right", type=float, default=0.0)
    flux.add_argument("--cfl", type=float, default=0.5)
    flux.set_defaults(func=flux_demo)
    options = parser.parse_args()
    options.func(options)
