"""Run the insert_v2 graph on the real Kassow (or, for testing, on the twin through the same connector).

    # 1. dry run on the real cell: cameras and joints are read, nothing moves (default)
    python real/run_real.py --backend my_kassow:MyBackend
    # 2. moving, slow, every motion confirmed with Enter
    python real/run_real.py --backend my_kassow:MyBackend --move --speed 0.3
    # 3. moving at the graph's own speed, no prompts
    python real/run_real.py --backend my_kassow:MyBackend --move --speed 1 --no-confirm
    # test of this whole path without hardware (twin images, kinematic arm)
    python real/run_real.py --backend sim_backend:SimBackend --episode 50 --no-confirm

Needs the SAM 3.1 key (~/.config/sam3/api_key or $MODEL_API_KEY). Debug pictures of every SAM call go to
run/perception_real/. The run's trace (every node, its inputs and outputs) to run/real_trace/<time>/.
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TWIN = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(TWIN / "gap"))
os.environ.setdefault("KASSOW_TWIN", str(TWIN))
os.environ.setdefault("KASSOW_PERCEPTION_DIR", str(TWIN / "run" / "perception_real"))

from connector import KassowRealConnector  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required=True, help="module:Class of your KassowBackend (module on sys.path or in real/)")
ap.add_argument("--graph", default=str(TWIN / "gap" / "graphs" / "insert_v2"))
ap.add_argument("--move", action="store_true", help="really move the arm and gripper (default: dry run)")
ap.add_argument("--speed", type=float, default=0.5, help="time scale of every motion, 1 = the graph's own speed")
ap.add_argument("--no-confirm", action="store_true", help="do not ask before each motion")
ap.add_argument("--min-tcp-z", type=float, default=0.02, help="lowest TCP height above the table top [m]")
ap.add_argument("--episode", type=int, default=0, help="SimBackend only: which seed's carton tilt")
args = ap.parse_args()

module, cls = args.backend.split(":")
kwargs = {"episode": args.episode} if module == "sim_backend" else {}
backend = getattr(importlib.import_module(module), cls)(**kwargs)
conn = KassowRealConnector(backend, dry_run=not args.move, confirm=not args.no_confirm, speed_scale=args.speed,
                           min_tcp_z=args.min_tcp_z)
print(f"{'MOVING' if args.move else 'DRY RUN (nothing moves)'}, speed x{args.speed}, "
      f"{'confirm each motion' if not args.no_confirm else 'no prompts'}", flush=True)

from gap import execute  # noqa: E402

trace = TWIN / "run" / "real_trace" / time.strftime("%Y%m%d_%H%M%S")
t0 = time.time()
try:
    result = execute(args.graph, conn, trace_dir=str(trace))
finally:
    if args.move:
        backend.stop()
ok = bool(getattr(result, "success", False))
print(f"RESULT success={ok} status={getattr(result, 'status', '?')} in {time.time() - t0:.0f} s; trace {trace}", flush=True)
if not ok:
    print("ERROR", getattr(result, "error", None) or getattr(result, "errors", None), flush=True)
verdict = getattr(backend, "verdict", None)
if verdict:
    print("SIM placement", verdict(), flush=True)
backend.close()
