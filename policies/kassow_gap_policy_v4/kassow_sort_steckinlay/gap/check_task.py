"""Phase 1 check: the task builds, the carton rests, and the reference routine still scores."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import kassow_task as kt

task = kt.make_task()
import robosimstudio_bench as bench
t = time.time()
env = kt.make_env(task, episode=int(sys.argv[1]) if len(sys.argv) > 1 else 0)
obs, info = env.reset()
print(f"built+reset in {time.time()-t:.1f}s; type={type(env).__mro__[1].__name__}", flush=True)
print("has step_teleop:", hasattr(env, "step_teleop"), "control:", hasattr(env, "control"), flush=True)
p0 = np.asarray(env["fan_box"].pose)
for _ in range(150):  # 3 s, arm at home
    env.step_teleop()
p1 = np.asarray(env["fan_box"].pose)
print("carton start", p0.round(4).tolist())
print(f"carton drift over 3 s: {1000*np.linalg.norm(p1[:3]-p0[:3]):.1f} mm", flush=True)
print("placement at rest:", kt.score(env), flush=True)

if "--replay" in sys.argv:
    env.reset()
    t = time.time()
    for _ in kt.twin.replay(env, kt.SPACE):
        pass
    print(f"reference replay in the task env: {time.time()-t:.0f}s", flush=True)
    print("placement after replay:", kt.score(env), flush=True)
