# Gripper mesh for the XR ghost

Turns a DH Robotics AG STEP assembly into `experiments/xr/gripper_mesh.npz`,
which `rio.xr.ghost.GripperModel` draws on the ghost arm's flange. Run once from the
repo root; the CAD tools come in throwaway environments, not as project dependencies.

The gripper on the Kassow is a DH **AG-105-145** on a 22 mm stack (17 mm spacers + 5 mm camera bracket; until 2026-12-18 the code
assumed an AG-160-95, "AG95"; its model stays in `build.py` as `ag95`).

```sh
STEP=~/Downloads/AG-105-145-W-S_DH-Robotics.step
OUT=/tmp/ag105 && mkdir -p $OUT
# Solid parts with their names (gmsh)
uv run --no-project --with gmsh --with numpy python scripts/ag_mesh/tessellate_solids.py $STEP $OUT/parts.npz
# The housing, stored as a surface model that gmsh skips (OpenCascade)
uv run --no-project --with cadquery-ocp --with numpy python scripts/ag_mesh/tessellate_housing.py $STEP $OUT/housing.npy
# Group the parts, map to the flange frame, thin out (3 mm cells); last argument ag105 (default) or ag95
uv run python scripts/ag_mesh/build.py $OUT 3 experiments/xr/gripper_mesh.npz ag105
```

The AG-105 STEP leaves most linkage parts unnamed, so `MODELS["ag105"]["roles"]` in `build.py` lists them
by the part numbers `tessellate_solids.py` prints. Model check: flange to fingertip 257.5 mm closed
(measured 257 ± 5 mm), 229.6 mm open, 145 mm between the pads open (measured 145-146 mm). The AG95 build
used `STEP=~/Downloads/AG-160-95-W-S_DH-Robotics-.step` and `ag95`.

Frame: the STEP's mount face centre is the flange origin (plus the adapter plate), its y axis (approach) the
flange z, its x axis (opening) the flange x. The proximal phalanx pivot and its joints
in `build.py` were read off the CAD by hand; the inner drive links are approximate.
