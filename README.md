<p align="center">
  <a href="https://github.com/astral-sh/uv">
  <img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json" /></a>
  <a href="https://github.com/astral-sh/ruff">
  <img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" /></a>
  <a href="https://github.com/astral-sh/ty">
  <img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json" /></a>
</p>

# RIO: Kassow crate-loading pilot

This repository extends RIO with a Kassow + Vive + AG-105 application: demonstration recording, π₀.₅ fine-tuning and serving, human-guided corrections (HG-DAgger), and a Jev-driven orchestrator with alarm-aware restart for a crate-loading pilot at the Juárez plant. Work in progress.

**New here?** Read [docs/architecture.md](docs/architecture.md) first: it maps every concept of the pilot case study to a module. The hands-on guide is [docs/workflow/pi05_kassow_pipeline.md](docs/workflow/pi05_kassow_pipeline.md); the application code is in [rio/apps/kassow/](rio/apps/kassow/).

## About RIO

RIO: flexible real-time Robot I/O for cross-embodiment robot learning.

This project provides a Python-based interface to use different robot arms (Franka, Kinova, Universal Robots, UFACTORY, SO100, ...), grippers, cameras, and teleop interfaces, with built-in support for data collection, teleoperation, and Vision-Language-Action (VLA) policy deployment.

## Setup

Tested on Ubuntu 22.04 LTS with an optional real-time kernel patch. See [the Ubuntu setup guide](docs/setup-tutorials/ubuntu.md).

```bash
git clone https://github.com/robot-i-o/rio.git
cd rio
uv sync --frozen --python 3.12 --group dev
make check
make test
```

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) from its official distribution first.
Clone [rio-hw](https://github.com/mhess840/rio-hw) (branch `kassow-hand`) next to this repository (`../rio-hw`); uv
installs that checkout editable, so RIO always runs its current state. CI checks out the newest commit of the repo and
branch named in `pyproject.toml`. No CUDA is needed. `make test` excludes
physical-hardware, GPU tests, and optional all-backend benchmarks; `make test-pi` runs the same selection with
LeRobot/Torch installed. Symlink tests report explicit skips on Windows
without Developer Mode. `make check` checks lint, formatting, and types without modifying files; `make format`
applies formatting fixes. Type checking covers the RIO package, including the Kassow application in `rio/apps/kassow`.

Kassow/Vive/RealSense hardware and policy dependencies are opt-in. On the station use

```bash
make sync-station    # uv sync --frozen --python 3.12 --extra kassow --group pi --group dev
make smoke-station   # loads every hardware package and parses the Kassow URDF, no hardware opened
```

A plain `uv sync --group dev` removes the hardware packages again.

`uv sync` and `uv run` keep using `../rio-hw`, so the Python driver always matches the `_kord_bridge` built from the
same checkout. Recordings and rollouts store the rio/rio-hw commits and the bridge hash. A warning appears when `../rio-hw` has
uncommitted changes or is behind its upstream branch (as of the last `git fetch`). Rebuild the native Kassow bridge after rio-hw changes
(`bash scripts/setup/kord_bridge.sh`) and run the read-only station preflight
(`pytest -m hardware rio/_tests/test_station_preflight.py`) before supervised robot use. Windows supports the
hardware-free tests, but the resident daemon requires POSIX locking and the complete station targets Linux.

## Documentation

Build and browse the docs locally at http://localhost:8000:

```bash
uv sync --frozen --group docs
uv run mkdocs serve
```

## Video recording of rollouts

`rio/data/video_record.py` (`CameraVideoRecorder`) records a camera of a running station to an MP4 file
(ffmpeg, 15 fps) next to a policy rollout; it was used for the WAM study recordings on 2026-11-24. The hook in
`rio/policies/serve.py` (`--record-video`, `--record-camera`, `_video_recorder`) is **commented out**, marked
`VIDEO-RECORD`: the recording thread polls the camera and encodes on the station computer, and we do not want
that extra load on the cameras and the control loop in normal runs. To use it again, uncomment the
`VIDEO-RECORD` lines in `serve.py`; the recorder and its test (`rio/_tests/test_video_record.py`) stay active.

## Citation

If you use RIO in your research, please cite our paper:

```bibtex
@inproceedings{ortega-kral_rio_2026,
  author    = {Pablo Ortega-Kral and Eliot Xing and Arthur Bucker and Vernon Luk and
               Junseo Kim and Owen Kwon and Angchen Xie and Nikhil Sobanbabu and
               Yifu Yuan and Megan Lee and Deepam Ameria and Bhaswanth Ayapilla and
               Jaycie Bussell and Guanya Shi and Jonathan Francis and Jean Oh},
  title     = {RIO: Flexible Real-Time Robot I/O for Cross-Embodiment Robot Learning},
  booktitle = {Robotics: Science and Systems (RSS)},
  year      = {2026},
  eprint    = {arXiv:2605.11564},
}
```
