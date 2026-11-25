# Development Workflow

**Project map:** for the Kassow crate-loading pilot (orchestrator, VLAs, Jev, DAgger) start at `docs/architecture.md`.

**Always use `uv run`, not python**.

We've bundled common commands into a Makefile for convenience.

```sh
make format     # Format and lint
make test
```

Always run `make check` before committing. This runs formatting, linting,
and type checking. Do not commit code that fails type checking.

Before creating a PR, ensure all checks pass with `make test`.

## Station calibration (Kassow cell)

- **Camera calibrations** (intrinsics + hand-eye) are versioned in `rio/apps/kassow/calibration/`
  (`wrist.json`, `overview.json`, `jev.json`, keyed by RealSense serial). Use
  `rio.apps.kassow.camera_calibration.camera_calibration(serial)` or
  `EXPERIMENTS[name].calibrations()`; do not read `experiments/graph/calibration/handeye/` directly.
  After a new hand-eye fit, copy the accepted JSON over the packaged one.
- Current state: overview recalibrated 2026-11-25 (it had turned ~0.7° overnight), jev 2026-11-24
  (on `gap-insert`), wrist 2026-11-16. The `pick` overview
  camera (262522075082) has no calibration.
- ArUco id 3 (50 mm, `DICT_4X4_50`) is glued to the table; its `base_from_marker` in
  `wrist.json` is a fixed reference to check a camera without moving the arm.
- **Graph run: the table map is stale.** `experiments/graph/calibration/table/table_map.json`
  (2026-11-13) was built from the old jev calibration; the jev camera has since moved
  (2.6°, ≈25 mm), so image-to-robot positions are off by up to ≈3 cm. Do not use the graph run
  until it is rebuilt without arm motion:
  `uv run python -m rio.apps.kassow.graph.table_map --command handeye` (branch `graph-handeye`).

## Code style

- **When creating a new node, start from the node template.**
  - copy over `_template/template.py` to `submodule/my_module.py`
- **snake_case.py for file names and PascalCase for class names.**
  - `submodule/my_module.py` contains `MyModule` class.
  - avoid fully capitalized acronyms, `UsbCamera` (not `USBCamera`).
- **Prefix-first naming for discoverability (autocomplete).**
  - **Methods**: `add_shape_sphere()` (not `add_sphere_shape()`).
- **Method names are `snake_case`.**
- **Prefer nested classes when self-contained.**
  - If a helper type or an enum is only meaningful inside one parent class and doesn't need a public identity, define it as a nested class instead of creating a new top-level class/module.
- **Follow PEP 8 for Python code.**
- **Use modern Python type-hint syntax.**
  - Prefer PEP 604 unions: `x | y`, `x | None`. Do not use `typing.Union` or `typing.Optional`.
- **Use Google-style docstrings.**
  - Write clear, concise docstrings that explain what the function does, its parameters, and its return value.
  - Keep argument/return types in function annotations, not inline in docstrings.
  - In `Args:` entries, use `name: description` (not `name (Type): description`).
- **Avoid new required dependencies.** Strongly prefer not adding optional ones, use existing dependencies like numpy or stdlib.

## Commit and Pull Request Guidelines

Follow conventional commit message practices.
- Use clear, descriptive commit messages that explain what changed and why.
- Keep commits focused and atomic—one logical change per commit.
- Reference related issues in commit messages when applicable.

For detailed guidance on writing good commit messages and structuring pull requests, see [Apache Airflow's Pull Request Guidelines](https://github.com/apache/airflow/blob/main/AGENTS.md#pull-request-guidelines).