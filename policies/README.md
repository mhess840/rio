# Policies

Policies from other projects, kept here unchanged so a rollout and its code live in one repo.

| Folder | What | Source | Run with |
|---|---|---|---|
| `kassow_gap_policy/` | GaP graph `insert_v2`: fan carton from the tray into crate bay 1 (RGB + SAM 3.1) | RoboSimStudio twin `kassow_sort_steckinlay`, received 2026-11-25 | `uv run python -m rio.apps.kassow.gap check\|look\|run` |

Do not edit files in a policy folder: the policy is built in simulation and applied as is. Differences between
the simulation and the real cell are recorded for the policy's authors instead. The package's own
`real/` runner needs RoboSimStudio; `rio.apps.kassow.gap` runs the same graph on rio's drivers.
