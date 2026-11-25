# Policies

Policies from other projects, kept here unchanged so a rollout and its code live in one repo.

| Folder | What | Source | Run with |
|---|---|---|---|
| `kassow_gap_policy_v5/` | GaP graph `insert_v2`, 5th version (default): v4 with the overview camera recalibrated 2026-11-25 14:46 | RoboSimStudio twin `kassow_sort_steckinlay`, received 2026-11-25 15:19 | `uv run python -m rio.apps.kassow.gap check\|look\|run` |
| `kassow_gap_policy_v4/` | GaP graph `insert_v2`, 4th version: wrist view pose, TCP 0.242 m (runs 6–7 of 2026-11-25 succeeded) | same, received 15:06 | `... run --package policies/kassow_gap_policy_v4/kassow_sort_steckinlay` |

Do not edit files in a policy folder: the policy is built in simulation and applied as is. Differences between
the simulation and the real cell are recorded for the policy's authors instead. The package's own
`real/` runner needs RoboSimStudio; `rio.apps.kassow.gap` runs the same graph on rio's drivers.
