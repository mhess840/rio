# SPDX-FileCopyrightText: 2026 RIO Developers
# SPDX-License-Identifier: Apache-2.0

"""The gripper on the Kassow cell: a DH Robotics AG-105-145 on a 22 mm stack (17 mm spacers + 5 mm camera bracket).

Until 2026-12-18 rio, the GaP twin and the RL sim took it for an AG-160-95 ("AG95", 95 mm stroke). rio drives
it with an opening of 0 (shut) to 1 (open), the driver's 0..1000 per mille; the distance between the finger pads is
not linear in it (caliper, 2026-12-18: 148 per mille is 26 mm, 705 per mille 110 mm, not 21 and 102).

Policy packages declare the gripper they were trained with (RL: ``GRIPPER_MODEL`` in ``policy.py``; GaP:
``gripper.model`` in ``assets/scene.json``). :class:`PolicyGripper` turns their jaw widths into openings: real
metres for an AG-105 package, the old ``width / 0.095`` for an AG95 package (or one that declares nothing), so the
students and graphs run so far behave exactly as before.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MODEL = "AG-105-145"
"""DH Robotics part number of the mounted gripper."""
STROKE_M = 0.145
"""Datasheet stroke: pad distance fully open."""
ADAPTER_PLATE_M = 0.022
"""Spacers and camera bracket between the Kassow flange and the gripper (operator, 2026-12-18)."""
FINGERTIP_FROM_FLANGE_M = (0.2575, 0.2296)
"""Flange to fingertip, shut and open (STEP model plus stack; caliper 257 ± 5 mm shut, 2026-12-18)."""
PAD_LENGTH_M = 0.034
"""Finger pad length along the approach axis (datasheet)."""

_OPENINGS = (0.0, 0.148, 0.263, 0.421, 0.547, 0.705, 1.0)
_WIDTHS_M = (0.0, 0.026, 0.044, 0.069, 0.088, 0.110, 0.1455)
"""Pad distance against the opening, caliper 2026-12-18 (inner pad faces, +-1 mm)."""

LEGACY_AG95_STROKE_M = 0.095
"""Jaw distance at opening 1 that AG95 packages assume (``width_m / 0.095``)."""


def width_m(opening: float) -> float:
    """Measured distance between the finger pads (m) at ``opening`` (0 shut .. 1 open)."""
    return float(np.interp(np.clip(opening, 0.0, 1.0), _OPENINGS, _WIDTHS_M))


def opening_for_width(width: float) -> float:
    """The opening (0..1) that puts the finger pads ``width`` (m) apart, clipped to the stroke."""
    return float(np.interp(width, _WIDTHS_M, _OPENINGS))


@dataclass(frozen=True)
class PolicyGripper:
    """How a policy package's jaw widths map to the mounted gripper's opening.

    Attributes:
        model: The gripper the package declares (or a note that it declares none).
        legacy_ag95: The package was trained with the 95 mm AG95 model: its widths are ``opening * 0.095``.
    """

    model: str
    legacy_ag95: bool

    @classmethod
    def from_model(cls, model: str | None) -> PolicyGripper:
        """The mapping for a package's declared gripper; None (nothing declared) is an AG95 package.

        Raises:
            ValueError: The package names a gripper that is neither the AG-105 nor the AG95.
        """
        if model is None:
            return cls("AG-160-95 (the package declares no gripper)", legacy_ag95=True)
        key = "".join(c for c in model.upper() if c.isalnum())
        if "AG105" in key:
            return cls(model, legacy_ag95=False)
        if "AG95" in key or "AG16095" in key:
            return cls(model, legacy_ag95=True)
        raise ValueError(f"the package's gripper {model!r} is neither the mounted {MODEL} nor the old AG95 model")

    @property
    def full_open_m(self) -> float:
        """The package's jaw width at opening 1."""
        return LEGACY_AG95_STROKE_M if self.legacy_ag95 else width_m(1.0)

    def opening(self, width: float) -> float:
        """Opening (0..1) to send for the package's jaw width ``width`` (m)."""
        if self.legacy_ag95:
            return float(np.clip(width / LEGACY_AG95_STROKE_M, 0.0, 1.0))
        return opening_for_width(width)

    def width(self, opening: float) -> float:
        """The package's jaw width (m) for a measured or commanded ``opening``."""
        if self.legacy_ag95:
            return float(np.clip(opening, 0.0, 1.0)) * LEGACY_AG95_STROKE_M
        return width_m(opening)

    def describe(self) -> dict:
        """For run manifests."""
        return {"mounted": MODEL, "package": self.model, "legacy_ag95_widths": self.legacy_ag95}
