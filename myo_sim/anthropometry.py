# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Demographic and physiological anthropometric scaling built on ``scale_spec`` and ``muscle_strength``.

Maps subject stature, body mass, age, sex, and body-proportion ratios into per-segment
scale factors for :func:`myo_sim.scaling.scale_spec` and physiological active/passive
muscle peak-force factors via :func:`myo_sim.physics.muscle_strength.scale_muscle_strength_spec`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import mujoco

from myo_sim.physics.muscle_strength import (
    scale_muscle_strength_spec,
    strength_factor_from_body_mass,
)
from myo_sim.scaling import inherited_scales, scale_spec

Sex = Literal["female", "male", "neutral"]

REFERENCE_STATURE_M = 1.70
REFERENCE_MASS_KG = 75.0
REFERENCE_SITTING_RATIO = 0.525
REFERENCE_ARM_SPAN_RATIO = 1.01

_UPPER_SEGMENTS = (
    "clavicle_l",
    "clavicle_r",
    "humerus_l",
    "humerus_r",
    "ulna_l",
    "ulna_r",
    "lunate_l",
    "lunate_r",
)
_LOWER_SEGMENTS = (
    "femur_l",
    "femur_r",
    "tibia_l",
    "tibia_r",
    "talus_l",
    "talus_r",
)
_AXIAL_SEGMENTS = ("pelvis", "sacrum", "torso")


@dataclass(frozen=True)
class DemographicAnthropometry:
    """Subject demographic and anthropometric parameters.

    Attributes:
        stature_m: Standing height [m] in ``[1.20, 2.20]``.
        mass_kg: Total body mass [kg] in ``[30.0, 180.0]``.
        age_years: Chronological age [years] in ``[18.0, 95.0]``.
        sex: Biological/physiological strength reference cohort (``"female"``, ``"male"``, or ``"neutral"``).
        sitting_height_ratio: Sitting-height to stature ratio (default ``0.525``).
        arm_span_ratio: Arm-span to stature ratio (default ``1.01``).
        strength_multiplier: Optional subject-specific strength multiplier (> 0).
    """

    stature_m: float = REFERENCE_STATURE_M
    mass_kg: float = REFERENCE_MASS_KG
    age_years: float = 30.0
    sex: Sex = "neutral"
    sitting_height_ratio: float = REFERENCE_SITTING_RATIO
    arm_span_ratio: float = REFERENCE_ARM_SPAN_RATIO
    strength_multiplier: float = 1.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.stature_m) and 1.20 <= self.stature_m <= 2.20):
            raise ValueError(f"stature_m must lie in [1.20, 2.20], got {self.stature_m}")
        if not (math.isfinite(self.mass_kg) and 30.0 <= self.mass_kg <= 180.0):
            raise ValueError(f"mass_kg must lie in [30.0, 180.0], got {self.mass_kg}")
        if not (math.isfinite(self.age_years) and 18.0 <= self.age_years <= 95.0):
            raise ValueError(f"age_years must lie in [18.0, 95.0], got {self.age_years}")
        if self.sex not in ("female", "male", "neutral"):
            raise ValueError(f"sex must be 'female', 'male', or 'neutral', got {self.sex!r}")
        if not (math.isfinite(self.sitting_height_ratio) and 0.44 <= self.sitting_height_ratio <= 0.62):
            raise ValueError(f"sitting_height_ratio must lie in [0.44, 0.62], got {self.sitting_height_ratio}")
        if not (math.isfinite(self.arm_span_ratio) and 0.88 <= self.arm_span_ratio <= 1.15):
            raise ValueError(f"arm_span_ratio must lie in [0.88, 1.15], got {self.arm_span_ratio}")
        if not (math.isfinite(self.strength_multiplier) and self.strength_multiplier > 0.0):
            raise ValueError(f"strength_multiplier must be positive and finite, got {self.strength_multiplier}")


def demographic_body_scales(spec: mujoco.MjSpec, profile: DemographicAnthropometry) -> dict[str, float]:
    """Compute segment scale factors present in ``spec`` for ``profile``."""
    stature_ratio = profile.stature_m / REFERENCE_STATURE_M
    trunk_factor = stature_ratio * (profile.sitting_height_ratio / REFERENCE_SITTING_RATIO)
    leg_ratio = (1.0 - profile.sitting_height_ratio) / (1.0 - REFERENCE_SITTING_RATIO)
    leg_factor = stature_ratio * leg_ratio
    arm_factor = stature_ratio * (profile.arm_span_ratio / REFERENCE_ARM_SPAN_RATIO)

    present = {b.name for b in spec.bodies if b.name and b.name != "world"}
    seeds: dict[str, float] = {}
    for name in _AXIAL_SEGMENTS:
        if name in present:
            seeds[name] = float(trunk_factor)
    for name in _LOWER_SEGMENTS:
        if name in present:
            seeds[name] = float(leg_factor)
    for name in _UPPER_SEGMENTS:
        if name in present:
            seeds[name] = float(arm_factor)

    if not seeds:
        return {name: float(stature_ratio) for name in sorted(present)}
    return inherited_scales(spec, seeds)


def demographic_strength_factor(
    profile: DemographicAnthropometry,
    *,
    reference_mass_kg: float = REFERENCE_MASS_KG,
) -> float:
    """Compute physiological peak-force scale combining mass allometry, age sarcopenia, and sex."""
    mass_factor = strength_factor_from_body_mass(profile.mass_kg, reference_mass_kg)
    age = profile.age_years
    if age <= 30.0:
        age_factor = 1.0
    elif age <= 60.0:
        age_factor = 1.0 - 0.008 * (age - 30.0)
    else:
        age_factor = (1.0 - 0.008 * 30.0) - 0.014 * (age - 60.0)
    age_factor = max(age_factor, 0.35)

    sex_factor = {"male": 1.0, "neutral": 0.875, "female": 0.75}[profile.sex]
    return float(mass_factor * age_factor * sex_factor * profile.strength_multiplier)


def scale_demographic(
    spec: mujoco.MjSpec,
    profile: DemographicAnthropometry,
    *,
    apply_total_mass: bool = True,
) -> mujoco.MjSpec:
    """Return a scaled copy of ``spec`` matching ``profile``'s geometry, mass, and muscle strength."""
    ref_model = spec.copy().compile()
    ref_total_mass = float(ref_model.body_mass.sum())
    has_full_body = spec.body("pelvis") is not None and spec.body("torso") is not None
    stature_ratio = profile.stature_m / REFERENCE_STATURE_M

    if apply_total_mass and ref_total_mass > 0.0:
        if has_full_body:
            target_mass: float | None = profile.mass_kg
        else:
            target_mass = ref_total_mass * (profile.mass_kg / REFERENCE_MASS_KG)
    else:
        target_mass = None

    scales = demographic_body_scales(spec, profile)
    if not scales:
        scales = {b.name: stature_ratio for b in spec.bodies if b.name and b.name != "world"}

    scaled = scale_spec(spec, scales, total_mass=target_mass)
    strength = demographic_strength_factor(profile, reference_mass_kg=REFERENCE_MASS_KG)
    scale_muscle_strength_spec(scaled, strength)
    return scaled
