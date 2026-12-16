# Copyright (c) MyoSuite Authors. All rights reserved.
#
# This source code is licensed under the Apache 2 license found in the
# LICENSE file in the root directory of this source tree.
"""Tests for demographic and physiological anthropometric scaling."""

from __future__ import annotations

import numpy as np
import pytest

import myo_sim
from myo_sim.anthropometry import (
    DemographicAnthropometry,
    demographic_body_scales,
    demographic_strength_factor,
    scale_demographic,
)
from myo_sim.build.mass import audit_mass
from myo_sim.physics.muscle_strength import peak_force


def test_demographic_validation_rejects_out_of_range_inputs() -> None:
    with pytest.raises(ValueError, match="stature_m"):
        DemographicAnthropometry(stature_m=0.8)
    with pytest.raises(ValueError, match="mass_kg"):
        DemographicAnthropometry(mass_kg=250.0)
    with pytest.raises(ValueError, match="age_years"):
        DemographicAnthropometry(age_years=12.0)
    with pytest.raises(ValueError, match="sex"):
        DemographicAnthropometry(sex="invalid")  # type: ignore[arg-type]


def test_demographic_strength_factor_tracks_age_sex_and_mass() -> None:
    young_male = DemographicAnthropometry(stature_m=1.80, mass_kg=80.0, age_years=25.0, sex="male")
    older_male = DemographicAnthropometry(stature_m=1.80, mass_kg=80.0, age_years=70.0, sex="male")
    young_female = DemographicAnthropometry(stature_m=1.65, mass_kg=60.0, age_years=25.0, sex="female")

    s_ym = demographic_strength_factor(young_male)
    s_om = demographic_strength_factor(older_male)
    s_yf = demographic_strength_factor(young_female)

    assert s_ym > s_om > 0.35
    assert s_ym > s_yf > 0.35
    np.testing.assert_allclose(s_ym, 80.0 / 75.0, rtol=1e-9)


def test_scale_demographic_scales_geometry_mass_and_forces_cleanly() -> None:
    spec = myo_sim.load_spec("myoarms")
    ref_model = spec.copy().compile()
    ref_forces = peak_force(ref_model)

    small_older = DemographicAnthropometry(
        stature_m=1.56,
        mass_kg=54.0,
        age_years=68.0,
        sex="female",
        arm_span_ratio=0.99,
    )
    tall_young = DemographicAnthropometry(
        stature_m=1.90,
        mass_kg=92.0,
        age_years=26.0,
        sex="male",
        arm_span_ratio=1.03,
    )

    body_scales = demographic_body_scales(spec, small_older)
    assert body_scales["humerus_r"] < 1.0
    assert body_scales["humerus_r"] == pytest.approx(body_scales["humerus_l"])

    small_model = scale_demographic(spec, small_older).compile()
    tall_model = scale_demographic(spec, tall_young).compile()

    assert audit_mass(small_model)["triangle_violations"] == []
    assert audit_mass(tall_model)["triangle_violations"] == []
    assert small_model.body_mass.sum() < ref_model.body_mass.sum() < tall_model.body_mass.sum()

    small_forces = peak_force(small_model)
    tall_forces = peak_force(tall_model)
    assert np.all(small_forces < ref_forces)
    assert np.all(tall_forces > ref_forces)
