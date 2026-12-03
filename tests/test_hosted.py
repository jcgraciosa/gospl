"""
goSPL driven step by step by a host program (UW3_COUPLING.md).

Protects: `Model.advance` (one pass of the `runProcesses` loop, `_runStep`),
`setTectonics` (host rates take precedence over the YAML events) and the
linear-hillslope operator rebuilt when `dt` changes (`_hillDt`).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip(
    "gospl.tools.inputparser",
    reason="goSPL runtime deps (petsc4py / ruamel.yaml / scipy) not installed",
)

from conftest import _instantiate  # noqa: E402

pytestmark = [pytest.mark.contracts]


@pytest.mark.slow
def test_advance_reproduces_runProcesses():
    model = _instantiate("minimal.yml")
    try:
        model.runProcesses()
        reference = model.hGlobal.getArray().copy()
        tEnd = model.tNow
    finally:
        model.destroy()

    model = _instantiate("minimal.yml")
    try:
        steps = int(round((model.tEnd - model.tStart) / model.dt))
        for _ in range(steps):
            model.advance()
        assert model.tNow == tEnd
        assert np.array_equal(model.hGlobal.getArray(), reference)
        with pytest.raises(ValueError):
            model.advance()
    finally:
        model.destroy()


@pytest.mark.slow
def test_advance_rebuilds_the_hillslope_operator_for_a_new_dt():
    model = _instantiate("minimal.yml")
    try:
        model.advance(10.0)
        assert model._hillDt == 10.0
        model.advance(5.0)
        assert model._hillDt == 5.0 and model.tNow == model.tStart + 15.0
    finally:
        model.destroy()


@pytest.mark.slow
def test_setTectonics_overrides_the_yaml_events():
    # flat_advect.yml advects a ridge (YAML hdisp) with no erosion or diffusion
    model = _instantiate("flat_advect.yml")
    try:
        interior = np.setdiff1d(np.arange(len(model.glIDs)), model.idBorders)
        h0 = model.hGlobal.getArray().copy()
        rate = 1.0e-3
        model.setTectonics(uplift=np.full(len(model.glIDs), rate))
        model.advance()
        dh = model.hGlobal.getArray() - h0
        assert np.allclose(dh[interior], rate * model.dt, rtol=0.0, atol=1.0e-9)

        # an imposed velocity advects; advect() does it on demand, over its own dt
        model.setTectonics(velocity=np.tile([1.0e-2, 0.0, 0.0], (len(model.glIDs), 1)))
        h1 = model.hGlobal.getArray().copy()
        dt = model.dt
        model.advect(0.5 * dt)
        assert model._advDt == 0.5 * dt and model.dt == dt
        assert np.abs(model.hGlobal.getArray() - h1).max() > 1.0e-6
    finally:
        model.destroy()
