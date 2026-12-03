"""Regression checks using original archives and live NOAA PSL (first run needs internet)."""
from datetime import date
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from climatelab.api import render
from climatelab.analogs import rank
from climatelab.grids import archive
from climatelab.models import Composite, Grid, Rank
from climatelab.products import product, check_forecast


def config(**changes):
    spec = dict(target="2020-01-01", horizon="month", baseline={"first":1991,"last":2010},
                members=[{"start":"2000-01-01","weight":1},{"start":"2005-01-01","weight":3}])
    return Composite.model_validate({**spec, **changes})


def test_real_standardization():
    cfg = config(kind="standardized")
    fields = archive(Grid())
    january = fields.sel(time=fields.time.dt.month==1)
    baseline = january.sel(time=slice("1991","2010"))
    expected = ((january.sel(time="2000-01-01")+3*january.sel(time="2005-01-01"))/4
                -baseline.mean("time"))/baseline.std("time",ddof=1)
    actual, _ = product(cfg)
    np.testing.assert_allclose(actual.values,expected.values,atol=.001)


def test_map_sensitivity_and_png():
    cfg = config()
    grid, _ = product(cfg)
    for change in [dict(baseline={"first":1980,"last":1990}),dict(source="r2"),
                   dict(members=[{"start":"2000-01-01","weight":3},{"start":"2005-01-01","weight":1}]),
                   dict(members=[{"start":"1980-01-01"}]),
                   dict(target="2020-02-01",members=[{"start":"2000-02-01"},{"start":"2005-02-01","weight":3}])]:
        assert not np.allclose(grid.values,product(config(**change))[0].values)
    meta, image = render(cfg)
    with Image.open(BytesIO(image)) as picture:
        assert picture.size==(1350,1080) and "Source" in picture.info
    assert meta["cells"]==grid.size


def test_all_map_statistics():
    for kind in ["actual","climatology","standardized","anomaly","spread","probability","percentile",
                 "comparison","relative","percent","accumulation"]:
        opts = dict(kind=kind,field="rain",threshold=50,other={"first":1971,"last":1990})
        v,_=product(config(**opts))
        assert np.isfinite(v.values).all()
        if kind in ["probability","percentile"]:
            assert 0<=v.min()<=v.max()<=100


def test_rank_and_cutoff():
    cfg=Rank(issue=date(2018,5,1),target=date(2018,6,1),archive={"first":1970,"last":2017},
             horizon="month",indices={"AO":1,"NINO34":0},count=5)
    rows=rank(cfg)["rows"]
    assert len(rows)==5 and all("NINO34" not in r["components"] for r in rows)
    changed=rank(cfg.model_copy(update={"indices":{"AO":0.1,"NINO34":5}}))["rows"]
    assert [r["start"] for r in rows]!=[r["start"] for r in changed]
    assert sum(r["weight"] for r in rows)==pytest.approx(1)
    with pytest.raises(ValueError):
        check_forecast(config(),date(2000,1,1))


def test_skill_applies_only_to_the_validated_forecast():
    from climatelab.api import Forecast, forecast
    from climatelab.models import Verification
    from climatelab.verification import verify

    experiment = Rank(issue="2025-01-01",target="2025-02-01",horizon="month",
                      indices={"AO":1},archive={"first":1950,"last":1978},count=6)
    request = Verification(experiment=experiment,grid=Grid(),baseline={"first":1950,"last":1978},
                           calibration={"first":1981,"last":1992},testing={"first":2000,"last":2010},months=[2])
    report=verify(request)
    assert report["test"][report["selected"]]["n"] == len(report["cases"])
    selected = report["settings"]
    members = [] if selected is None else [
        {"start":r["start"],"weight":r["weight"]} for r in rank(Rank.model_validate(selected))["rows"]]
    cfg=config(target=experiment.target,members=members,baseline=request.baseline,kind="actual",
               blend=0 if selected else 1)
    payload=Forecast(issue=experiment.issue,product=cfg,evidence=report["id"])
    assert forecast(payload)["historical_skill"] == report["test"][report["selected"]]
    cfg.members=[config().members[0]]
    cfg.blend=.3
    assert forecast(payload)["historical_skill"] is None
