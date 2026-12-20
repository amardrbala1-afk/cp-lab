import json

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from fastapi.testclient import TestClient

from climatelab import indices
from climatelab.analogs import coverage, rank
from climatelab.api import app
from climatelab.models import Rank
from climatelab.prefetch import inspect


@pytest.fixture(autouse=True)
def local(monkeypatch, tmp_path):
    monkeypatch.setenv("CPLAB_CACHE", str(tmp_path))
    monkeypatch.delenv("CPLAB_INDEX_FORECASTS", raising=False)


def setup(**extra):
    return Rank.model_validate(dict(issue="2026-12-20", target="2027-01-01", horizon="month",
                                    archive={"first": 1979, "last": 2025},
                                    indices={"AO": 1, "NAO": 1, "PNA": 1, "PDO": 1}) | extra)


def test_coverage_and_explicit_correction():
    config = setup()
    info = coverage(config)
    assert info["suggested"] == {"lag": 1, "month_lag": 1}
    assert info["rows"][0]["missing"] == ["2026-12-19"]
    assert config.lag == config.month_lag == 0
    with pytest.raises(ValueError, match="2026-12-19"):
        rank(config)
    fixed = setup(**info["suggested"])
    assert coverage(fixed)["ready"]
    result = rank(fixed)
    assert len(result["rows"]) == 8
    assert sum(x["weight"] for x in result["rows"]) == pytest.approx(1)
    assert all(x["start"] < "2026-12-20" for x in result["rows"])


def test_internal_gap_common_lag_and_leap_day():
    cfg = setup(issue="2024-03-01", target="2024-04-01", archive={"first":1980,"last":2022},
                indices={"A":1,"B":1,"ignored":0}, daily_window=3)
    dates = pd.date_range("2024-02-01", "2024-02-29")
    data = {k:indices._regular(k, dates, np.ones(len(dates)), True, "test") for k in "AB"}
    data["A"].loc["2024-02-28"] = np.nan
    data["B"].loc["2024-02-25"] = np.nan
    info = coverage(cfg, data)
    assert info["rows"][0]["last"] == "2024-02-29"
    assert info["suggested"] == {"lag":5}
    assert coverage(cfg.model_copy(update={"lag":5}), data)["ready"]


def test_no_silent_substitution():
    report = coverage(setup(indices={"AMO":1}))
    assert report["suggested"] == {"month_lag":None}
    assert not report["ready"]
    with pytest.raises(ValueError, match="معروفة"):
        indices.refresh_indices(["invalid"])


def test_rejected_update_preserves_cache(monkeypatch):
    folder = indices._cache()
    folder.mkdir(parents=True)
    old = indices.load_indices()["AO"]
    path = folder / "AO.json"
    original = json.dumps(indices._record(old))
    path.write_text(original)
    broken = old.copy()
    broken.iloc[-5] = np.nan
    monkeypatch.setattr(indices, "_retrieve", lambda *args: {"AO":broken})
    result = indices._update("AO", folder, None)
    assert result["status"] == "error"
    assert path.read_text() == original


@pytest.mark.parametrize("payload", ["{", '{"start":"2010-01-01","daily":true,"source":"old","values":[1,2]}'])
def test_corrupt_or_short_snapshot_falls_back(payload):
    folder = indices._cache()
    folder.mkdir(parents=True)
    (folder / "AO.json").write_text(payload)
    series = indices.load_indices()["AO"]
    assert str(series.index[-1].date()) == "2026-12-18"
    assert series.attrs["warning"]


def test_server_catalog_and_missing():
    with TestClient(app) as client:
        cat = client.get("/api/catalog").json()["indices"]
        assert cat["PNA"]["missing"] == 2 and cat["RMM1"]["missing"] == 290
        cfg = setup().model_dump(mode="json")
        assert client.post("/api/indices/coverage", json=cfg).json()["suggested"]["lag"] == 1
        cfg["indices"] = {"missing":1}
        assert client.post("/api/indices/coverage", json=cfg).status_code == 422


def test_grid_checks():
    times = pd.date_range("2020-01-01", periods=3, freq="MS")
    data = xr.DataArray(np.ones((3, 2, 2)), dims=["time","lat","lon"],coords={"time":times},
                        attrs={"source":"fixture", "units":"m"})
    assert inspect(data,None,"r1")["steps"] == 3
    with pytest.raises(ValueError):
        inspect(data.isel(time=[0,2]),None,"r1")
    data.values[1,:,:] = np.nan
    with pytest.raises(ValueError):
        inspect(data,None,"r1")


def test_grid_offline_and_atomic_rejection(monkeypatch, tmp_path):
    from climatelab import grids
    from climatelab.models import Grid

    monkeypatch.setattr(grids, "CACHE", tmp_path)
    monkeypatch.delenv("CPLAB_NOAA_OFFLINE", raising=False)
    data = dict(time=pd.date_range("2000-01-01", periods=4, freq="MS").values,
                lat=[10, 20], lon=[30, 40], values=np.ones((4, 2, 2)), unit="m", source="test")
    monkeypatch.setattr(grids, "_fetch", lambda *a: data)
    grid = Grid(field="hgt",level=500)
    grids.archive(grid)
    path = grids.archive_path(grid)
    original = path.read_bytes()
    data["values"][1,1,0] = np.nan
    monkeypatch.setattr(grids.time, "time", lambda: 1e11)
    with pytest.raises(ValueError, match="قياسات"):
        grids.archive(grid)
    assert path.read_bytes() == original
    monkeypatch.setenv("CPLAB_NOAA_OFFLINE", "1")
    assert grids.archive(grid).values[1,1,0] == 1
    with pytest.raises(ValueError, match="محلياً"):
        grids.archive(grid, 2008)


def test_clean_offline_monthly_archive(monkeypatch, tmp_path):
    from climatelab import grids
    from climatelab.models import Grid
    monkeypatch.setenv("CPLAB_NOAA_OFFLINE","1")
    monkeypatch.setattr(grids,"CACHE",tmp_path)
    for record in grids.regional_manifest().values():
        cfg = Grid.model_validate(record["grid"])
        data = grids.archive(cfg)
        assert inspect(data, None, cfg.source)["steps"] == record["steps"]
        assert data.shape == tuple(record["shape"])
    with pytest.raises(ValueError, match="محلياً"):
        grids.archive(Grid(bounds=(10,30,35,55)))
