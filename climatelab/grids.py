"""Raw grid access. Only observations and coordinates are cached, never rendered maps."""
import hashlib
import json
import os
import time
from datetime import date
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import RLock

import numpy as np
import pandas as pd
import requests
import xarray as xr
from filelock import FileLock
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .models import Grid, PRESSURE

BASE = "https://psl.noaa.gov/thredds/dodsC/Datasets/"
NOAA_FIELDS = {"hgt", "air", "uwnd", "vwnd", "shum", "rhum", "t2m", "slp", "rain", "snow"}
CACHE = Path(os.getenv("CPLAB_CACHE", ".cache/cplab"))
# netCDF-C builds need external serialization for local third-party readers.
LOCAL_LOCK = RLock()


def capabilities():
    from .local_archive import local_fields, local_sources
    from .weatherbench import SUPPORTED
    return {"r1": sorted(NOAA_FIELDS), "r2": sorted(NOAA_FIELDS - {"shum"}),
            "ersst": ["sst"], "wb2": sorted(SUPPORTED),
            **{key: sorted(local_fields(key)) for key in local_sources()}}


def locator(grid, year):
    monthly = year is None
    field = grid.field
    if grid.source == "ersst" and field == "sst" and monthly:
        return "noaa.ersst.v5/sst.mnmean.nc", "sst"
    if grid.source not in {"r1", "r2"} or field not in NOAA_FIELDS or grid.source == "r2" and field == "shum":
        raise ValueError("هذه المجموعة لا توفر الحقل أو التواتر المحدد")
    r1 = grid.source == "r1"
    collection = "ncep.reanalysis" if r1 else "ncep.reanalysis2"
    if monthly:
        collection += ".derived"
    elif r1:
        collection += ".dailyavgs"
    group = "pressure" if field in PRESSURE else "surface"
    var = {"rain": "prate", "snow": "weasd", "slp": "slp" if r1 else "mslp", "t2m": "air"}.get(field, field)
    name = var
    if field in {"rain", "snow", "t2m"}:
        group = "surface_gauss" if r1 else "gaussian_grid"
        name += ".2m" if field == "t2m" else ".sfc"
        if not monthly:
            name += ".gauss"
    suffix = "mon.mean" if monthly else str(year)
    return f"{collection}/{group}/{name}.{suffix}.nc", var


def native_unit(values, field, unit):
    u = unit.lower().replace(" ", "").replace("**", "^")
    if field in {"t2m", "air", "sst"}:
        if u in {"degk", "k", "kelvin"}:
            return values - 273.15, "°C"
        if u in {"degc", "c", "degree_c", "degrees_c", "degree_celsius", "degrees_celsius"}:
            return values, "°C"
    if field == "slp":
        if u in {"pa", "pascals"}:
            return values / 100, "hPa"
        if u in {"millibar", "millibars", "mb", "hpa"}:
            return values, "hPa"
    if field == "rain" and u in {"kg/m^2/s", "kg/m2/s", "kgm-2s-1", "kgm^-2s^-1"}:
        return values * 86400, "mm/day"
    if field == "snow" and u in {"kg/m^2", "kg/m2", "kgm-2"}:
        return values, "mm"
    if field == "shum" and u in {"kg/kg", "kgkg-1"}:
        return values, "kg/kg"
    if field == "rhum" and u in {"%", "percent"}:
        return values, "%"
    if field in {"uwnd", "vwnd"} and u in {"m/s", "ms-1", "ms^-1"}:
        return values, "m/s"
    if field == "hgt" and u in {"m", "gpm", "meters"}:
        return values, "m"
    raise ValueError(f"وحدة غير معتمدة للحقل {field}: {unit}")


def _runs(indices):
    return np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)


def _fetch(grid, year):
    path, variable = locator(grid, year)
    west, east, south, north = grid.bounds
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=Retry(total=2, backoff_factor=1,
                      status_forcelist=[429, 502, 503, 504])))
        with xr.open_dataset(BASE + path, engine="pydap", decode_timedelta=False,
                             backend_kwargs={"timeout": 90, "session": session}) as ds:
            field = ds[variable]
            if "level" in field.dims:
                if grid.level is None and field.sizes["level"] == 1:
                    field = field.isel(level=0)
                elif grid.level in field.level.values:
                    field = field.sel(level=grid.level)
                else:
                    raise ValueError(f"المستوى غير متاح. المستويات: {field.level.values.tolist()}")
            lon = (field.lon.values + 180) % 360 - 180
            lat = field.lat.values
            xx = np.flatnonzero((lon >= west) & (lon <= east))
            yy = np.flatnonzero((lat >= south) & (lat <= north))
            if len(xx) < 2 or len(yy) < 2:
                raise ValueError("المجال أصغر من شبكة المصدر")
            tiles = []
            for indices in _runs(xx):
                tile = field.isel(lon=slice(indices[0], indices[-1]+1, grid.stride),
                                  lat=slice(yy[0], yy[-1]+1, grid.stride))
                # Use contiguous slices for DAP2 instead of loading a global array per index.
                size = max(1, 900000 // (tile.sizes["lat"] * tile.sizes["lon"]))
                pieces = [tile.isel(time=slice(t, t+size)).load() for t in range(0, tile.sizes["time"], size)]
                tiles.append(xr.concat(pieces, dim="time"))
            data = xr.concat(tiles, dim="lon").transpose("time", "lat", "lon")
            data = data.assign_coords(lon=(data.lon + 180) % 360 - 180).sortby("lon").sortby("lat")
            if min(data.sizes["lon"], data.sizes["lat"]) < 2:
                raise ValueError("دقة أخذ العينات واسعة لهذا المجال")
            values, unit = native_unit(data.values, grid.field, field.attrs.get("units", ""))
            return dict(values=values.astype("float32"), time=data.time.values.astype("datetime64[ns]"),
                        lat=data.lat.values, lon=data.lon.values, unit=unit, source=BASE+path)


@lru_cache(maxsize=12)
def _read(path, mtime):
    with np.load(path, allow_pickle=False) as f:
        return xr.DataArray(f["values"], dims=("time", "lat", "lon"),
                            coords={k: f[k] for k in ("time", "lat", "lon")},
                            attrs={"units": str(f["unit"]), "source": str(f["source"])})


def archive_path(grid: Grid, year=None):
    bounds = [int(x) if float(x).is_integer() else x for x in grid.bounds]
    key = json.dumps([3, grid.source, grid.field, grid.level, bounds, grid.stride, year])
    return CACHE / "noaa" / (hashlib.sha256(key.encode()).hexdigest()+".npz")


def _check_replacement(path, raw):
    times = pd.DatetimeIndex(raw["time"])
    values = raw["values"]
    if times.empty or times.hasnans or times.has_duplicates or not times.is_monotonic_increasing:
        raise ValueError("محور الزمن فارغ أو مكرر أو غير مرتب")
    if values.shape != (len(times), len(raw["lat"]), len(raw["lon"])):
        raise ValueError("أبعاد الشبكة لا تطابق المحاور")
    if not np.isfinite(values).any(axis=(1,2)).all():
        raise ValueError("توجد فترة بلا قياسات في المجال")
    if path.exists():
        old = _read(str(path), path.stat().st_mtime_ns)
        if (old.attrs["units"] != raw["unit"] or not np.array_equal(old.lat.values, raw["lat"])
                or not np.array_equal(old.lon.values, raw["lon"])):
            raise ValueError("تغيّرت شبكة المصدر أو وحداته. احتُفظ بالأرشيف السابق")
        positions = times.get_indexer(old.time.values)
        if (positions < 0).any():
            raise ValueError("فقد التحديث تواريخ سابقة")
        for offset in range(0,len(positions),32):
            sl = slice(offset,offset+32)
            if (np.isfinite(old.values[sl]) & ~np.isfinite(values[positions[sl]])).any():
                raise ValueError("فقد التحديث قياسات سابقة")


@lru_cache(maxsize=1)
def regional_manifest():
    return json.loads((Path(__file__).parent / "assets/levant/manifest.json").read_text())


@lru_cache(maxsize=6)
def _regional(name):
    record = regional_manifest().get(name)
    if not record:
        raise ValueError("الشبكة غير متوفرة محلياً لهذا الحقل أو الفترة أو المجال")
    path = Path(__file__).parent / "assets/levant" / record["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("ملف الشبكة الإقليمية تالف")
    return _read(str(path), path.stat().st_mtime_ns)


def archive(grid: Grid, year=None):
    path = archive_path(grid, year)
    directory = path.parent
    if os.getenv("CPLAB_NOAA_OFFLINE") == "1":
        if not path.exists():
            return _regional(path.name)
        return _read(str(path), path.stat().st_mtime_ns)
    directory.mkdir(parents=True, exist_ok=True)
    ttl = 86400 if year is None or year >= date.today().year - 1 else float("inf")
    with FileLock(str(path)+".lock", timeout=600):
        if not path.exists() or time.time() - path.stat().st_mtime > ttl:
            raw = _fetch(grid, year)
            _check_replacement(path, raw)
            with NamedTemporaryFile(dir=directory, delete=False) as tmp:
                try:
                    np.savez_compressed(tmp, **raw)
                    tmp.close()
                    os.replace(tmp.name, path)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
        return _read(str(path), path.stat().st_mtime_ns)


def daily_cube(grid, start, end):
    if grid.source not in {"r1", "r2"}:
        # Other adapters validate the full native sampling interval per day.
        days = pd.date_range(start, end, freq="D")
        result = [period(grid, day.date(), day.date(), monthly=False) for day in days]
        return xr.concat(result, dim=pd.Index(days, name="time"))
    cubes = [archive(grid, y).sel(time=slice(str(start), str(end))) for y in range(start.year, end.year+1)]
    data = xr.concat(cubes, dim="time") if len(cubes) > 1 else cubes[0]
    days = pd.date_range(start, end, freq="D")
    times = pd.DatetimeIndex(data.time.values)
    if times.empty or times.has_duplicates:
        raise ValueError("سجل يومي فارغ أو مكرر")
    if grid.source == "r2":
        if not times.equals(pd.date_range(start, periods=len(days)*4, freq="6h")):
            raise ValueError("سجل R2 دون أربع رصدات لكل يوم")
        data = data.resample(time="1D").mean(skipna=False, keep_attrs=True)
    elif not times.normalize().equals(days):
        raise ValueError("الفترة اليومية غير مكتملة")
    return data


def period(grid, start, end, monthly):
    if end >= date.today():
        raise ValueError("الفترة الرصدية لم تكتمل بعد")
    if grid.source.startswith("local-"):
        from .local_archive import load_period
        with LOCAL_LOCK:
            return load_period(grid.source, grid.field, grid.level, start, end, grid.bounds, grid.stride)
    if grid.source == "wb2":
        from .weatherbench import load_period
        return load_period(grid.field, grid.level, start, end, grid.bounds, grid.stride)
    if monthly:
        data = archive(grid).sel(time=slice(str(start), str(end)))
        if not pd.DatetimeIndex(data.time.values).to_period("M").equals(pd.period_range(start, end, freq="M")):
            raise ValueError(f"لا يغطي أرشيف {grid.source} كامل الفترة {start} – {end}")
        days = data.time.dt.days_in_month
    else:
        data = daily_cube(grid, start, end)
        days = xr.ones_like(data.time, dtype="float64")
    total = (data * days).sum("time", skipna=False)
    rain = grid.field == "rain"
    output = total if rain else total / days.sum()
    output.attrs = {**data.attrs, "units": "mm" if rain else data.attrs["units"]}
    return output


def area_value(grid):
    return float(grid.weighted(np.cos(np.deg2rad(grid.lat)).clip(min=0)).mean(("lat", "lon")))
