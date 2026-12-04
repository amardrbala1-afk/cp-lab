"""Operator-owned CF NetCDF archives. Only registered local datasets are addressable."""
from __future__ import annotations

import calendar
import json
import os
import re
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

IDS = re.compile(r"local-[a-z0-9][a-z0-9-]*\Z")
FIELDS = {
    "hgt": "m", "air": "°C", "t2m": "°C", "sst": "°C", "slp": "hPa",
    "uwnd": "m/s", "vwnd": "m/s", "shum": "kg/kg", "rhum": "%",
    "rain": "mm", "snow": "mm", "snow_cover": "%", "pv": "PVU",
    "ivt": "kg m-1 s-1",
}
PRESSURE_FIELDS = {"air", "hgt", "uwnd", "vwnd", "shum", "rhum", "pv"}
FREQUENCIES = {"hourly": "h", "six-hourly": "6h", "daily": "D", "monthly": "MS"}
COORDS = {"latitude": "lat", "longitude": "lon", "pressure_level": "level",
          "isobaricInhPa": "level", "plev": "level", "valid_time": "time"}


def _root() -> Path:
    return Path(os.environ.get("CPLAB_ARCHIVES", "archives")).resolve()


def _manifest(source: str) -> dict:
    if not IDS.fullmatch(source):
        raise ValueError("معرّف الأرشيف المحلي غير صالح")
    path = _root() / source / "archive.json"
    if not path.is_file():
        raise ValueError(f"الأرشيف المحلي غير مسجل: {source}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc.get("fields"), dict) or not doc["fields"]:
        raise ValueError(f"سجل الحقول فارغ: {source}")
    if not doc.get("title") or not doc.get("url") or not doc.get("product"):
        raise ValueError(f"يلزم عنوان المنتج ومصدره في سجل {source}")
    return doc


def local_sources() -> list[str]:
    labels = []
    for path in sorted(_root().glob("local-*/archive.json")):
        source = path.parent.name
        try:
            _manifest(source)
        except (ValueError, OSError):
            continue
        labels.append(source)
    return labels


def local_fields(source: str) -> list[str]:
    return sorted(FIELDS.keys() & _manifest(source)["fields"].keys())


def _units(unit: str) -> str:
    return (unit.strip().lower().replace(" ", "").replace("**", "^")
            .replace("−", "-").replace("²", "2").replace("⁻", "-").replace("¹", "1"))


def _depth(x: xr.DataArray, u: str) -> xr.DataArray:
    if u in {"m", "mofwaterequivalent", "mofwater", "mwe"}:
        return x * 1000
    if u in {"mm", "kgm^-2", "kgm-2", "kg/m2", "kg/m^2"}:
        return x
    raise ValueError(f"وحدة عمق الماء غير مدعومة: {u}")


def _convert(x: xr.DataArray, field: str, rule: dict) -> xr.DataArray:
    u = _units(x.attrs.get("units", ""))
    x = x.astype(float)
    if field in {"air", "t2m", "sst"}:
        if u in {"k", "kelvin", "degk"}:
            return x - 273.15
        if u in {"°c", "degc", "degree_celsius", "degrees_celsius", "celsius", "c"}:
            return x
    if field == "hgt":
        if u in {"m^2s^-2", "m2s-2", "m^2/s^2", "m2/s2"}:
            return x / 9.80665
        if u in {"gpm", "m", "meter", "metre"}:
            return x
    if field == "slp":
        if u in {"pa", "pascal", "pascals"}:
            return x / 100
        if u in {"hpa", "mb", "millibar", "mbar"}:
            return x
    if field in {"uwnd", "vwnd"} and u in {"ms^-1", "m/s", "ms-1"}:
        return x
    if field == "shum":
        if u in {"kgkg^-1", "kgkg-1", "kg/kg", "1"}:
            return x
        if u in {"gkg^-1", "gkg-1", "g/kg"}:
            return x / 1000
    if field in {"rhum", "snow_cover"}:
        if u in {"1", "fraction", "(0-1)", "0-1"}:
            return x * 100
        if u in {"%", "percent"}:
            return x
    if field == "snow":
        return _depth(x, u)
    if field == "ivt" and u in {"kgm^-1s^-1", "kgm-1s-1", "kg/(m*s)", "kg/m/s"}:
        return x
    if field == "pv":
        if u == "pvu":
            return x
        if u in {"km^2kg^-1s^-1", "km2kg-1s-1", "m^2ks^-1kg^-1", "m2ks-1kg-1"}:
            return x * 1e6
    if field == "rain":
        mode = rule.get("precipitation")
        if mode in {"interval_total", "monthly_mean_daily_total", "era5_land_daily_endpoint"}:
            return _depth(x, u)
        if mode != "rate":
            raise ValueError("اختر دلالة الهطول في سجل الأرشيف")
        if u in {"kgm^-2s^-1", "kgm-2s-1", "mm/s", "mms^-1"}:
            return x * 86400
        if u in {"mm/day", "mmd^-1", "mmday^-1", "mmday-1"}:
            return x
        if u in {"ms^-1", "m/s", "ms-1"}:
            return x * 86400 * 1000
    raise ValueError(f"الوحدة غير مدعومة للحقل {field}: {u!r}")


def _files(source: str, rule: dict, expected: pd.DatetimeIndex) -> list[Path]:
    directory = _root() / source
    globs = rule.get("files")
    if not isinstance(globs, list) or not globs:
        raise ValueError(f"لم تُضبط ملفات {source}")
    files = set()
    for glob in globs:
        if not isinstance(glob, str) or Path(glob).is_absolute() or ".." in Path(glob).parts:
            raise ValueError("مسار ملف الأرشيف غير صالح")
        patterns = {glob}
        if "{" in glob:
            patterns = {glob.format(year=t.strftime("%Y"), month=t.strftime("%m"), day=t.strftime("%d"))
                        for t in expected.normalize().unique()}
        for pattern in patterns:
            files.update(p for p in directory.glob(pattern) if p.is_file())
    if not files:
        raise ValueError(f"ملفات المصدر غير متاحة: {source}")
    return sorted(files)


def _timestamps(start: date, end: date, rule: dict) -> tuple[pd.DatetimeIndex, str]:
    freq = rule.get("frequency")
    if freq not in FREQUENCIES:
        raise ValueError("التواتر الزمني للملف غير مدعوم")
    mode = rule.get("precipitation")
    if mode == "era5_land_daily_endpoint":
        if freq != "hourly":
            raise ValueError("تراكم ERA5-Land يتطلب المنتج الساعي")
        return pd.date_range(start + timedelta(days=1), end + timedelta(days=1), freq="D"), "endpoint"
    if mode == "monthly_mean_daily_total" and freq != "monthly":
        raise ValueError("يتطلب متوسط إجمالي المطر اليومي منتجاً شهرياً")
    if freq == "monthly":
        if start.day != 1 or end.day != calendar.monthrange(end.year, end.month)[1]:
            raise ValueError("الأرشيف الشهري يدعم الشهور المكتملة حصراً")
        return pd.date_range(start, end, freq="MS"), "monthly"
    idx = pd.date_range(start, end + timedelta(days=1), freq=FREQUENCIES[freq], inclusive="left")
    stamp = rule.get("timestamp", "start")
    if stamp == "end":
        idx = idx + pd.Timedelta(FREQUENCIES[freq] if freq == "six-hourly" else "1" + FREQUENCIES[freq])
    elif stamp != "start":
        raise ValueError("timestamp يجب أن يكون start أو end")
    return idx, freq


def _normalized(x: xr.DataArray, field: str, level, bounds, stride: int) -> xr.DataArray:
    x = x.rename({k: v for k, v in COORDS.items() if k in x.dims})
    if field in PRESSURE_FIELDS:
        if level is None or "level" not in x.dims:
            raise ValueError("يتطلب هذا الحقل إحداثيات مستوى ضغطي صريحة")
        levunit = _units(x.level.attrs.get("units", ""))
        if levunit in {"pa", "pascals"}:
            x = x.assign_coords(level=x.level / 100)
        elif levunit not in {"hpa", "millibars", "millibar", "mb", "mbar"}:
            raise ValueError("وحدة المستوى الضغطي غير معروفة")
        if level not in x.level.values:
            raise ValueError(f"المستوى {level} hPa غير متاح للحقل {field}")
        x = x.sel(level=level, drop=True)
    elif level is not None:
        raise ValueError(f"لا يقبل حقل السطح {field} مستوى ضغطياً")
    if set(x.dims) != {"time", "lat", "lon"}:
        raise ValueError(f"أبعاد الحقل تحتاج إلى إعداد مسبق: {x.dims}")
    west, east, south, north = bounds
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90 and stride >= 1):
        raise ValueError("نطاق الإحداثيات أو خطوة الشبكة غير صالحين")
    lat = np.asarray(x.lat)
    lon = (np.asarray(x.lon) + 180) % 360 - 180
    if (not np.isfinite(lat).all() or not np.isfinite(lon).all()
            or np.unique(lat).size != len(lat) or np.unique(lon).size != len(lon)):
        raise ValueError("إحداثيات الشبكة مفقودة أو متكررة")
    for coord, low, high in ((lat, south, north), (lon, west, east)):
        ordered = np.sort(coord)
        if len(ordered) < 2:
            raise ValueError("تتطلب الخرائط إحداثيين على الأقل لكل محور")
        tol = np.max(np.diff(ordered)) if coord is lat else np.median(np.diff(ordered))
        if low < ordered[0] - tol or high > ordered[-1] + tol:
            raise ValueError("تغطية الأرشيف لا تشمل النطاق المطلوب")
    iy, ix = np.flatnonzero((lat >= south) & (lat <= north)), np.flatnonzero((lon >= west) & (lon <= east))
    if not len(iy) or not len(ix):
        raise ValueError("لا توجد خلايا في النطاق الجغرافي المطلوب")
    iy = iy[np.argsort(lat[iy])][::stride]
    ix = ix[np.argsort(lon[ix])][::stride]
    return x.isel(lat=iy, lon=ix).assign_coords(lon=lon[ix]).transpose("time", "lat", "lon")


def _check_gfs(ds: xr.Dataset, times: pd.DatetimeIndex) -> None:
    if (ds.attrs.get("source") != "gfs" or ds.attrs.get("product") != "analysis"
            or ds.attrs.get("forecast_period_hours") != 0 or len(times) != 1):
        raise ValueError("يتطلب المصدر دورات GFS تحليلية منفردة موثقة عند الأفق صفر")
    ref = pd.Timestamp(ds.attrs.get("forecast_reference_time"))
    if ref.tzinfo:
        ref = ref.tz_convert("UTC").tz_localize(None)
    if not re.fullmatch(r"[a-f0-9]{64}", str(ds.attrs.get("grib_sha256", ""))) or not ds.attrs.get("source_url"):
        raise ValueError("يلزم رابط ملف GFS وبصمة سجل GRIB الأصلي")
    if ref != times[0]:
        raise ValueError("زمن دورة التحليل لا يطابق زمن صلاحيتها")


def _native(source, field, level, start, end, bounds, stride):
    doc = _manifest(source)
    rule = doc["fields"].get(field)
    if field not in FIELDS or not isinstance(rule, dict):
        raise ValueError(f"الحقل {field} غير معرّف للمصدر {source}")
    if (rule.get("precipitation") == "era5_land_daily_endpoint"
            and (field != "rain" or doc["product"] != "ERA5-Land")):
        raise ValueError("وضع التراكم اليومي مخصص لمطر ERA5-Land")
    expected, freq = _timestamps(start, end, rule)
    seen = set()
    total = None
    duration = 0.0
    for path in _files(source, rule, expected):
        with xr.open_dataset(path) as ds:
            if ds.attrs.get("product") == "forecast":
                raise ValueError("الملف توقع عددي؛ يتطلب الأرشيف رصداً أو تحليلاً")
            variable = rule.get("variable")
            if variable not in ds.data_vars:
                raise ValueError(f"المتغير {variable} غائب عن {path.name}")
            array = ds[variable]
            time_dim = "valid_time" if "valid_time" in array.dims else "time"
            if time_dim not in array.dims:
                raise ValueError(f"محور الزمن غائب عن {path.name}")
            actual = pd.DatetimeIndex(array[time_dim].values)
            if actual.hasnans:
                raise ValueError(f"تواريخ مفقودة في {path.name}")
            if doc["product"] == "GFS Analysis":
                _check_gfs(ds, actual)
            stamps = actual.to_period("M").to_timestamp() if freq == "monthly" else actual
            in_period = (stamps >= expected[0]) & (stamps <= expected[-1])
            if freq != "endpoint" and not stamps[in_period].isin(expected).all():
                raise ValueError(f"تواتر الملف يختلف عن التواتر المعلن في {path.name}")
            indexes = np.flatnonzero(stamps.isin(expected))
            if not len(indexes):
                continue
            selected = stamps[indexes]
            if selected.has_duplicates or seen.intersection(selected):
                raise ValueError(f"الملفات تتضمن أوقاتاً متكررة في {path.name}")
            seen.update(selected)
            slab = _normalized(array, field, level, bounds, stride)
            block_size = max(1, 2_000_000 // (slab.sizes["lat"] * slab.sizes["lon"]))
            for i in range(0, len(indexes), block_size):
                block = indexes[i:i + block_size]
                piece = _convert(slab.isel(time=block).load(), field, rule)
                if freq == "monthly":
                    days = stamps[block].days_in_month.to_numpy(dtype=float)
                else:
                    days = np.full(len(block), {"daily": 1, "endpoint": 1, "six-hourly": .25, "hourly": 1/24}[freq])
                accumulate = field == "rain" and rule.get("precipitation") in {"interval_total", "era5_land_daily_endpoint"}
                weights = np.ones_like(days) if accumulate else days
                weighted = (piece * xr.DataArray(weights, dims="time")).sum("time", skipna=False)
                if total is None:
                    total = weighted
                else:
                    total, weighted = xr.align(total, weighted, join="exact")
                    total = total + weighted
                duration += days.sum()
    missing = expected.difference(pd.DatetimeIndex(list(seen)))
    if total is None or len(missing):
        raise ValueError(f"أرشيف {source} يفتقد {len(missing)} فترات؛ أول فترة {missing[0] if len(missing) else start}")
    if field != "rain":
        total = total / duration
    if not np.isfinite(total.values).any():
        raise ValueError("كل خلايا الحقل المطلوب مفقودة")
    total.attrs = dict(start=start.isoformat(), end=end.isoformat(), sample_count=len(seen), units=FIELDS[field], source=source, source_title=doc["title"], source_url=doc["url"])
    return total


BRIDGED_FIELDS = {"hgt", "air", "t2m", "slp", "uwnd", "vwnd"}


def _on_reference_grid(sample: xr.DataArray, target: xr.DataArray) -> xr.DataArray:
    if sample.lat.equals(target.lat) and sample.lon.equals(target.lon):
        return sample
    # Wrap a complete longitude axis for interpolation next to the antimeridian.
    lon = sample.lon.values
    if len(lon) > 2 and np.allclose(np.diff(lon), lon[1] - lon[0]) and np.isclose(lon[-1] - lon[0] + lon[1] - lon[0], 360):
        left = sample.isel(lon=[-1]).assign_coords(lon=[lon[-1] - 360])
        right = sample.isel(lon=[0]).assign_coords(lon=[lon[0] + 360])
        sample = xr.concat([left, sample, right], dim="lon")
    if (sample.lat.min() > target.lat.min() or sample.lat.max() < target.lat.max()
            or sample.lon.min() > target.lon.min() or sample.lon.max() < target.lon.max()):
        raise ValueError("مجال GFS لا يغطي شبكة المرجع للتصحيح المكاني")
    return sample.interp(lat=target.lat, lon=target.lon, method="linear")


def _bridge(source, doc, field, level, start, end, bounds, stride):
    bridge = doc.get("bridge", {})
    primary = bridge.get("reference", "")
    recent = bridge.get("analysis", "")
    if (_manifest(primary)["product"] not in {"ERA5", "ERA5-Land"}
            or _manifest(recent)["product"] != "GFS Analysis"):
        raise ValueError("تتطلب المعايرة أرشيف ERA5 وملفات GFS تحليلية موثقة")
    if field not in BRIDGED_FIELDS or field not in doc["fields"]:
        raise ValueError("هذا الحقل لا يقبل تصحيح الانحياز الجمعي")
    if field not in local_fields(primary) or field not in local_fields(recent):
        raise ValueError("يلزم تسجيل الحقل نفسه في المصدرين")
    if _manifest(recent)["fields"][field].get("frequency") != "six-hourly":
        raise ValueError("الربط يتطلب الدورات التحليلية الأربع لكل يوم")
    cut = date.fromisoformat(bridge["first_analysis_day"])
    years = sorted(set(bridge.get("calibration_years", [])))
    if len(years) < 2 or any(not isinstance(y, int) or y >= cut.year for y in years):
        raise ValueError("تتطلب المعايرة سنتين تقويميتين مختلفتين على الأقل قبل سنة الربط")

    # Regrid the complete GFS interpolation stencil; never extrapolate over missing coverage.
    west, east, south, north = bounds
    gfs_bounds = (max(-180, west - 2), min(180, east + 2), max(-90, south - 2), min(90, north + 2))
    if west < -178 or east > 178:
        gfs_bounds = (-180, 180, gfs_bounds[2], gfs_bounds[3])
    total = None
    merged_days = 0
    if start < cut:
        last = min(end, cut - timedelta(days=1))
        count = (last - start).days + 1
        total = _native(primary, field, level, start, last, bounds, stride) * count
    first = max(start, cut)
    while first <= end:
        month = first.month
        last = min(end, date(first.year, month, calendar.monthrange(first.year, month)[1]))
        differences = []
        reference = None
        for year in years:
            a = date(year, month, 1)
            b = date(year, month, calendar.monthrange(year, month)[1])
            reference = _native(primary, field, level, a, b, bounds, stride)
            gfs = _native(recent, field, level, a, b, gfs_bounds, 1)
            delta = reference - _on_reference_grid(gfs, reference)
            differences.append(delta)
        bias = xr.concat(differences, dim="calibration_year", join="exact").mean("calibration_year", skipna=False)
        current = _native(recent, field, level, first, last, gfs_bounds, 1)
        adjusted = _on_reference_grid(current, reference) + bias
        count = (last - first).days + 1
        if total is None:
            total = adjusted * count
        else:
            total, adjusted = xr.align(total, adjusted, join="exact")
            total = total + adjusted * count
        merged_days += count
        first = last + timedelta(days=1)
    result = total / ((end - start).days + 1)
    if not np.isfinite(result.values).any():
        raise ValueError("لا توجد خلايا صالحة بعد المعايرة")
    result.attrs = dict(start=start.isoformat(), end=end.isoformat(), units=FIELDS[field], source=source, source_title=doc["title"], source_url=doc["url"],
                        reference_archive=primary, analysis_archive=recent, analysis_days=merged_days,
                        first_analysis_day=cut.isoformat(), calibration_years=",".join(map(str, years)))
    return result


def load_period(source: str, field: str, level: int | None, start: date, end: date,
                bounds: tuple[float, float, float, float], stride: int = 1) -> xr.DataArray:
    """Mean state or precipitation total for the inclusive, complete UTC interval."""
    if start > end:
        raise ValueError("نهاية الفترة تسبق بدايتها")
    doc = _manifest(source)
    if doc["product"] == "ERA5/GFS calibrated":
        return _bridge(source, doc, field, level, start, end, bounds, stride)
    return _native(source, field, level, start, end, bounds, stride)
