"""Read period fields from the fixed, public WeatherBench 2 ERA5 Zarr v2 release.

The archive chunks each variable in time and stores complete spatial grids.
Decode one native chunk, select the requested cells, then reduce over time.
No private Google credentials or whole-archive download is required.
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep

import httpx
import numpy as np
from filelock import FileLock, Timeout
from numcodecs import get_codec
import xarray as xr


RELEASE = "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
ROOT = "https://storage.googleapis.com/weatherbench2/datasets/era5/" + RELEASE
SOURCE = "WeatherBench 2 / ERA5 (1.5°, 6 h)"
LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)


@dataclass(frozen=True)
class Field:
    name: str
    native: str | None
    units: str
    scale: float = 1.0
    offset: float = 0.0


FIELDS = {
    "hgt": Field("geopotential", "m**2 s**-2", "m", 1 / 9.80665),
    "air": Field("temperature", "K", "°C", offset=-273.15),
    "t2m": Field("2m_temperature", "K", "°C", offset=-273.15),
    "slp": Field("mean_sea_level_pressure", "Pa", "hPa", .01),
    "uwnd": Field("u_component_of_wind", "m s**-1", "m/s"),
    "vwnd": Field("v_component_of_wind", "m s**-1", "m/s"),
    "shum": Field("specific_humidity", "kg kg**-1", "kg/kg"),
    "rhum": Field("relative_humidity", None, "%", 100),
    "sst": Field("sea_surface_temperature", "K", "°C", offset=-273.15),
    "snow": Field("snow_depth", "m of water equivalent", "mm", 1000),
    "rain": Field("total_precipitation_6hr", "m", "mm", 1000),
}
SURFACE_PRESSURE = Field("surface_pressure", "Pa", "Pa")
SUPPORTED = frozenset(FIELDS) | {"ivt", "pv"}


def _reserve(cache, incoming):
    """Evict old immutable field chunks. Call while holding the cache-wide writer lock."""
    limit = int(os.getenv("CPLAB_WB_CACHE_MB", "768")) * 1024**2
    if incoming > limit:
        return False
    entries = []
    for path in cache.glob("*/*"):
        # Field keys have one number per dimension. Retain small coordinate objects.
        if "." in path.name and all(part.isdecimal() for part in path.name.split(".")):
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            entries.append((stat.st_mtime_ns, stat.st_size, path))
    used = sum(size for _, size, _ in entries)
    for _, size, path in sorted(entries):
        if used + incoming <= limit:
            break
        try:
            with FileLock(str(path) + ".lock", timeout=0):
                path.unlink(missing_ok=True)
                used -= size
        except Timeout:
            continue
    return used + incoming <= limit


def _object(client, cache, key):
    """Only internal release keys are supplied. Validate the GCS digest before publishing."""
    target = cache / key
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock", timeout=150):
        if target.is_file():
            target.touch()
            return target.read_bytes()
        for attempt in range(3):
            try:
                reply = client.get(f"{ROOT}/{key}")
                reply.raise_for_status()
                payload = reply.content
                digests = dict(item.strip().split("=", 1) for item in
                               reply.headers.get("x-goog-hash", "").split(",") if "=" in item)
                if "md5" in digests:
                    digest = base64.b64encode(hashlib.md5(payload, usedforsecurity=False).digest())
                    if digest.decode() != digests["md5"]:
                        raise ValueError("تعذر التحقق من بصمة ملف WeatherBench 2")
                with FileLock(str(cache / ".quota.lock"), timeout=150):
                    if _reserve(cache, len(payload)):
                        with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                            try:
                                tmp.write(payload)
                                tmp.flush()
                                os.replace(tmp.name, target)
                            finally:
                                Path(tmp.name).unlink(missing_ok=True)
                return payload
            except (httpx.TransportError, httpx.HTTPStatusError) as error:
                transient = not isinstance(error, httpx.HTTPStatusError) or error.response.status_code in (429, 500, 502, 503, 504)
                if attempt == 2 or not transient:
                    raise ValueError(f"تعذر جلب {key} من WeatherBench 2 ({error})") from error
                sleep(1 + attempt)


def _chunk(client, cache, metadata, name, number):
    config = metadata[f"{name}/.zarray"]
    shape = tuple(config["chunks"])
    if config["order"] != "C" or config["filters"] or config["compressor"]["id"] != "blosc":
        raise ValueError(f"تغيّر ترميز أرشيف WeatherBench 2 عند {name}")
    key = name + "/" + ".".join(str(i) for i in (number, *([0] * (len(shape) - 1))))
    for attempt in range(2):
        data = _object(client, cache, key)
        try:
            decoded = get_codec(config["compressor"]).decode(data)
            return np.frombuffer(decoded, dtype=config["dtype"]).reshape(shape)
        except (ValueError, RuntimeError) as error:
            if attempt:
                raise ValueError(f"قطعة Zarr تالفة في {key}") from error
            (cache / key).unlink(missing_ok=True)


@lru_cache(maxsize=4)
def _coordinates(cache):
    with httpx.Client(timeout=60) as client:
        metadata = json.loads(_object(client, cache, ".zmetadata"))["metadata"]
        coordinates = {}
        for name in ("time", "level", "latitude", "longitude"):
            config = metadata[f"{name}/.zarray"]
            size, = config["shape"]
            step, = config["chunks"]
            coordinates[name] = np.concatenate([
                _chunk(client, cache, metadata, name, i) for i in range((size + step - 1) // step)
            ])[:size]
    time_attrs = metadata["time/.zattrs"]
    if (time_attrs["units"] != "hours since 1959-01-01" or
            time_attrs["calendar"] != "proleptic_gregorian" or
            not np.all(np.diff(coordinates["time"]) == 6) or
            tuple(coordinates["level"]) != LEVELS):
        raise ValueError("تغيّر المحور الزمني أو الرأسي في إصدار WeatherBench 2")
    coordinates["time"] = np.datetime64("1959-01-01T00", "h") + coordinates["time"].astype("timedelta64[h]")
    return metadata, coordinates


def _selection(coords, bounds, stride):
    west, east, south, north = bounds
    if not (-180 <= west <= 180 and -180 <= east <= 180 and -90 <= south < north <= 90 and west != east):
        raise ValueError("إحداثيات مجال WeatherBench 2 غير صالحة")
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("خطوة أخذ عينات الشبكة يجب أن تكون عددًا صحيحًا موجبًا")
    lon = ((coords["longitude"] + 180) % 360) - 180
    cells = (lon >= west) & (lon <= east) if west < east else (lon >= west) | (lon <= east)
    xi = np.flatnonzero(cells)
    yi = np.flatnonzero((coords["latitude"] >= south) & (coords["latitude"] <= north))
    xi = xi[np.argsort(lon[xi])][::stride]
    yi = yi[np.argsort(coords["latitude"][yi])][::stride]
    if not len(xi) or not len(yi):
        raise ValueError("لا توجد مراكز خلايا داخل المجال على شبكة WeatherBench 2 بدقة 1.5°")
    return xi, yi, lon[xi], coords["latitude"][yi]


def _field_spec(metadata, name, native, pressure):
    dims = ["time", *(["level"] if pressure else []), "longitude", "latitude"]
    config, attrs = metadata[f"{name}/.zarray"], metadata[f"{name}/.zattrs"]
    if (attrs["_ARRAY_DIMENSIONS"] != dims or config["shape"][1:] != config["chunks"][1:]
            or attrs.get("units") != native):
        raise ValueError(f"أبعاد أو وحدات غير متوقعة للحقل {name}")
    return config["chunks"][0]


def _ivt(q, u, v, surface_pressure, pa):
    """300 hPa to min(1000 hPa, surface). Integrate only atmospheric layers."""
    components = []
    for wind in (u, v):
        flux = q * wind
        integrated = np.zeros_like(surface_pressure, dtype=np.float64)
        for i, dp in enumerate(np.diff(pa)):
            depth = np.clip(surface_pressure - pa[i], 0, dp)
            # In a partial layer, hold the nearest above-ground flux to the surface.
            layer_flux = np.where(depth == dp, .5 * (flux[:, i] + flux[:, i+1]), flux[:, i])
            integrated += np.where(depth > 0, layer_flux * depth, 0.0)
        components.append(integrated)
    magnitude = np.hypot(*components) / 9.80665
    return np.where(surface_pressure > pa[0], magnitude, np.nan)


def _ertel_pv(t, u, v, surface_pressure, pa, center, lat, lon):
    """Dry Ertel PV in spherical pressure coordinates, computed before temporal averaging."""
    radius = 6_371_000.
    omega = 7.292115e-5
    phi = np.deg2rad(lat)
    cos_phi = np.cos(phi)
    denom = radius * np.where(np.abs(cos_phi) > 1e-6, cos_phi, np.nan)
    dlambda = np.deg2rad(lon[1] - lon[0])

    def dx(a):
        return (np.roll(a, -1, axis=-2) - np.roll(a, 1, axis=-2)) / (2 * dlambda * denom)

    def dzdp(a):
        return np.gradient(a, pa, axis=1, edge_order=2)[:, center]

    theta = t * (100000 / pa[None, :, None, None]) ** (287.05 / 1004.)
    local_theta = theta[:, center]
    absolute_vorticity = (2 * omega * np.sin(phi) + dx(v[:, center])
                          - np.gradient(u[:, center] * cos_phi, phi, axis=-1, edge_order=2) / denom)
    pv = -9.80665 * (absolute_vorticity * dzdp(theta) - dzdp(v) * dx(local_theta)
                     + dzdp(u) * np.gradient(local_theta, phi, axis=-1, edge_order=2) / radius)
    # Require all three levels in the vertical derivative above the local surface.
    return np.where(surface_pressure >= pa[-1], pv * 1e6, np.nan)


def load_period(field: str, level: int | None, start: date, end: date,
                bounds, stride: int = 1) -> xr.DataArray:
    """Reduce complete UTC days, averaging states or summing precipitation intervals."""
    if field not in SUPPORTED or end < start:
        raise ValueError("الحقل أو الفترة غير صالح في WeatherBench 2")
    cache = Path(os.environ.get("CPLAB_CACHE", ".cache/cplab")) / "weatherbench2" / RELEASE
    metadata, coords = _coordinates(cache)
    xi, yi, lon, lat = _selection(coords, bounds, stride)
    diagnostic = field in {"ivt", "pv"}
    if diagnostic:
        first_part = "shum" if field == "ivt" else "air"
        components = [FIELDS[k] for k in (first_part, "uwnd", "vwnd")] + [SURFACE_PRESSURE]
        spec = Field(field, None, "kg m-1 s-1" if field == "ivt" else "PVU")
    else:
        spec = FIELDS[field]
        components = [spec]
    vertical = None
    if field == "ivt":
        vertical = slice(LEVELS.index(300), None)
    pressure = "level" in metadata[f"{components[0].name}/.zattrs"]["_ARRAY_DIMENSIONS"]
    if pressure and field != "ivt":
        if level not in LEVELS:
            raise ValueError("المستوى غير متاح في WeatherBench 2")
        index = LEVELS.index(level)
        vertical = index
        if field == "pv":
            first_level = min(max(0, index - 1), len(LEVELS) - 3)
            vertical = slice(first_level, first_level + 3)
            center = index - first_level
    elif level is not None:
        raise ValueError("الحقل السطحي أو المتكامل لا يقبل مستوى ضغطيًا")

    steps = {_field_spec(metadata, part.name, part.native, pressure and part is not SURFACE_PRESSURE)
             for part in components}
    if len(steps) != 1:
        raise ValueError("تقسيمات الزمن غير متوافقة بين الحقول")
    chunk_size = steps.pop()
    first = np.datetime64(start, "D").astype("datetime64[h]")
    # Accumulation at t represents (t−6h,t]. States represent the four synoptic analyses.
    if field == "rain":
        first += np.timedelta64(6, "h")
    count = 4 * ((end - start).days + 1)
    first_idx = int(np.searchsorted(coords["time"], first))
    stop = first_idx + count
    if stop > len(coords["time"]) or coords["time"][first_idx] != first:
        raise ValueError("الفترة تتجاوز تغطية WeatherBench 2 للتواريخ الكاملة")
    total = np.zeros((len(xi), len(yi)), dtype=np.float64)
    with httpx.Client(timeout=60) as client:
        for i in range(first_idx // chunk_size, (stop - 1) // chunk_size + 1):
            origin = i * chunk_size
            time_slice = slice(max(first_idx - origin, 0), min(stop - origin, chunk_size))
            values = []
            for part in components:
                a = _chunk(client, cache, metadata, part.name, i)[time_slice]
                if pressure and part is not SURFACE_PRESSURE:
                    a = a[:, vertical, ...]
                # PV needs adjacent native cells for horizontal derivatives, also at the domain edges.
                if field != "pv":
                    a = a.take(xi, axis=-2).take(yi, axis=-1)
                values.append(a)
            if diagnostic:
                pa = coords["level"][vertical].astype(np.float64) * 100
                if field == "ivt":
                    states = _ivt(*values, pa)
                else:
                    states = _ertel_pv(*values, pa, center, coords["latitude"], coords["longitude"])
                    states = states.take(xi, axis=-2).take(yi, axis=-1)
            else:
                states = values[0]
            # NaN at any required instant propagates to its output cell.
            total += states.sum(axis=0, dtype=np.float64)
    if field != "rain":
        total /= count
    values = total.T * spec.scale + spec.offset
    if not np.any(np.isfinite(values)):
        raise ValueError("لا توجد خلايا مكتملة زمنياً في مجال WeatherBench 2 المحدد")
    method = {"pv": "pressure-coordinate dry Ertel PV from ERA5 T/u/v",
              "ivt": "ERA5 q/u/v integrated from 300 hPa to min(1000 hPa, surface)"}
    source = SOURCE + {"pv": " · derived Ertel PV", "ivt": " · derived IVT"}.get(field, "")
    attrs = {"units": spec.units, "source": source, "archive_url": ROOT,
             "start": start.isoformat(), "end": end.isoformat(), "sample_count": count,
             "native_resolution_degrees": 1.5, "method": method.get(field, spec.name)}
    return xr.DataArray(values, dims=("lat", "lon"), coords={"lat": lat, "lon": lon},
                        name=field, attrs=attrs)
