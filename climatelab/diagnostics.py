"""Regional circulation diagnostics on observed grids. All longitudes in degrees east."""

import numpy as np
import xarray as xr
from scipy import ndimage, signal
from scipy.interpolate import RegularGridInterpolator


class CoverageError(ValueError):
    """The requested indicator cannot be measured with this grid."""


def _region(data, west, east, south, north):
    """Require geographical coverage to within half the grid spacing."""
    lon, lat = data.lon.values, data.lat.values
    dx, dy = np.median(np.diff(lon)), np.median(np.diff(lat))
    if (lon[0] - dx / 2 > west or lon[-1] + dx / 2 < east or
            lat[0] - dy / 2 > south or lat[-1] + dy / 2 < north):
        raise CoverageError("المجال المطلوب يتجاوز حدود الشبكة المدخلة.")
    box = data.sel(lon=slice(west, east), lat=slice(south, north))
    if min(box.sizes["lon"], box.sizes["lat"]) < 2:
        raise CoverageError("عدد الخلايا داخل القطاع غير كافٍ.")
    if np.any(np.diff(box.lon) > dx * 1.6) or np.any(np.diff(box.lat) > dy * 1.6):
        raise CoverageError("توجد فجوة في شبكة القطاع.")
    return box


def _daily(data, minimum):
    if data.sizes["time"] < minimum or data.time.dtype.kind != "M":
        raise CoverageError(f"يتطلب التشخيص {minimum} متوسطات يومية متتابعة على الأقل.")
    if not np.all(np.diff(data.time.values) == np.timedelta64(1, "D")):
        raise CoverageError("يتطلب التشخيص متوسطات يومية متتابعة بفاصل 24 ساعة.")
    if not np.isfinite(data.values).all():
        raise CoverageError("توجد خلايا أو أيام مفقودة في قطاع التشخيص.")


def _usable(data):
    if not np.isfinite(data).all():
        raise CoverageError("توجد خلايا مفقودة في قطاع التشخيص.")


def _long_runs(mask, minimum):
    """Mark every sample belonging to a sufficiently long True interval."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    result = np.zeros_like(mask)
    for start, stop in zip(edges[::2], edges[1::2]):
        if stop - start >= minimum:
            result[start:stop] = True
    return result


def _blocking(data, west, east):
    # North/south interpolation needs the native latitudes outside 35..85 N.
    box = _region(data, west, east, 35, 85)
    _daily(box, 5)
    sector = data.sel(lon=slice(west, east))
    masks = []
    for shift in (-5, 0, 5):
        z = sector.interp(lat=[40 + shift, 60 + shift, 80 + shift]).values
        _usable(z)
        south = (z[:, 1] - z[:, 0]) / 20
        north = (z[:, 2] - z[:, 1]) / 20
        masks.append((south > 0) & (north < -10))
    gradient = np.logical_or.reduce(masks)
    dx = float(np.median(np.diff(box.lon.values)))
    span = int(np.ceil(15 / dx)) + 1
    if gradient.shape[1] < span:
        raise CoverageError("المجال أضيق من شرط امتداد الحجب البالغ 15 درجة طول.")
    broad = np.apply_along_axis(_long_runs, 1, gradient, span)
    persistent = np.apply_along_axis(_long_runs, 0, broad, 5)
    active = np.any(persistent, axis=1)
    return {"days": len(active), "blocked_days": int(active.sum()),
            "sector_episodes": int(np.count_nonzero(active & ~np.r_[False, active[:-1]]))}


def _ring(lat, lon, radius):
    angle = radius / 6371.0
    bearings = np.arange(0, 2 * np.pi, np.pi / 8)
    phi = np.deg2rad(lat)
    edge = np.arcsin(np.sin(phi) * np.cos(angle)
                     + np.cos(phi) * np.sin(angle) * np.cos(bearings))
    dl = np.arctan2(np.sin(bearings) * np.sin(angle) * np.cos(phi),
                    np.cos(angle) - np.sin(phi) * np.sin(edge))
    return np.column_stack((np.rad2deg(edge), lon + np.rad2deg(dl)))


def _centres(data, bounds, sign, radius, minimum):
    west, east, south, north = bounds
    # Padding includes the complete search ring around every possible centre.
    pad_y = radius / 110 + 2
    pad_x = pad_y / np.cos(np.deg2rad(north + pad_y))
    box = _region(data, west - pad_x, east + pad_x, south - pad_y, north + pad_y)
    lon, lat = box.lon.values, box.lat.values
    longitude, latitude = np.meshgrid(lon, lat)
    core = ((longitude >= west) & (longitude <= east) &
            (latitude >= south) & (latitude <= north))
    field = box.values
    _usable(field)
    strongest = None
    active = 0
    for index, layer in enumerate(field):
        signed = sign * layer
        extrema = core & (signed == ndimage.maximum_filter(signed, size=3, mode="nearest"))
        interpolation = RegularGridInterpolator((lat, lon), signed,
                                                bounds_error=False, fill_value=np.nan)
        matches = []
        for y, x in np.argwhere(extrema):
            ring_values = interpolation(_ring(lat[y], lon[x], radius))
            if not np.isfinite(ring_values).all():
                raise CoverageError("حلقة قياس فرق الضغط تتجاوز الخلايا المتاحة.")
            contrast = signed[y, x] - np.max(ring_values)
            if contrast >= minimum:
                matches.append((float(contrast), float(layer[y, x]), float(lat[y]), float(lon[x]), index))
        if matches:
            active += 1
            best = max(matches)
            if strongest is None or best[0] > strongest[0]:
                strongest = best
    result = {"input_periods": len(field), "periods_with_centre": active, "ring_km": radius,
              "minimum_contrast_hPa": minimum}
    if strongest:
        contrast, pressure, y, x, index = strongest
        result.update(pressure_hPa=pressure, contrast_hPa=contrast, lat=y, lon=x, period_index=index)
    return result


def _trough(data):
    box = _region(data, -70, 55, 30, 65)
    _usable(box.values)
    centres = box.sel(lon=slice(-60, 45))
    west = box.interp(lon=centres.lon - 10).values
    east = box.interp(lon=centres.lon + 10).values
    depth = np.minimum(west, east) - centres.values
    _usable(depth)
    maximum = np.unravel_index(np.argmax(depth), depth.shape)
    t, y, x = maximum
    result = {"input_periods": len(depth),
              "periods_above_30m": int(np.sum(np.max(depth, axis=(1, 2)) >= 30))}
    if depth[maximum] >= 30:
        result.update(depth_m=float(depth[maximum]), lat=float(centres.lat.values[y]),
                      lon=float(centres.lon.values[x]), period_index=int(t))
    return result


def _jet(data):
    box = _region(data, -70, 10, 20, 75)
    _usable(box.values)
    profiles = box.mean(dim="lon").values
    idx = np.argmax(profiles, axis=1)
    speeds = np.max(profiles, axis=1)
    t = int(np.argmax(speeds))
    return {"input_periods": len(speeds), "periods_above_30ms": int(np.sum(speeds >= 30)),
            "peak_zonal_speed_ms": float(speeds[t]), "peak_axis_lat": float(box.lat.values[idx[t]]),
            "period_index": t}


def _vortex(data):
    lon = data.lon.values
    widths = np.diff(np.r_[lon, lon[0] + 360])
    if not np.allclose(widths, np.median(widths), rtol=0.02):
        raise CoverageError("يتطلب مؤشر الدوامة تغطية جميع خطوط الطول بشبكة منتظمة.")
    if data.lat.values[0] > 60 or data.lat.values[-1] < 60:
        raise CoverageError("خط العرض 60° شمالًا خارج المجال.")
    ring = data.interp(lat=60).values
    _usable(ring)
    winds = np.mean(ring, axis=-1)
    return {"input_periods": len(winds), "mean_ms": float(winds.mean()),
            "minimum_ms": float(winds.min()), "easterly_periods": int((winds < 0).sum())}


def _storm_track(data):
    box = _region(data, -75, 10, 35, 70)
    _daily(box, 40)
    sos = signal.butter(3, [1 / 8, 1 / 2.5], btype="bandpass", fs=1, output="sos")
    filtered = signal.sosfiltfilt(sos, box.values, axis=0)[8:-8]
    spread = np.std(filtered, axis=0, ddof=1)
    y, x = np.unravel_index(np.argmax(spread), spread.shape)
    mean = np.average(spread.mean(axis=1), weights=np.cos(np.deg2rad(box.lat.values)))
    return {"input_days": box.sizes["time"], "interior_days": len(filtered), "area_mean_sd_hPa": float(mean),
            "peak_sd_hPa": float(spread[y, x]), "lat": float(box.lat.values[y]), "lon": float(box.lon.values[x])}


def diagnose(field: str, level: int | None, daily: xr.DataArray) -> list[dict]:
    """Diagnose only the requested field. Caller supplies actual field units and level."""
    try:
        level = int(level) if level is not None else None
    except (ValueError, TypeError):
        return []

    tasks = []
    if field == "hgt" and level == 500:
        for code, label, west, east in [("greenland", "غرينلاند", -65, -15),
                                        ("scandinavia", "إسكندنافيا", 0, 40),
                                        ("russia", "روسيا", 40, 90)]:
            tasks.append(("blocking_" + code, "الحجب فوق " + label, _blocking, (west, east),
                          "انعكاس تدرج Z500 على امتداد 15° طول على الأقل لمدة خمسة أيام متتالية."))
        tasks.append(("upper_trough", "الأحواض العلوية الأطلسية والأوروبية", _trough, (),
                      "انخفاض Z500 عن جانبيه على بُعد 10° طول بعمق 30 مترًا على الأقل."))
    elif field == "slp":
        for code, label, bounds, sign, radius in [
            ("azores_high", "مراكز المرتفع الأزوري", (-42, -18, 25, 40), 1, 800),
            ("siberian_high", "مراكز المرتفع السيبيري", (75, 115, 42, 60), 1, 800),
            ("mediterranean_low", "مراكز المنخفضات المتوسطية", (-5, 36, 30, 45), -1, 500)]:
            tasks.append((code, label, _centres, (bounds, sign, radius, 2),
                          "طرف محلي للضغط وفارق لا يقل عن 2 hPa عند 16 نقطة حول المركز."))
        tasks.append(("atlantic_storm_track", "نشاط مسار العواصف الأطلسية", _storm_track, (),
                      "الانحراف المعياري لضغط سطح البحر المصفّى لفترات بين 2.5 و8 أيام."))
    elif field == "uwnd" and level == 300:
        tasks.append(("atlantic_jet", "محور التيار النفاث الأطلسي", _jet, (),
                      "خط عرض أقوى رياح غربية عند 300 hPa في المتوسط بين 70° غربًا و10° شرقًا."))
    elif field == "uwnd" and level == 10:
        tasks.append(("polar_vortex", "الدوامة القطبية الستراتوسفيرية", _vortex, (),
                      "متوسط الرياح النطاقية عند 60° شمالًا و10 hPa مع عدد الفترات ذات الرياح الشرقية."))
    if not tasks:
        return []
    units = daily.attrs.get("units", "").lower().replace(" ", "")
    scales = {"slp": {"hpa": 1, "mb": 1, "millibar": 1, "pa": 0.01, "pascals": 0.01},
              "hgt": {"m": 1, "gpm": 1, "metres": 1, "meters": 1},
              "uwnd": {"m/s": 1, "ms-1": 1, "ms**-1": 1, "ms^-1": 1}}
    scale = scales[field].get(units)
    if scale is None:
        problem = "وحدة القياس غير متاحة للتشخيص."
    elif set(daily.dims) not in ({"time", "lat", "lon"}, {"lat", "lon"}):
        problem = "يتطلب التشخيص شبكة خطوط طول وعرض على مستوى واحد."
    elif min(daily.sizes["lat"], daily.sizes["lon"]) < 2:
        problem = "يتطلب التشخيص نقطتين على الأقل على كل محور."
    else:
        problem = ""
        data = daily if "time" in daily.dims else daily.expand_dims(time=[0])
        data = data.assign_coords(lon=(data.lon + 180) % 360 - 180).sortby("lon").sortby("lat")
        data = data.transpose("time", "lat", "lon") * scale
        if not (np.all(np.diff(data.lat) > 0) and np.all(np.diff(data.lon) > 0)):
            problem = "تتكرر إحداثيات داخل الشبكة."

    results = []
    for code, label, measure, args, detail in tasks:
        try:
            if problem:
                raise CoverageError(problem)
            metrics = measure(data, *args)
            results.append(dict(id=code, label=label, status="computed", detail=detail, metrics=metrics))
        except CoverageError as error:
            results.append(dict(id=code, label=label, status="insufficient", detail=str(error), metrics={}))
    return results
