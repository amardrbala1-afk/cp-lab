"""Render fresh research maps from a two-dimensional geographic field."""

import io
import re
import textwrap
import threading
import zipfile
from functools import lru_cache
from pathlib import Path

import arabic_reshaper
import cartopy.crs as ccrs
import numpy as np
import shapefile
from bidi.algorithm import get_display
from matplotlib import colors, ft2font, patheffects
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Ellipse
from matplotlib.path import Path as PlotPath
from matplotlib.ticker import MaxNLocator
from shapely.geometry import box, shape
from shapely.strtree import STRtree

from .models import FIELDS

ASSETS = Path(__file__).parent / "assets"
DRAW_LOCK = threading.Lock()  # Label layout and contour rendering use Matplotlib's font cache.
GEODETIC = ccrs.PlateCarree()
INK = "#183241"
MUTED = "#486373"
TEAL = "#16746f"
KIND_LABELS = {
    "actual": "القيم الفعلية", "climatology": "المعدل المناخي",
    "anomaly": "الشذوذ عن المعدل", "standardized": "الشذوذ المعياري",
    "accumulation": "الهطول التراكمي", "percent": "النسبة إلى المعدل",
    "relative": "الانحراف المطري النسبي", "percentile": "الرتبة المئينية",
    "probability": "احتمال التجاوز", "spread": "تشتت النظائر",
    "comparison": "الفرق بين معدلين",
}
DIVERGING = {"anomaly", "standardized", "relative", "comparison"}
CONTOUR_KINDS = {"actual", "climatology", "anomaly", "comparison"}


def _label(value):
    value = str(value)
    if not getattr(ft2font, "__libraqm_version__", None) and re.search(r"[\u0600-\u06ff]", value):
        return get_display(arabic_reshaper.reshape(value))
    return value


@lru_cache(maxsize=2)
def _geometries(layer):
    with zipfile.ZipFile(ASSETS / f"{layer}.zip") as archive:
        with shapefile.Reader(shp=io.BytesIO(archive.read(f"{layer}.shp")),
                              shx=io.BytesIO(archive.read(f"{layer}.shx"))) as reader:
            geometries = [shape(record.__geo_interface__) for record in reader.iterShapes()]
    return STRtree(geometries)


def _features(axis, extent, layer, color, linewidth):
    west, east, south, north = extent
    tree = _geometries(layer)
    # The layer uses [-180, 180]. Query both pieces of a dateline-crossing extent.
    west = (west + 180) % 360 - 180
    end = west + (east - extent[0])
    rectangles = [(west, min(180, end))]
    if end > 180:
        rectangles.append((-180, end - 360))
    indices = np.unique(np.concatenate([tree.query(box(a, south, b, north)) for a, b in rectangles]))
    axis.add_geometries(tree.geometries[indices], crs=GEODETIC, facecolor="none",
                        edgecolor=color, linewidth=linewidth, zorder=4)


def _projection(name, bounds):
    west, east, south, north = bounds
    center = (east + west) / 2
    if name == "lambert":
        if east - west > 180 or north - south > 120:
            raise ValueError("إسقاط لامبرت المخروطي يتطلب نطاقًا إقليميًا")
        center_lat = (south + north) / 2
        # Two secant parallels must not sum to zero around the equator.
        parallels = (south + (north - south) / 4, north - (north - south) / 4)
        if abs(sum(parallels)) < 1e-6:
            parallels = (5, 25)
        return ccrs.LambertConformal(central_longitude=center, central_latitude=center_lat,
                                     standard_parallels=parallels,
                                     cutoff=-89 if sum(parallels) > 0 else 89)
    if name == "robinson":
        return ccrs.Robinson(central_longitude=center)
    if name == "plate":
        return ccrs.PlateCarree(central_longitude=center)
    raise ValueError("إسقاط جغرافي غير معروف")


def _scale(values, field, kind, unit):
    low, high = np.nanmin(values), np.nanmax(values)
    if kind in {"percentile", "probability"}:
        upper = 1 if unit in ("1", "fraction") and kind != "percentile" else 100
        return "viridis", colors.Normalize(0, upper)
    if kind in DIVERGING or kind == "percent":
        midpoint = 100 if kind == "percent" else 0
        radius = max(abs(low - midpoint), abs(high - midpoint), 1e-6)
        palette = "BrBG" if field == "rain" else "RdBu_r"
        return palette, colors.TwoSlopeNorm(midpoint, midpoint - radius, midpoint + radius)
    if low == high:
        padding = max(abs(low) * 0.005, 1e-6)
        low, high = low - padding, high + padding
    if field == "rain" and kind != "spread":
        return "YlGnBu", colors.Normalize(min(0, low), high)
    return ("magma" if kind == "spread" else "viridis"), colors.Normalize(low, high)


def _contours(axis, lon, lat, array, crs, step):
    low, high = np.nanmin(array), np.nanmax(array)
    if low == high:
        return
    if step is None:
        levels = MaxNLocator(9).tick_values(low, high)
    else:
        if not np.isfinite(step) or step <= 0 or (high-low)/step > 120:
            raise ValueError("اختر فاصلًا موجبًا ينتج حتى 120 خط تساوٍ")
        levels = np.arange(np.ceil(low / step) * step, high, step)
    levels = levels[(levels > low) & (levels < high)]
    if levels.size:
        if np.isclose(lon[-1] - lon[0] + np.median(np.diff(lon)), 360):
            lon = np.append(lon, lon[0] + 360)
            array = np.column_stack((array, array[:, 0]))
        lines = axis.contour(lon, lat, array, levels=levels, transform=crs,
                             colors="#24313a", linewidths=.55, alpha=.85, zorder=3)
        for label in axis.clabel(lines, fmt="%g", fontsize=7, inline_spacing=3):
            label.set_path_effects([patheffects.withStroke(linewidth=1.5, foreground="#fbfbfb")])


def _brand(fig):
    symbol = fig.add_axes([.046, .904, .051, .07], aspect="equal")
    symbol.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2))
    symbol.set_axis_off()
    symbol.add_patch(Circle((0, 0), 1, facecolor=TEAL, edgecolor="none"))
    symbol.add_patch(Ellipse((0, 0), .86, 1.92, angle=-20, fill=False, edgecolor="white", lw=1))
    symbol.add_patch(Ellipse((0, 0), 1.93, .66, angle=-20, fill=False, edgecolor="white", lw=1))
    fig.text(.106, .952, _label("كوكب المناخ"), fontsize=14, weight="bold", color=INK, va="center")
    fig.text(.106, .923, "CP-LAB", fontsize=9, weight="bold", color=TEAL, va="center")


def render_png(lat, lon, values, *, field, unit, kind, source, period, baseline, bounds,
               projection, width, height, years="", step=None):
    """Render exactly width × height pixels; no computed grids are cached here."""
    if not (320 <= width <= 6000 and 240 <= height <= 6000 and width * height <= 16_000_000):
        raise ValueError("أبعاد الصورة غير مدعومة")
    west, east, south, north = map(float, bounds)
    if east < west:
        east += 360
    if not (0 < east-west <= 360 and -90 <= south < north <= 90):
        raise ValueError("إحداثيات المجال غير صالحة")
    bounds = west, east, south, north
    x, y, z = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float), np.asarray(values, dtype=float)
    if (x.ndim != 1 or y.ndim != 1 or z.shape != (y.size, x.size) or min(z.shape) < 2
            or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
            or np.any(np.abs(y) > 90) or not np.isfinite(z).any()):
        raise ValueError("تحتاج الخريطة إلى شبكة إحداثيات وقيم صالحة")
    center = (west + east) / 2
    x = (x - center + 180) % 360 - 180
    order_x, order_y = np.argsort(x), np.argsort(y)
    x, y, z = x[order_x], y[order_y], z[np.ix_(order_y, order_x)]
    if np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0):
        raise ValueError("إحداثيات الشبكة تتضمن نقاطًا مكررة")
    z = np.where(np.isfinite(z), z, np.nan)
    field_id, _, pressure_level = str(field).partition(" ")
    field_label = FIELDS.get(field_id, field_id)
    if pressure_level:
        field_label = f"{field_label} {pressure_level}"
    title = f"{field_label} · {KIND_LABELS.get(kind, kind)}"
    metadata = {
        "Title": title, "Author": "كوكب المناخ | Climate Planet Research Laboratory",
        "Source": str(source), "Period": str(period), "Baseline": str(baseline),
        "Years": str(years), "Unit": str(unit), "Projection": projection, "Extent": str(bounds),
        "Boundaries": "Natural Earth, 1:50m (public domain)",
    }
    with DRAW_LOCK:
        dpi = width / 12
        fig = Figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="white")
        canvas = FigureCanvasAgg(fig)
        axis = fig.add_axes([.055, .195, .89, .682], projection=_projection(projection, bounds))
        coord = ccrs.PlateCarree(central_longitude=center)
        if east - west >= 359.99 and north - south >= 179.99:
            axis.set_global()
        else:
            axis.set_extent([west-center, east-center, south, north], crs=coord)
            if projection != "plate" and east-west < 359.99:
                # Follow the geographic domain edges through the map projection.
                xs = np.linspace(west-center, east-center, 160)
                ys = np.linspace(south, north, 160)
                perimeter = np.concatenate((
                    np.column_stack((xs, np.full_like(xs, south))),
                    np.column_stack((np.full_like(ys, xs[-1]), ys)),
                    np.column_stack((xs[::-1], np.full_like(xs, north))),
                    np.column_stack((np.full_like(ys, xs[0]), ys[::-1])),
                ))
                axis.set_boundary(PlotPath(perimeter, closed=True), transform=coord)
        axis.set_facecolor("#e9eef1")
        cmap, norm = _scale(z, field_id, kind, unit)
        mesh = axis.pcolormesh(x, y, np.ma.masked_invalid(z), transform=coord,
                               cmap=cmap, norm=norm, shading="auto", zorder=1)
        if kind in CONTOUR_KINDS and field_id in {"hgt", "slp"}:
            _contours(axis, x, y, z, coord, step)
        _features(axis, bounds, "ne_50m_admin_0_boundary_lines_land", "#494f57", .45)
        _features(axis, bounds, "ne_50m_coastline", "#1d2f3a", .76)
        grid = axis.gridlines(crs=GEODETIC, draw_labels=(projection == "plate"),
                              linewidth=.4, color="#415763", alpha=.45, linestyle=":")
        grid.top_labels = grid.right_labels = False
        grid.xlabel_style = grid.ylabel_style = {"size": 8, "color": MUTED}
        axis.spines["geo"].set_edgecolor("#9cb0b6")
        axis.spines["geo"].set_linewidth(.7)
        _brand(fig)
        fig.text(.95, .949, _label(title), ha="right", va="center", color=INK, weight="bold", fontsize=16)
        fig.text(.95, .909, _label(str(period)), ha="right", va="center", color=MUTED, fontsize=10)
        bar = fig.colorbar(mesh, cax=fig.add_axes([.20, .128, .60, .018]), orientation="horizontal")
        bar.ax.tick_params(labelsize=9, length=3, color=MUTED, labelcolor=INK)
        bar.outline.set_edgecolor("#91a7ad")
        bar.set_label(_label(str(unit)), color=INK, fontsize=10, labelpad=2)
        fig.text(.05, .042, _label(textwrap.shorten(str(source), width=52, placeholder="…")),
                 fontsize=9, color=INK)
        fig.text(.95, .042, _label(f"المرجع المناخي  {baseline}"), fontsize=9, color=INK, ha="right")
        if years:
            fig.text(.95, .018, _label(textwrap.shorten(f"السنوات  {years}", width=105, placeholder="…")),
                     fontsize=8, color=MUTED, ha="right")
        fig.text(.05, .018, "Natural Earth · 1:50m", fontsize=8, color=MUTED)
        output = io.BytesIO()
        canvas.print_png(output, metadata=metadata)
        return output.getvalue()
