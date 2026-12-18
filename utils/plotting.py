"""Utilitários de mapas CESM inspirados no padrão visual do projeto seasonal."""

from dataclasses import dataclass
import os
from pathlib import Path
import re
import math

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import xarray as xr


@dataclass(frozen=True)
class Region:
    code: str
    name: str
    extent: tuple[float, float, float, float]
    lon_step: int
    lat_step: int


REGIONS = (
    Region("gl", "Global", (0, 360, -70, 70), 60, 30),
    Region("as", "América do Sul", (-90, -30, -60, 15), 10, 10),
)

SEASONAL_PALETTE = Path("/scripts/clima/produtos/site_forecast/tools/ccrgb.gs")
BRAZIL_UF_SHAPE = Path("/scripts/clima/denis/seasonal/src/plotting/shapes/BR_UF_2022.shp")
PRECIPITATION_COLOR_IDS = tuple(range(34, 19, -1))
T2M_POSITIVE_PROBABILITY_COLOR_IDS = (20, 22, 24, 25, 27, 29, 30, 32, 33, 34)
T2M_DARK_BLUE = (0 / 255, 0 / 255, 70 / 255)
T2M_ANOMALY_COLOR_IDS = tuple(range(47, 62))
VALID_PERIOD_LABELS = {
    "SEP": "Sep 2026",
    "OCT": "Oct 2026",
    "NOV": "Nov 2026",
    "SON": "SON 2026",
}


def load_seasonal_palette(path: Path = SEASONAL_PALETTE) -> list[tuple[float, float, float]]:
    """Lê as cores 34–20 da paleta GrADS usada pelo projeto seasonal."""
    colors: dict[int, tuple[float, float, float]] = {}
    for line in path.read_text(errors="ignore").splitlines():
        match = re.search(r"set\s+rgb\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", line, re.I)
        if match:
            color_id, red, green, blue = map(int, match.groups())
            colors[color_id] = (red / 255, green / 255, blue / 255)
    missing = [value for value in PRECIPITATION_COLOR_IDS if value not in colors]
    if missing:
        raise ValueError(f"Cores ausentes na paleta sazonal: {missing}")
    return [colors[value] for value in PRECIPITATION_COLOR_IDS]


def load_t2m_anomaly_palette(
    path: Path = SEASONAL_PALETTE,
) -> list[tuple[float, float, float]]:
    """Lê a paleta de anomalia de T2M (cores 47–61) do ``seasonal``."""
    colors: dict[int, tuple[float, float, float]] = {}
    for line in path.read_text(errors="ignore").splitlines():
        match = re.search(r"set\s+rgb\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", line, re.I)
        if match:
            color_id, red, green, blue = map(int, match.groups())
            colors[color_id] = (red / 255, green / 255, blue / 255)
    missing = [
        value for value in T2M_ANOMALY_COLOR_IDS
        if value not in colors
    ]
    if missing:
        raise ValueError(f"Cores de anomalia de T2M ausentes: {missing}")
    return [colors[value] for value in T2M_ANOMALY_COLOR_IDS]


def load_sst_palette(path: Path = SEASONAL_PALETTE) -> list[tuple[float, float, float]]:
    """Mantém a paleta usada nos mapas de SST já produzidos."""
    colors: dict[int, tuple[float, float, float]] = {}
    for line in path.read_text(errors="ignore").splitlines():
        match = re.search(r"set\s+rgb\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", line, re.I)
        if match:
            color_id, red, green, blue = map(int, match.groups())
            colors[color_id] = (red / 255, green / 255, blue / 255)
    return [T2M_DARK_BLUE, *(colors[value] for value in T2M_POSITIVE_PROBABILITY_COLOR_IDS)]


def plot_t2m_anomaly(
    data, region, levels, period, output, model_title="CESM",
    *, issued_label="Aug 2026", valid_label=None,
) -> None:
    """Gera mapa da anomalia de temperatura do ar a dois metros."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import cartopy.io.shapereader as shpreader
    from matplotlib.ticker import FuncFormatter

    field = prepare_map_data(data, region)
    cmap = ListedColormap(load_t2m_anomaly_palette())
    norm = BoundaryNorm(levels, cmap.N)
    central_longitude = 180 if region.code == "gl" else 0
    fig = plt.figure(figsize=(10.5, 8) if region.code == "gl" else (7.2, 8), dpi=150)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree(central_longitude=central_longitude))
    contour = ax.contourf(field.lon, field.lat, np.ma.masked_invalid(field.values),
                          levels=levels, cmap=cmap, norm=norm, extend="both",
                          transform=ccrs.PlateCarree(), antialiased=True)
    west, east, south, north = region.extent
    ax.set_extent([west, east, south, north], crs=ccrs.PlateCarree())
    ax.coastlines(linewidth=1.1, color="0.18")
    ax.add_feature(cfeature.BORDERS, linewidth=1.0, edgecolor="0.18")
    if region.code == "as" and BRAZIL_UF_SHAPE.exists():
        ax.add_geometries(shpreader.Reader(str(BRAZIL_UF_SHAPE)).geometries(),
                          crs=ccrs.PlateCarree(), facecolor="none", edgecolor="0.18",
                          linewidth=0.8, zorder=5)
    y_ticks = np.arange(math.ceil(south / region.lat_step) * region.lat_step,
                        north + 0.1, region.lat_step)
    ax.gridlines(draw_labels=False, linewidth=0.4, color="0.62", alpha=0.6,
                 xlocs=np.arange(west, east + 0.1, region.lon_step), ylocs=y_ticks)
    if region.code == "gl":
        ax.set_xticks(np.arange(-180, 180, region.lon_step))
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda value, position: _format_longitude(value + 180, position)))
    else:
        ax.set_xticks(np.arange(west, east + 0.1, region.lon_step), crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(FuncFormatter(_format_longitude))
    ax.set_yticks(y_ticks, crs=ccrs.PlateCarree())
    ax.yaxis.set_major_formatter(FuncFormatter(_format_latitude))
    ax.tick_params(labelsize=10)
    fig.subplots_adjust(left=0.07, right=0.96, bottom=0.18, top=0.94)
    colorbar = fig.colorbar(contour, ax=ax, orientation="horizontal", fraction=0.045,
                            pad=0.12, aspect=42, ticks=levels, spacing="uniform")
    colorbar.ax.tick_params(labelsize=9)
    colorbar.ax.xaxis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:g}"))
    ax.set_title(
        f"{model_title} Forecast - 2-Metre Temperature Anomaly (°C)\n"
        f"Issued in {issued_label}  Valid for {valid_label or VALID_PERIOD_LABELS[period]}  "
        "(Climatology 1993-2012)", fontsize=11, fontweight="normal", pad=9,
        linespacing=1.35,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def prepare_map_data(data: xr.DataArray, region: Region) -> xr.DataArray:
    """Normaliza longitude, recorta a região e fecha o domínio global."""
    west, east, south, north = region.extent
    result = data
    if west < 0:
        result = result.assign_coords(lon=(((result.lon + 180) % 360) - 180)).sortby("lon")
    else:
        result = result.assign_coords(lon=(result.lon % 360)).sortby("lon")
    result = result.sortby("lat")
    result = result.sel(lat=slice(south, north), lon=slice(west, east))
    if region.code == "gl":
        first = result.isel(lon=[0]).assign_coords(lon=[float(result.lon[0]) + 360])
        result = xr.concat([result, first], dim="lon")
    else:
        # Prolonga somente as células externas até o limite cartográfico. Isso
        # evita faixas vazias entre o último centro de grade e o recorte, sem
        # interpolar nem alterar os valores no interior do domínio.
        if float(result.lon[0]) > west:
            result = xr.concat(
                [result.isel(lon=[0]).assign_coords(lon=[west]), result], dim="lon"
            )
        if float(result.lon[-1]) < east:
            result = xr.concat(
                [result, result.isel(lon=[-1]).assign_coords(lon=[east])], dim="lon"
            )
        if float(result.lat[0]) > south:
            result = xr.concat(
                [result.isel(lat=[0]).assign_coords(lat=[south]), result], dim="lat"
            )
        if float(result.lat[-1]) < north:
            result = xr.concat(
                [result, result.isel(lat=[-1]).assign_coords(lat=[north])], dim="lat"
            )
    return result


def plot_precipitation_anomaly(
    data: xr.DataArray,
    region: Region,
    levels: tuple[int, ...],
    period: str,
    output: Path,
    model_title: str = "CESM",
    *,
    issued_label: str = "Aug 2026",
    valid_label: str | None = None,
) -> None:
    """Gera um mapa da anomalia média do ensemble em milímetros."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import cartopy.io.shapereader as shpreader
    from matplotlib.ticker import FuncFormatter

    field = prepare_map_data(data, region)
    colors = load_seasonal_palette()
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(levels, cmap.N)
    central_longitude = 180 if region.code == "gl" else 0

    fig = plt.figure(figsize=(10.5, 8) if region.code == "gl" else (7.2, 8), dpi=150)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree(central_longitude=central_longitude))
    contour = ax.contourf(
        field.lon, field.lat, np.ma.masked_invalid(field.values),
        levels=levels, cmap=cmap, norm=norm, extend="both",
        transform=ccrs.PlateCarree(), antialiased=True,
    )
    west, east, south, north = region.extent
    ax.set_extent([west, east, south, north], crs=ccrs.PlateCarree())
    ax.coastlines(linewidth=1.1, color="0.18")
    ax.add_feature(cfeature.BORDERS, linewidth=1.0, edgecolor="0.18")
    if region.code == "as" and BRAZIL_UF_SHAPE.exists():
        ax.add_geometries(
            shpreader.Reader(str(BRAZIL_UF_SHAPE)).geometries(),
            crs=ccrs.PlateCarree(), facecolor="none", edgecolor="0.18",
            linewidth=0.8, zorder=5,
        )
    y_ticks = np.arange(
        math.ceil(south / region.lat_step) * region.lat_step,
        north + 0.1,
        region.lat_step,
    )
    ax.gridlines(draw_labels=False, linewidth=0.4, color="0.62", alpha=0.6,
                 xlocs=np.arange(west, east + 0.1, region.lon_step), ylocs=y_ticks)
    if region.code == "gl":
        # Coordenadas do eixo na projeção centralizada em 180°. O formatador
        # reconverte para as longitudes geográficas mostradas no seasonal.
        ax.set_xticks(np.arange(-180, 180, region.lon_step))
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda value, position: _format_longitude(value + 180, position)
        ))
    else:
        ax.set_xticks(np.arange(west, east + 0.1, region.lon_step), crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(FuncFormatter(_format_longitude))
    ax.set_yticks(y_ticks, crs=ccrs.PlateCarree())
    ax.yaxis.set_major_formatter(FuncFormatter(_format_latitude))
    ax.tick_params(labelsize=10)

    fig.subplots_adjust(left=0.07, right=0.96, bottom=0.18, top=0.94)
    colorbar = fig.colorbar(contour, ax=ax, orientation="horizontal", fraction=0.045,
                            pad=0.12, aspect=42, ticks=levels, spacing="uniform")
    colorbar.ax.tick_params(labelsize=9)
    ax.set_title(
        f"{model_title} Forecast - Precipitation Anomaly (mm)\n"
        f"Issued in {issued_label}  Valid for {valid_label or VALID_PERIOD_LABELS[period]}  "
        "(Climatology 1993-2012)",
        fontsize=11, fontweight="normal", pad=9, linespacing=1.35,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def plot_sst_anomaly(
    data: xr.DataArray,
    region: Region,
    levels: tuple[float, ...],
    period: str,
    output: Path,
    model_title: str = "CESM",
    *,
    issued_label: str = "Aug 2026",
    valid_label: str | None = None,
) -> None:
    """Gera mapa de SST preenchido até a costa, sem usar máscara terrestre."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import cartopy.io.shapereader as shpreader
    from matplotlib.ticker import FuncFormatter
    from scipy.ndimage import distance_transform_edt

    field = prepare_map_data(data, region)
    values = np.asarray(field.values)
    invalid = ~np.isfinite(values)
    if invalid.all():
        raise ValueError("Campo de SST sem valores válidos")
    # Completa apenas a camada gráfica pelo vizinho oceânico mais próximo.
    # A terra é recoberta depois pela geometria vetorial; o dado não muda.
    nearest = distance_transform_edt(invalid, return_distances=False, return_indices=True)
    plot_values = values[tuple(nearest)]
    # Azul escuro adicional e vermelho mais escuro formam as extensões.
    # A base segue ``probability_positive`` de T2M, com branco no intervalo
    # neutro (-0.25, 0.25) e amarelo-claro em (0.25, 0.5).
    colors = load_sst_palette()
    cmap = ListedColormap(colors[1:-1])
    cmap.set_under(colors[0])
    cmap.set_over(colors[-1])
    norm = BoundaryNorm(levels, cmap.N)
    central_longitude = 180 if region.code == "gl" else 0

    fig = plt.figure(figsize=(10.5, 8) if region.code == "gl" else (7.2, 8), dpi=150)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree(central_longitude=central_longitude))
    contour = ax.contourf(
        field.lon, field.lat, plot_values,
        levels=levels, cmap=cmap, norm=norm, extend="both",
        transform=ccrs.PlateCarree(), antialiased=True, zorder=1,
    )
    west, east, south, north = region.extent
    ax.set_extent([west, east, south, north], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="white", edgecolor="none", zorder=2)
    ax.coastlines(linewidth=1.1, color="0.18", zorder=4)
    ax.add_feature(cfeature.BORDERS, linewidth=1.0, edgecolor="0.18", zorder=4)
    if region.code == "as" and BRAZIL_UF_SHAPE.exists():
        ax.add_geometries(
            shpreader.Reader(str(BRAZIL_UF_SHAPE)).geometries(),
            crs=ccrs.PlateCarree(), facecolor="none", edgecolor="0.18",
            linewidth=0.8, zorder=5,
        )
    y_ticks = np.arange(
        math.ceil(south / region.lat_step) * region.lat_step,
        north + 0.1,
        region.lat_step,
    )
    ax.gridlines(draw_labels=False, linewidth=0.4, color="0.62", alpha=0.6,
                 xlocs=np.arange(west, east + 0.1, region.lon_step), ylocs=y_ticks)
    if region.code == "gl":
        ax.set_xticks(np.arange(-180, 180, region.lon_step))
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda value, position: _format_longitude(value + 180, position)
        ))
    else:
        ax.set_xticks(np.arange(west, east + 0.1, region.lon_step), crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(FuncFormatter(_format_longitude))
    ax.set_yticks(y_ticks, crs=ccrs.PlateCarree())
    ax.yaxis.set_major_formatter(FuncFormatter(_format_latitude))
    ax.tick_params(labelsize=10)

    fig.subplots_adjust(left=0.07, right=0.96, bottom=0.18, top=0.94)
    colorbar = fig.colorbar(contour, ax=ax, orientation="horizontal", fraction=0.045,
                            pad=0.12, aspect=42, ticks=levels, spacing="uniform",
                            extend="both")
    colorbar.ax.tick_params(labelsize=9)
    colorbar.ax.xaxis.set_major_formatter(FuncFormatter(
        lambda value, position: f"{value:g}"
    ))
    ax.set_title(
        f"{model_title} Forecast - Sea Surface Temperature Anomaly (°C)\n"
        f"Issued in {issued_label}  Valid for {valid_label or VALID_PERIOD_LABELS[period]}  "
        "(Climatology 1993-2012)",
        fontsize=11, fontweight="normal", pad=9, linespacing=1.35,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _format_longitude(value: float, _position: int | None = None) -> str:
    lon = ((float(value) + 180) % 360) - 180
    if math.isclose(abs(lon), 180):
        return "180°"
    if math.isclose(lon, 0):
        return "0°"
    return f"{abs(lon):g}°{'E' if lon > 0 else 'W'}"


def _format_latitude(value: float, _position: int | None = None) -> str:
    lat = float(value)
    if math.isclose(lat, 0):
        return "EQ"
    return f"{abs(lat):g}°{'N' if lat > 0 else 'S'}"
