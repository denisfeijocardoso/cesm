#!/usr/bin/env python3
"""Gera os painéis semanais, mensais e trimestrais do experimento CESM."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from mpl_toolkits.basemap import Basemap
import numpy as np
import xarray as xr


BASE = Path("/dados/mmclima/multimodelo")
HERE = Path(__file__).resolve().parent
FIGURES = BASE / "cesm/curso/figuras"

# Support running this file directly as well as importing it from the course scripts.
sys.path.insert(0, str(HERE.parents[1]))
from seasonal.src.plotting.palettes import forecast_palette
START = np.datetime64("1998-01-01", "D")
DAYS = START + np.arange(120)
MONTHS = ("01", "02", "03", "04")
COLUMNS = ("1–7 Jan", "8–14 Jan", "15–21 Jan", "22–28 Jan",
           "Janeiro", "Fevereiro", "Março", "Abril", "JFM")
EXTENT = (-85, -30, -57, 15)
GLOBAL_EXTENT = (-180, 180, -90, 90)
RAIN_BOUNDS = [0.5, 2, 4, 6, 8, 10, 12, 16]
RAIN_COLORS = ["#fff8c6", "#ffe36b", "#ffab46", "#bce6fa",
               "#77c9f0", "#3c91d0", "#1757a5"]
# Discrete absolute-temperature scale shared by the seasonal and subseasonal forecasts.
TEMPERATURE_BOUNDS = (-30, -27, -24, -21, -18, -15, -12, -8, -4,
                      4, 8, 12, 15, 18, 21, 24, 27, 30)
TEMPERATURE_COLOR_IDS = (100, 83, 82, 84, 85, 86, 87, 88, 89, 90,
                         91, 92, 93, 94, 95, 96, 97, 98, 99)
SST_BOUNDS = tuple(range(0, 31, 2))
SST_COLOR_IDS = (0, 83, 84, 85, 86, 87, 88, 89, 90, 91,
                 92, 93, 94, 95, 96, 98, 99)
DIFFERENCE_LEVELS = {
    "mm/dia": (4, 6, 10),
    "°C": (5, 7, 9, 11, 13, 15),
}
VARIABLES = {
    "precipitacao": ("PRECT", "Precipitação", "mm/dia", "GPCP"),
    "t2m": ("TREFHT", "Temperatura do ar a 2 m", "°C", "ERA5"),
    "tsm": ("SST", "Temperatura da superfície do mar", "°C", None),
}



def temperature_palette(bounds, color_ids):
    forecast_colors = forecast_palette()
    colors = [forecast_colors[color_id] for color_id in color_ids]
    cmap = ListedColormap(colors[1:-1]).with_extremes(under=colors[0], over=colors[-1])
    return {"cmap": cmap, "norm": BoundaryNorm(bounds, cmap.N)}


def spatial_field(field):
    field = field.squeeze(drop=True).reset_coords(drop=True)
    coordinates = {"latitude": "lat", "longitude": "lon"}
    field = field.rename({key: val for key, val in coordinates.items() if key in field.dims})
    field = field.assign_coords(lon=(field.lon + 180) % 360 - 180)
    return field.sortby("lat").sortby("lon").transpose("lat", "lon").load()


def read_field(path, variable, ocean_only=False):
    with xr.open_dataset(path, decode_times=False) as ds:
        field = ds[variable]
        if ocean_only:
            field = field.where(ds.LANDFRAC < 0.5)
        return spatial_field(field)


def daily_mean(fields, skipna=False):
    return xr.concat(fields, dim="sample", join="exact").mean("sample", skipna=skipna)


def periods(weeks, months):
    first_quarter = xr.concat(months[:3], dim="month", join="exact")
    weights = xr.DataArray([31, 28, 31], dims="month")
    quarter = first_quarter.weighted(weights).mean("month", skipna=False)
    return [*weeks, *months, quarter]


def model_daily_fields(root, variable, days=DAYS):
    daily = {}
    seen = set()
    for path in sorted(root.glob("*.h1*.press.nc")):
        with xr.open_dataset(path) as ds:
            stamp, = ds.time.values.astype("datetime64[s]")
        day = stamp.astype("datetime64[D]")
        if stamp == START or day not in DAYS:
            continue
        if day in seen:
            raise ValueError(f"Dia duplicado em {root}: {day}")
        seen.add(day)
        if day in days:
            daily[day] = read_field(path, variable, ocean_only=variable == "SST")
    if seen != set(DAYS):
        raise ValueError(f"Dias ausentes em {root}: {sorted(set(DAYS) - seen)}")
    return daily


def model_maps(root, variable, scale, offset):
    daily = model_daily_fields(root, variable, DAYS[:28])
    weeks = [daily_mean([daily[day] for day in DAYS[i:i + 7]])
             for i in range(0, 28, 7)]
    months = []
    for month in MONTHS:
        path, = root.glob(f"*.h0*.1998-{month}.press.nc")
        months.append(read_field(path, variable, ocean_only=variable == "SST"))
    return [field * scale + offset for field in periods(weeks, months)]


def observed_daily_fields(root, source):
    daily = {}
    if source == "GPCP":
        files = [root] if root.is_file() else sorted(root.rglob("*1998*.nc*"))
        for path in files:
            with xr.open_dataset(path) as ds:
                dates = ds.time.values.astype("datetime64[D]")
                var = next(name for name in ("precip", "prec", "precipitation")
                           if name in ds.data_vars)
                units = ds[var].attrs.get("units", "")
                if units not in {"mm/day", "mm/d", "mm day-1", "mm d-1", "mm day**-1"}:
                    raise ValueError(f"Unidade GPCP inesperada em {path}: {units}")
                for index, day in enumerate(dates):
                    if day in DAYS:
                        if day in daily:
                            raise ValueError(f"Dia duplicado no GPCP: {day}")
                        daily[day] = spatial_field(ds[var].isel(time=index, drop=True))
    else:
        for day in DAYS:
            path = root / "1998" / f"era5_t2mt_daily_{str(day).replace('-', '')}.nc"
            if path.is_file():
                daily[day] = read_field(path, "t2m") - 273.15
    missing = set(DAYS) - daily.keys()
    if missing:
        raise FileNotFoundError(f"{source}: {len(missing)} dias ausentes em {root}; "
                                f"primeira data ausente: {min(missing)}")
    return daily


def observed_maps(root, source, mask_invalid_rain=False):
    daily = observed_daily_fields(root, source)
    if mask_invalid_rain:
        daily = {day: field.where(field >= 0) for day, field in daily.items()}
    weeks = [daily_mean([daily[day] for day in DAYS[i:i + 7]], skipna=mask_invalid_rain)
             for i in range(0, 28, 7)]
    months = [daily_mean([daily[day] for day in DAYS if str(day)[5:7] == month],
                         skipna=mask_invalid_rain)
              for month in MONTHS]
    return periods(weeks, months)


def cyclic_longitudes(field):
    first = field.isel(lon=slice(0, 1))
    last = field.isel(lon=slice(-1, None))
    return xr.concat([last.assign_coords(lon=last.lon - 360), field,
                      first.assign_coords(lon=first.lon + 360)], dim="lon")


def plot_panel(path, title, units, labels, rows,
               columns=COLUMNS, extent=EXTENT, *, sea_surface=False):
    global_view = extent == GLOBAL_EXTENT
    figsize = (16, 9) if global_view else (19, 2.5 * len(rows) + 1.6)
    fig, axes = plt.subplots(len(rows), len(columns), figsize=figsize)
    if global_view:
        left = 0.098 if len(columns) == 5 else 0.083
        fig.subplots_adjust(left=left, right=0.995, bottom=0.115, top=0.90,
                            wspace=0.035, hspace=0.09)
    else:
        fig.subplots_adjust(left=0.105, right=0.985, bottom=0.15, top=0.865,
                            wspace=0.08, hspace=0.16)
    positive_levels = (4, 6, 10) if sea_surface else DIFFERENCE_LEVELS[units]
    diff_bounds = tuple(-value for value in reversed(positive_levels)) + positive_levels
    diff_colors = matplotlib.colormaps["RdBu" if units == "mm/dia" else "RdBu_r"](
        np.linspace(0, 1, len(diff_bounds) + 1)
    )
    diff_colors[len(diff_colors) // 2] = (1, 1, 1, 1)
    diff_cmap = ListedColormap(diff_colors[1:-1]).with_extremes(
        under=diff_colors[0], over=diff_colors[-1]
    )
    diff_norm = BoundaryNorm(diff_bounds, diff_cmap.N)
    map_view = Basemap(projection="cyl", llcrnrlon=extent[0], urcrnrlon=extent[1],
                       llcrnrlat=extent[2], urcrnrlat=extent[3], resolution="c")
    if units == "mm/dia":
        rain_cmap = ListedColormap(RAIN_COLORS).with_extremes(under="#ffffff", over="#082654")
        palette = {"cmap": rain_cmap, "norm": BoundaryNorm(RAIN_BOUNDS, rain_cmap.N)}
        colorbar_ticks = RAIN_BOUNDS
    else:
        bounds, color_ids = ((SST_BOUNDS, SST_COLOR_IDS) if sea_surface
                             else (TEMPERATURE_BOUNDS, TEMPERATURE_COLOR_IDS))
        palette = temperature_palette(bounds, color_ids)
        colorbar_ticks = bounds
    for i, (label, row) in enumerate(zip(labels, rows)):
        for j, ax in enumerate(axes[i]):
            ax.set_facecolor("#eeeeee")
            ax.set_xlim(*extent[:2])
            ax.set_ylim(*extent[2:])
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(columns[j], fontsize=15)
            if j == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=14)
            if row is None:
                ax.text(0.5, 0.5, "GPCP indisponível", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8)
                continue
            data = cyclic_longitudes(row[j]) if global_view else row[j]
            if i == 2:
                delta = ax.pcolormesh(data.lon, data.lat, data, cmap=diff_cmap,
                                      norm=diff_norm,
                                      shading="auto", rasterized=True)
            else:
                main = ax.pcolormesh(data.lon, data.lat, data, shading="auto",
                                     rasterized=True, **palette)
            map_view.drawcoastlines(ax=ax, linewidth=0.45)
            map_view.drawcountries(ax=ax, linewidth=0.3)
    heading = title if global_view else (
        f"{title} - CESM(CAM6 - Exp: FHISTC) - Previsão de Janeiro a Abril de 1998"
    )
    fig.suptitle(heading, fontsize=24, y=0.98 if global_view else 0.965)
    bar_y = 0.059 if global_view else 0.075
    temperature = units == "°C"
    main_box = [0.13, bar_y, 0.54, 0.022] if temperature else [0.17, bar_y, 0.31, 0.018]
    delta_box = [0.70, bar_y, 0.28, 0.018] if temperature else [0.56, bar_y, 0.31, 0.018]
    main_bar = fig.colorbar(main, cax=fig.add_axes(main_box),
                            orientation="horizontal", extend="both", ticks=colorbar_ticks,
                            format="%g" if colorbar_ticks is not None else None)
    delta_bar = fig.colorbar(delta, cax=fig.add_axes(delta_box),
                             orientation="horizontal", extend="both", ticks=diff_bounds,
                             format="%g", drawedges=True)
    for bar, label in ((main_bar, units), (delta_bar, f"Diferença ({units})")):
        bar.ax.tick_params(labelsize=8 if bar is delta_bar else (10 if temperature else 13))
        bar.set_label(label, fontsize=15)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_monthly_global_sst(model_root, output):
    map_view = Basemap(projection="cyl", resolution="c")
    palette = temperature_palette(SST_BOUNDS, SST_COLOR_IDS)
    for month, name in zip(MONTHS, COLUMNS[4:8]):
        control, experiment = [
            read_field(next((model_root / case).glob(f"*.h0*.1998-{month}.press.nc")),
                       "SST", ocean_only=True)
            for case in ("controle", "ic_nov_2026")
        ]
        xr.testing.assert_equal(control, experiment)
        data = cyclic_longitudes(control - 273.15)
        fig, ax = plt.subplots(figsize=(8, 4.2))
        fig.subplots_adjust(left=0.01, right=0.99, top=0.90, bottom=0.18)
        ax.set_title(f"{name} de 1998", fontsize=17)
        ax.set_xlim(*GLOBAL_EXTENT[:2])
        ax.set_ylim(*GLOBAL_EXTENT[2:])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor("#eeeeee")
        field = ax.pcolormesh(data.lon, data.lat, data, shading="auto", **palette)
        map_view.drawcoastlines(ax=ax, linewidth=0.45)
        bar = fig.colorbar(field, cax=fig.add_axes([0.10, 0.105, 0.80, 0.028]),
                           orientation="horizontal", extend="both", label="°C",
                           ticks=SST_BOUNDS)
        bar.ax.tick_params(labelsize=8)
        path = output / f"tsm_global_1998_{month}.png"
        fig.savefig(path, dpi=160, facecolor="white")
        plt.close(fig)
        print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=BASE / "cesm/curso")
    gpcp_cache = HERE / "gpcp_diario_1998_jan_abr.nc"
    parser.add_argument("--gpcp-root", type=Path,
                        default=gpcp_cache if gpcp_cache.is_file() else BASE / "subseasonal/obs/gpcp",
                        help="Arquivo NetCDF ou diretório de arquivos diários GPCP")
    parser.add_argument("--era5-root", type=Path, default=BASE / "subseasonal/obs/era5")
    parser.add_argument("--output", type=Path, default=FIGURES)
    parser.add_argument("--variaveis", nargs="+", choices=VARIABLES, default=list(VARIABLES))
    parser.add_argument("--permitir-gpcp-ausente", action="store_true")
    parser.add_argument("--global", dest="global_view", action="store_true",
                        help="Gera painéis globais separados e mapas mensais de TSM")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for key in args.variaveis:
        if args.global_view and key == "tsm":
            plot_monthly_global_sst(args.model_root, args.output)
            continue
        variable, title, units, obs = VARIABLES[key]
        scale, offset = (86400000, 0) if key == "precipitacao" else (1, -273.15)
        control = model_maps(args.model_root / "controle", variable, scale, offset)
        experiment = model_maps(args.model_root / "ic_nov_2026", variable, scale, offset)
        with xr.set_options(arithmetic_join="exact"):
            difference = [b - a for a, b in zip(control, experiment)]
        rows = [control, experiment, difference]
        labels = ["Controle\nCI 01/01/1998", "Experimento\nCI 01/11/2026", "DIF."]
        if obs:
            try:
                observed = observed_maps(args.gpcp_root if obs == "GPCP" else args.era5_root,
                                         obs, mask_invalid_rain=args.global_view and obs == "GPCP")
            except FileNotFoundError as error:
                if obs != "GPCP" or not args.permitir_gpcp_ausente:
                    raise
                print(error, flush=True)
                observed = None
            rows.append(observed)
            labels.append(obs)
        if args.global_view:
            for suffix, period, selection in (
                ("semanal", "Semanas de janeiro de 1998", slice(0, 4)),
                ("mensal_jfm", "Janeiro a abril de 1998 e JFM", slice(4, 9)),
            ):
                path = args.output / f"painel_{key}_global_{suffix}.png"
                subset = [row[selection] if row is not None else None for row in rows]
                heading = f"{title} global - {period}"
                plot_panel(path, heading, units, labels, subset,
                           COLUMNS[selection], GLOBAL_EXTENT)
                print(path, flush=True)
        else:
            path = args.output / f"painel_{key}.png"
            plot_panel(path, title, units, labels, rows, sea_surface=key == "tsm")
            print(path, flush=True)


if __name__ == "__main__":
    main()
