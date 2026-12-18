#!/usr/bin/env python3
"""Gera séries regionais diárias, semanais e mensais e o mapa da caixa do Sul."""

import argparse
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.basemap import Basemap
import numpy as np
import xarray as xr

from gerar_paineis import BASE, DAYS, EXTENT, FIGURES, MONTHS, model_daily_fields, observed_daily_fields


BOX = (-58, -47, -34, -22)
CASES = (("controle", "Controle · CI 01/01/1998", "#215d9a"),
         ("ic_nov_2026", "Experimento · CI 01/11/2026", "#c45524"))


def cell_edges(centers):
    midpoints = (centers[:-1] + centers[1:]) / 2
    return np.r_[2 * centers[0] - midpoints[0], midpoints, 2 * centers[-1] - midpoints[-1]]


def area_weights(field, box):
    lon = field.lon.values
    lat_edges = cell_edges(field.lat.values)
    if box is None:
        # The longitude cells wrap around the globe, and the latitude cells reach the poles.
        lon_gaps = np.diff(np.r_[lon, lon[0] + 360])
        lon_widths = (lon_gaps + np.roll(lon_gaps, 1)) / 2
        lat_edges[[0, -1]] = [-90, 90]
    else:
        west, east, south, north = box
        lon_widths = np.diff(np.clip(cell_edges(lon), west, east))
        lat_edges = np.clip(lat_edges, south, north)
    lat_weights = np.diff(np.sin(np.deg2rad(lat_edges)))
    return xr.DataArray(np.outer(lat_weights, np.deg2rad(lon_widths)),
                        coords={"lat": field.lat, "lon": field.lon}, dims=("lat", "lon"))


def area_mean_series(fields, scale, offset, box):
    stacked = xr.concat([fields[day] for day in DAYS], dim="day", join="exact")
    values = stacked.weighted(area_weights(stacked, box)).mean(("lat", "lon")).values
    if not np.isfinite(values).all():
        raise ValueError("A média espacial tem dias sem dados válidos.")
    return values * scale + offset


def groups():
    months = [np.flatnonzero(np.datetime_as_string(DAYS, unit="D").astype("U7") == f"1998-{month}")
              for month in MONTHS]
    weeks = [part for month in months
             for part in (month[:7], month[7:14], month[14:21], month[21:])]
    if not np.array_equal(np.concatenate(weeks), np.arange(len(DAYS))):
        raise ValueError("Os intervalos semanais devem cobrir todos os dias uma vez.")
    return weeks, months


def plot_series(path, panels, title, region, x, buckets=None, labels=None):
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.4), sharex=True)
    fig.subplots_adjust(left=0.10, right=0.975, bottom=0.08, top=0.84, hspace=0.27)
    fig.suptitle(f"{title} - {region} - Janeiro a Abril de 1998", fontsize=16)
    for ax, (ylabel, curves) in zip(axes, panels):
        for name, color, values in curves:
            y = values if buckets is None else [values[indices].mean() for indices in buckets]
            ax.plot(x, y, color=color, label=name, linewidth=1.8,
                    linestyle="--" if name in {"GPCP", "ERA5"} else "-",
                    marker="o" if buckets is not None else None, markersize=4)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.tick_params(labelsize=12)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), borderaxespad=0,
                  frameon=False, ncols=3, fontsize=12)
        if ylabel.startswith("Precipitação"):
            if region != "Global" or buckets is None:
                ax.set_ylim(bottom=0)
            if region == "Global":
                ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    if labels is None:
        ticks = [date(1998, int(month), day) for month in MONTHS for day in (1, 15)]
        axes[-1].set_xticks(ticks)
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
        axes[-1].set_xlim(DAYS[0], DAYS[-1])
    else:
        axes[-1].set_xticks(x, labels)
        if len(labels) == 16:
            for ax in axes:
                for boundary in (3.5, 7.5, 11.5):
                    ax.axvline(boundary, color="#888888", linewidth=0.8, linestyle=":")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_box(path):
    fig, ax = plt.subplots(figsize=(6.6, 7.2), layout="constrained")
    view = Basemap(projection="cyl", llcrnrlon=EXTENT[0], urcrnrlon=EXTENT[1],
                   llcrnrlat=EXTENT[2], urcrnrlat=EXTENT[3], resolution="l", ax=ax)
    view.drawmapboundary(fill_color="#dfedf6")
    view.fillcontinents(color="#f2f0e9", lake_color="#dfedf6")
    view.drawcoastlines(linewidth=0.7)
    view.drawcountries(linewidth=0.55)
    view.drawparallels(np.arange(-50, 16, 10), labels=[1, 0, 0, 0],
                       linewidth=0.35, color="#808080", fontsize=8)
    view.drawmeridians(np.arange(-80, -29, 10), labels=[0, 0, 0, 1],
                       linewidth=0.35, color="#808080", fontsize=8)
    west, east, south, north = BOX
    ax.add_patch(Rectangle((west, south), east - west, north - south,
                           facecolor="#c7383426", edgecolor="#b32d2d", linewidth=2))
    ax.set_title("Caixa de média espacial no Sul do Brasil\n58°O a 47°O · 34°S a 22°S", pad=12)
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=BASE / "cesm/curso")
    parser.add_argument("--gpcp-root", type=Path, default=BASE / "subseasonal/obs/gpcp")
    parser.add_argument("--era5-root", type=Path, default=BASE / "subseasonal/obs/era5")
    parser.add_argument("--output", type=Path, default=FIGURES)
    parser.add_argument("--somente-diario", action="store_true")
    parser.add_argument("--global", dest="global_mean", action="store_true",
                        help="Gera as séries de média global")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    box = None if args.global_mean else BOX
    region, prefix = ("Global", "series_global") if args.global_mean else ("Sul do Brasil", "series_sul")

    panels = []
    configurations = (
        ("PRECT", "Precipitação (mm/dia)", 86400000, 0, "GPCP", args.gpcp_root),
        ("TREFHT", "Temperatura a 2 m (°C)", 1, -273.15, "ERA5", args.era5_root),
    )
    for variable, ylabel, scale, offset, source, root in configurations:
        curves = []
        for directory, name, color in CASES:
            fields = model_daily_fields(args.model_root / directory, variable)
            curves.append((name, color, area_mean_series(fields, scale, offset, box)))
        observed = observed_daily_fields(root, source)
        if source == "GPCP":
            # Some missing values are stored as negative numbers without a NetCDF fill marker.
            observed = {day: field.where(field >= 0) for day, field in observed.items()}
        curves.append((source, "#292929", area_mean_series(observed, 1, 0, box)))
        panels.append((ylabel, curves))

    _, rain_curves = panels[0]
    cumulative_rain = [(name, color, np.cumsum(values))
                       for name, color, values in rain_curves]
    daily_panels = [("Precipitação acumulada (mm)", cumulative_rain), panels[1]]
    plot_series(args.output / f"{prefix}_diarias.png", daily_panels, "Séries Diárias", region, DAYS)
    if args.somente_diario:
        return
    weeks, months = groups()
    plot_series(args.output / f"{prefix}_semanais.png", panels, "Séries Semanais",
                region, range(16), weeks,
                [f"S{week}-{month}" for month in range(1, 5) for week in range(1, 5)])
    plot_series(args.output / f"{prefix}_mensais.png", panels, "Séries Mensais",
                region, range(4), months, [f"M{month}" for month in range(1, 5)])
    if not args.global_mean:
        plot_box(args.output / "mapa_caixa_sul.png")


if __name__ == "__main__":
    main()
