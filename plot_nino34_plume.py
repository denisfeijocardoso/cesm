"""Gera a pluma de anomalia de TSM do Niño 3.4 para o CESM."""

import argparse
import csv
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.lines import Line2D

from config import FORECAST_YEAR, INIT_MONTH, OUTPUT_DIR, get_model_variant

LOGGER = logging.getLogger(__name__)
FORECAST_PERIODS = ("AUG", "SEP", "OCT", "NOV")
MONTH_LABELS = ("Mar/26", "Apr/26", "May/26", "Jun/26", "Jul/26", "Aug/26", "Sep/26", "Oct/26", "Nov/26")
OBSERVED = np.array([0.03, 0.47, 0.94, 1.55, 2.03], dtype=float)
LINE_WIDTH = 1.8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast-year", type=int, default=FORECAST_YEAR)
    parser.add_argument("--init-month", type=int, default=INIT_MONTH)
    parser.add_argument("--variant", choices=("default", "cam7"), default="default")
    parser.add_argument("--input-file", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "figures" / "nino34")
    return parser.parse_args()


def nino34_member_anomalies(
    data: xr.DataArray, forecast_periods=FORECAST_PERIODS,
) -> xr.DataArray:
    """Retorna a média simples em 5S–5N, 170W–120W por membro e mês."""
    required_dims = {"member", "period", "lat", "lon"}
    if not required_dims.issubset(data.dims):
        raise ValueError(f"anomaly_member deve ter dimensões {sorted(required_dims)}; recebeu {data.dims}")

    periods = [str(value) for value in data.period.values]
    missing = [period for period in forecast_periods if period not in periods]
    if missing:
        raise ValueError(f"Períodos ausentes em anomaly_member: {missing}")

    normalized_lon = (data.lon % 360).astype(float)
    lat_mask = (data.lat >= -5.0) & (data.lat <= 5.0)
    lon_mask = (normalized_lon >= 190.0) & (normalized_lon <= 240.0)
    region = data.sel(period=list(forecast_periods)).where(lat_mask & lon_mask, drop=True)
    if region.sizes.get("lat", 0) == 0 or region.sizes.get("lon", 0) == 0:
        raise ValueError("A grade não contém pontos na região Niño 3.4")

    result = region.mean(("lat", "lon"), skipna=True)
    if bool(result.isnull().any()):
        raise ValueError("Há médias Niño 3.4 ausentes para um ou mais membros/períodos")
    return result


def write_csv(values: xr.DataArray, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["member", *MONTH_LABELS])
        for member in values.member.values:
            forecast = values.sel(member=member).values.astype(float)
            writer.writerow([int(member), *OBSERVED.tolist(), *forecast.tolist()])


def plot_plume(
    values: xr.DataArray,
    output: Path,
    model_title: str = "CESM",
) -> None:
    x = np.arange(len(MONTH_LABELS))
    fig, ax = plt.subplots(figsize=(12, 7))

    ax.plot(x[:5], OBSERVED, color="#163a5f", linestyle="--", linewidth=LINE_WIDTH, marker="o", markersize=5, zorder=4)
    for member in values.member.values:
        forecast = values.sel(member=member).values.astype(float)
        # O valor observado de julho ancora visualmente cada previsão.
        ax.plot(x[4:], np.concatenate(([OBSERVED[-1]], forecast)), color="#d62728", linewidth=LINE_WIDTH, zorder=2)
        ax.scatter(x[5:], forecast, color="#d62728", s=24, zorder=3)

    ensemble_mean = values.mean("member").values.astype(float)
    ax.plot(
        x[4:],
        np.concatenate(([OBSERVED[-1]], ensemble_mean)),
        color="black",
        linewidth=LINE_WIDTH,
        marker="o",
        markersize=5,
        zorder=5,
    )

    ax.axhline(0.0, color="0.35", linewidth=0.8, zorder=1)
    ax.set_xticks(x, MONTH_LABELS)
    ax.set_ylabel("Niño 3.4 SST anomaly (°C)")
    ax.set_title(
        f"NINO 3.4 SST anomaly - {model_title} Forecast from August 2026\n"
        "Monthly Mean Anomalies to 1993-2012 Climatology"
    )
    ax.grid(True, color="0.85", linewidth=0.7)
    ax.legend(
        handles=[
            Line2D([0], [0], color="#163a5f", linestyle="--", marker="o", linewidth=LINE_WIDTH, label="Obs. (OISST.v2.1)"),
            Line2D([0], [0], color="#d62728", marker="o", linewidth=LINE_WIDTH, label="CESM Members"),
            Line2D([0], [0], color="black", marker="o", linewidth=LINE_WIDTH, label="CESM Ensemble Mean"),
        ],
        loc="best",
        frameon=False,
    )
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def process(args: argparse.Namespace) -> tuple[Path, Path]:
    variant = get_model_variant(getattr(args, "variant", "default"))
    input_file = args.input_file or (
        OUTPUT_DIR / "forecast" / f"{variant.file_prefix}_sst_anomaly_{args.forecast_year}_init{args.init_month:02d}.nc"
    )
    with xr.open_dataset(input_file) as ds:
        if "anomaly_member" not in ds:
            raise ValueError(f"anomaly_member ausente em {input_file}")
        values = nino34_member_anomalies(ds.anomaly_member).load()

    if values.sizes.get("member") != 10:
        raise ValueError(f"Esperados 10 membros; encontrados {values.sizes.get('member', 0)}")

    stem = f"{variant.file_prefix}_nino34_sst_anomaly_plume_{args.forecast_year}_init{args.init_month:02d}"
    figure = args.output_dir / f"{stem}.png"
    table = args.output_dir / f"{stem}.csv"
    plot_plume(values, figure, variant.title)
    write_csv(values, table)
    return figure, table


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    figure, table = process(parse_args())
    LOGGER.info("Criado: %s", figure)
    LOGGER.info("Criado: %s", table)


if __name__ == "__main__":
    main()
