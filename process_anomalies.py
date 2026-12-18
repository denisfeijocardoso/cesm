"""Calcula forecast e anomalias CESM de 2026 em relação a 1993–2012."""

import argparse
from datetime import datetime, timezone
import logging
from pathlib import Path

import numpy as np
import xarray as xr

from config import (
    FORECAST_YEAR,
    INIT_MONTH,
    MEMBERS,
    OUTPUT_DIR,
    PERIODS,
    SST_PERIODS,
    get_model_variant,
)
from utils.calculations import (
    kelvin_to_celsius,
    precipitation_son,
    prect_to_monthly_mm,
    sst_son,
)
from utils.io import discover_member_files

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast-year", type=int, default=FORECAST_YEAR)
    parser.add_argument("--init-month", type=int, default=INIT_MONTH)
    parser.add_argument("--variant", choices=("default", "cam7"), default="default")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR / "forecast")
    parser.add_argument(
        "--climatology-dir", type=Path, default=OUTPUT_DIR / "climatology"
    )
    return parser.parse_args()


def period_fields(monthly: xr.DataArray, son: xr.DataArray) -> xr.DataArray:
    """Combina SEP, OCT, NOV e SON em uma dimensão ``period``."""
    fields = [monthly.isel(time=index, drop=True) for index in range(3)] + [son]
    return xr.concat(fields, dim=xr.IndexVariable("period", list(PERIODS)))


def sst_period_fields(monthly: xr.DataArray) -> xr.DataArray:
    """Combina AUG–NOV e a média SEP–NOV em uma dimensão ``period``."""
    son = sst_son(monthly.isel(time=slice(1, None)))
    fields = [monthly.isel(time=index, drop=True) for index in range(4)] + [son]
    return xr.concat(fields, dim=xr.IndexVariable("period", list(SST_PERIODS)))


def build_output_dataset(
    forecast_member: xr.DataArray,
    climatology: xr.DataArray,
    units: str,
    long_name: str,
    forecast_year: int,
    init_month: int,
    aggregation: str,
) -> xr.Dataset:
    """Monta o produto com campos por membro e médias do ensemble."""
    climatology = climatology.sel(period=forecast_member.period)
    anomaly_member = forecast_member - climatology
    forecast_mean = forecast_member.mean("member", skipna=True)
    anomaly_mean = forecast_mean - climatology

    ds = xr.Dataset(
        {
            "forecast_member": forecast_member,
            "anomaly_member": anomaly_member,
            "forecast_ensemble_mean": forecast_mean,
            "anomaly_ensemble_mean": anomaly_mean,
            "climatology": climatology,
        }
    )
    ds["forecast_member"].attrs = {
        "long_name": f"{long_name} forecast by ensemble member",
        "units": units,
        "aggregation": aggregation,
    }
    ds["anomaly_member"].attrs = {
        "long_name": f"{long_name} anomaly by ensemble member",
        "units": units,
    }
    ds["forecast_ensemble_mean"].attrs = {
        "long_name": f"{long_name} ensemble-mean forecast",
        "units": units,
    }
    ds["anomaly_ensemble_mean"].attrs = {
        "long_name": f"{long_name} ensemble-mean anomaly",
        "units": units,
    }
    ds["climatology"].attrs = {
        "long_name": f"{long_name} 1993-2012 climatology",
        "units": units,
    }
    ds.attrs = {
        "model": "CESM",
        "forecast_year": forecast_year,
        "initialization_month": init_month,
        "climatology_period": "1993-2012",
        "members": ",".join(f"{member:02d}" for member in MEMBERS),
        "number_of_members": len(MEMBERS),
        "method": "Member forecast minus common 1993-2012 climatology; ensemble mean is the arithmetic member mean",
        "history": f"Created {datetime.now(timezone.utc).isoformat()} by process_anomalies.py",
    }
    return ds


def load_forecast_fields(args: argparse.Namespace) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """Carrega os membros; TSM inclui AUG e as demais variáveis SEP–NOV/SON."""
    variant = get_model_variant(getattr(args, "variant", "default"))
    data_dir = args.data_dir or variant.data_dir
    directory = data_dir / str(args.forecast_year) / f"{args.init_month:02d}"
    files = discover_member_files(directory, MEMBERS)
    by_member = dict(zip(MEMBERS, files))

    prect_members: list[xr.DataArray] = []
    sst_members: list[xr.DataArray] = []
    trefht_members: list[xr.DataArray] = []
    for member in MEMBERS:
        path = by_member[member]
        LOGGER.info("Processando membro %02d: %s", member, path.name)
        with xr.open_dataset(path) as ds:
            monthly = ds.sel(time=ds.time.dt.month.isin([9, 10, 11]))
            months = tuple(int(value) for value in monthly.time.dt.month.values)
            if months != (9, 10, 11):
                raise ValueError(f"{path}: meses SEP-NOV inválidos: {months}")

            prect = prect_to_monthly_mm(
                monthly.PRECT, monthly.time.dt.days_in_month
            ).load()
            prect_members.append(period_fields(prect, precipitation_son(prect)))

            sst_monthly = ds.sel(time=ds.time.dt.month.isin([8, 9, 10, 11]))
            sst_months = tuple(int(value) for value in sst_monthly.time.dt.month.values)
            if sst_months != (8, 9, 10, 11):
                raise ValueError(f"{path}: meses AUG-NOV inválidos: {sst_months}")
            sst_k = sst_monthly.SST.where(
                (sst_monthly.SST >= 270) & (sst_monthly.SST <= 330)
            )
            sst = kelvin_to_celsius(sst_k).load()
            sst_members.append(sst_period_fields(sst))
            trefht = kelvin_to_celsius(monthly.TREFHT).load()
            trefht_members.append(period_fields(trefht, trefht.mean("time")))

    member_coord = xr.IndexVariable("member", list(MEMBERS))
    return (
        xr.concat(prect_members, dim=member_coord),
        xr.concat(sst_members, dim=member_coord),
        xr.concat(trefht_members, dim=member_coord),
    )


def process(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    variant = get_model_variant(getattr(args, "variant", "default"))
    prect_forecast, sst_forecast, trefht_forecast = load_forecast_fields(args)
    prect_clim_path = args.climatology_dir / (
        f"{variant.file_prefix}_prect_climatology_1993-2012_init08.nc"
    )
    sst_clim_path = args.climatology_dir / (
        f"{variant.file_prefix}_sst_climatology_1993-2012_init08.nc"
    )
    trefht_clim_path = args.climatology_dir / (
        f"{variant.file_prefix}_trefht_climatology_1993-2012_init08.nc"
    )

    with xr.open_dataset(prect_clim_path) as source:
        prect_climatology = source.climatology.load()
    with xr.open_dataset(sst_clim_path) as source:
        sst_climatology = source.climatology.load()
    with xr.open_dataset(trefht_clim_path) as source:
        trefht_climatology = source.climatology.load()

    for forecast, climatology, name in (
        (prect_forecast, prect_climatology, "PRECT"),
        (sst_forecast, sst_climatology, "SST"),
        (trefht_forecast, trefht_climatology, "TREFHT"),
    ):
        if not (
            np.array_equal(forecast.lat, climatology.lat)
            and np.array_equal(forecast.lon, climatology.lon)
        ):
            raise ValueError(f"Grade de {name} incompatível com a climatologia")

    prect_ds = build_output_dataset(
        prect_forecast, prect_climatology, "mm", "CESM precipitation",
        args.forecast_year, args.init_month, "Monthly accumulation; SON is SEP+OCT+NOV",
    )
    sst_ds = build_output_dataset(
        sst_forecast, sst_climatology, "degC", "CESM sea surface temperature",
        args.forecast_year, args.init_month, "Monthly mean; SON is mean of SEP, OCT and NOV",
    )
    sst_ds.attrs["sst_mask"] = "270 K <= SST <= 330 K; derived from SST only"
    sst_ds.attrs["sst_conversion"] = "Absolute forecast converted from K to degC before subtracting degC climatology"
    trefht_ds = build_output_dataset(
        trefht_forecast, trefht_climatology, "degC", "CESM 2-metre air temperature",
        args.forecast_year, args.init_month, "Monthly mean; SON is mean of SEP, OCT and NOV",
    )
    for dataset in (prect_ds, sst_ds, trefht_ds):
        dataset.attrs["model"] = variant.title
        dataset.attrs["variant"] = variant.name

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prect_path = args.output_dir / f"{variant.file_prefix}_prect_anomaly_{args.forecast_year}_init{args.init_month:02d}.nc"
    sst_path = args.output_dir / f"{variant.file_prefix}_sst_anomaly_{args.forecast_year}_init{args.init_month:02d}.nc"
    trefht_path = args.output_dir / f"{variant.file_prefix}_trefht_anomaly_{args.forecast_year}_init{args.init_month:02d}.nc"
    encoding = {
        name: {"zlib": True, "complevel": 4, "dtype": "float32"}
        for name in prect_ds.data_vars
    }
    prect_ds.to_netcdf(prect_path, encoding=encoding)
    sst_ds.to_netcdf(sst_path, encoding=encoding)
    trefht_ds.to_netcdf(trefht_path, encoding=encoding)
    return prect_path, sst_path, trefht_path


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    prect_path, sst_path, trefht_path = process(parse_args())
    LOGGER.info("Criado: %s", prect_path)
    LOGGER.info("Criado: %s", sst_path)
    LOGGER.info("Criado: %s", trefht_path)


if __name__ == "__main__":
    main()
