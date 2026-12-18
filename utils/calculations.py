"""Cálculos pequenos compartilhados pelo processamento CESM."""

import xarray as xr

SECONDS_PER_DAY = 86_400


def prect_to_monthly_mm(prect: xr.DataArray, days: xr.DataArray) -> xr.DataArray:
    """Converte taxa média de precipitação (m/s) em acumulado mensal (mm)."""
    return prect.clip(min=0) * 1000 * SECONDS_PER_DAY * days


def kelvin_to_celsius(temperature: xr.DataArray) -> xr.DataArray:
    """Converte temperatura de Kelvin para graus Celsius."""
    return temperature - 273.15


def precipitation_son(monthly: xr.DataArray) -> xr.DataArray:
    """Soma os acumulados mensais de setembro a novembro."""
    return monthly.sum("time")


def sst_son(monthly: xr.DataArray) -> xr.DataArray:
    """Calcula a SST média de setembro a novembro."""
    return monthly.mean("time", skipna=True)
