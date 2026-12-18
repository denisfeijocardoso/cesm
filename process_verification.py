"""CESM/CAM7: SON, DJF e JFM: anomalias LOO de precipitação e temperatura a 2 m.

Reutiliza interpolacao, agregacao, observacoes, climatologias LOO, metrica
corskill e renderizacao do seasonal. Nao altera a configuracao operacional.
"""
from __future__ import annotations

import argparse
import calendar
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xarray as xr

from config import MEMBERS, OUTPUT_DIR, get_model_variant
from utils.io import discover_member_files
from utils.calculations import prect_to_monthly_mm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'seasonal'))
from src.data.interpolation_data import interpolate_to_gpcp, LAT_GPCP, LON_GPCP
from src.observation.observation import Observation
from src.processing.data_processing import aggregate_season
from src.verification.cross_validation import compute_hcst_statistics, compute_obs_statistics, build_observation_reference
from src.verification.metrics import compute_correlation_skill
from src.plotting.verification_maps import _verification_style
from src.plotting.seasonal_map_common import REGIONS, render_map
from src.plotting.palettes import verification_palette
from src.config.paths import PATH_OBS

LOG = logging.getLogger(__name__)
YEARS = list(range(1993, 2013))
SEASONS = {8: 'SON', 11: 'DJF', 12: 'JFM'}
VARIABLES = {
    'prec': ('PRECT', ('m/s',), 'GPCP', 'mm', 'PRECIPITATION'),
    't2mt': ('TREFHT', ('K', 'Kelvin', 'kelvin'), 'ERA5', 'degC', '2-METRE AIR TEMPERATURE'),
}


def verification_years(month):
    return [year for year in YEARS if month != 12 or year != 2010]


def product_stem(variant, month, variable):
    return f'{variant.file_prefix}_{variable}_nocalib_1993-2012_init{month:02d}_{SEASONS[month]}'


def valid_dates(year, month):
    return pd.date_range(pd.Timestamp(year, month, 1) + pd.DateOffset(months=1), periods=3, freq='MS')


def validate_member(ds, dates, path, variable='prec'):
    name, units, *_ = VARIABLES[variable]
    field = ds[name]
    if field.attrs.get('units') not in units:
        raise ValueError(f'{path}: unidades {name} inesperadas: {field.attrs}')
    if set(field.dims) != {'time', 'lat', 'lon'}:
        raise ValueError(f'{path}: dimensoes inesperadas: {field.dims}')
    keys = list(zip(ds.time.dt.year.values.tolist(), ds.time.dt.month.values.tolist()))
    wanted = [(d.year, d.month) for d in dates]
    if any(keys.count(key) != 1 for key in wanted):
        raise ValueError(f'{path}: meses invalidos {keys}; esperados {wanted}')
    if not (float(ds.lat.min()) <= LAT_GPCP.min() and float(ds.lat.max()) >= LAT_GPCP.max()
            and float(ds.lon.min()) <= LON_GPCP.min() and float(ds.lon.max()) >= LON_GPCP.max()):
        raise ValueError(f'{path}: grade nao cobre o GPCP')
    return [keys.index(key) for key in wanted]


def preflight(variants, months, output, variables=('prec',)):
    manifest = []
    for variant_name in variants:
        variant = get_model_variant(variant_name)
        for month in months:
            for year in verification_years(month):
                dates = valid_dates(year, month)
                files = discover_member_files(variant.data_dir / str(year) / f'{month:02d}', MEMBERS)
                for path in files:
                    with xr.open_dataset(path) as ds:
                        for variable in variables:
                            validate_member(ds, dates, path, variable)
                    manifest.append({'variant': variant_name, 'year': year, 'init_month': month,
                                     'member_file': str(path), 'bytes': path.stat().st_size})
            LOG.info('Entradas validadas: %s %s, %d anos x 10 membros', variant.title, SEASONS[month], len(verification_years(month)))
    for month in months:
        for year in verification_years(month):
            for date in valid_dates(year, month):
                for variable in variables:
                    if variable == 'prec':
                        path = PATH_OBS / 'gpcp' / str(date.year) / f'obs_gpcp_prec_mon_mean_{date:%Y%m}01.nc'
                        name, time_dim, units = 'precip', 'time', ('mm/day', 'mm/d', 'mm day-1')
                    else:
                        path = PATH_OBS / 'era5' / f'obs_era5_t2mt_monthly_interp_{date:%Y%m}01.nc'
                        name, time_dim, units = 't2m', 'valid_time', ('K', 'Kelvin', 'kelvin')
                    with xr.open_dataset(path) as ds:
                        if ds[name].attrs.get('units') not in units:
                            raise ValueError(f'{path}: unidades inesperadas {ds[name].attrs}')
                        np.testing.assert_array_equal(ds.lat, LAT_GPCP)
                        np.testing.assert_array_equal(ds.lon, LON_GPCP)
                        time = ds[time_dim]
                        if time.size != 1 or (time.dt.year.item(), time.dt.month.item()) != (date.year, date.month):
                            raise ValueError(f'{path}: data incorreta')
    output.mkdir(parents=True, exist_ok=True)
    tag = ''.join(f'_init{month:02d}' for month in months) if 12 in months else ''
    (output / f'cesm_verification_input_manifest{tag}.json').write_text(json.dumps(manifest, indent=2))
    LOG.info('Preflight concluido: %d arquivos de membros; observações e datas conferidas', len(manifest))


def model_season(variant, year, month, variable='prec'):
    dates = valid_dates(year, month)
    members = []
    for path in discover_member_files(variant.data_dir / str(year) / f'{month:02d}', MEMBERS):
        with xr.open_dataset(path) as ds:
            indices = validate_member(ds, dates, path, variable)
            # Interpolacao de CADA membro antes da media do ensemble.
            field = interpolate_to_gpcp(ds[VARIABLES[variable][0]].isel(time=indices).load()).assign_coords(time=dates)
            if not np.isfinite(field.values).all():
                raise ValueError(f'{path}: dados ausentes/infinitos apos interpolacao')
            members.append(field)
    ensemble = xr.concat(members, dim=xr.IndexVariable('member', list(MEMBERS)), join='exact').mean('member', skipna=False)
    monthly = (prect_to_monthly_mm(ensemble, ensemble.time.dt.days_in_month)
               if variable == 'prec' else ensemble - 273.15)
    fields = {f'mnth{i:02d}': monthly.isel(time=i, drop=True) for i in range(3)}
    return aggregate_season('seas00', fields, mean=variable == 't2mt')


def obs_seasons(month, variable='prec'):
    obs = Observation('nmme', variable, month)
    # Periodo local explicito: nao usa os anos climatologicos operacionais.
    obs.climatology_dates = {year: list(valid_dates(year, month)) for year in verification_years(month)}
    fields = []
    for year in verification_years(month):
        monthly = obs.load_year(year).load()
        fields.append(aggregate_season('seas00', {f'mnth{i:02d}': monthly.isel(lead=i, drop=True).reset_coords(drop=True) for i in range(3)}, mean=variable == 't2mt'))
    return xr.concat(fields, dim=xr.IndexVariable('year', verification_years(month)), join='exact')


def anomalies_loo(model, obs):
    model, obs = xr.align(model, obs, join='exact')
    model_anom, obs_anom = [], []
    for year in model.year.values:
        stats = compute_hcst_statistics({'season': model}, int(year))
        model_anom.append(model.sel(year=year) - stats['season']['mean'])
        reference = build_observation_reference({'season': obs}, compute_obs_statistics({'season': obs}, int(year)), int(year))
        obs_anom.append(reference['season']['anomaly'])
    return xr.concat(model_anom, dim='year'), xr.concat(obs_anom, dim='year')


def save_atomic(ds, path):
    tmp = path.with_suffix('.nc.part')
    encoding = {key: {'zlib': True, 'complevel': 4} for key in ds.data_vars}
    ds.to_netcdf(tmp, encoding=encoding)
    tmp.replace(path)


def run(variant_name, month, output, variable='prec'):
    variant = get_model_variant(variant_name)
    season = SEASONS[month]
    fields = []
    for year in verification_years(month):
        fields.append(model_season(variant, year, month, variable))
        LOG.info('%s %s %s: 10 membros interpolados e agregados', variant.title, season, year)
    model = xr.concat(fields, dim=xr.IndexVariable('year', verification_years(month)), join='exact')
    finish_products(model, variant, month, output, variable=variable)


def finish_products(model, variant, month, output, extra_attrs=None, *, variable='prec'):
    season = SEASONS[month]
    _, _, reference, units, _ = VARIABLES[variable]
    LOG.info('%s %s: carregando e agregando %s', variant.title, season, reference)
    obs = obs_seasons(month, variable)
    model, obs = xr.align(model, obs, join='exact')
    if not np.isfinite(obs.values).all():
        raise ValueError(f'{reference} contem dados ausentes/infinitos')
    LOG.info('%s %s: calculando anomalias leave-one-year-out', variant.title, season)
    model_anom, obs_anom = anomalies_loo(model, obs)
    years = verification_years(month)
    dates = [valid_dates(y, month) for y in years]
    attrs = {'model': variant.title, 'climatology_period': '1993-2012', 'initialization_month': month,
             'season': season, 'calibration': 'nocalib', 'cross_validation': f'leave-one-year-out; {len(years)-1} training years',
             'number_of_members': 10, 'observation': reference, 'units': units, 'number_of_years': len(years),
             'excluded_years': '2010' if month == 12 else '',
             'interpolation': 'seasonal linear interpolation of each member to GPCP before ensemble mean',
             'aggregation': ('sum of monthly precipitation accumulations; Gregorian month lengths'
                             if variable == 'prec' else 'arithmetic mean of monthly 2-m temperature'),
             'year_definition': 'initialization year; DJF and JFM end in the following year'}
    attrs.update(extra_attrs or {})
    stem = product_stem(variant, month, variable)
    anomalies = xr.Dataset({'ensemble_total': model, f'{reference.lower()}_total': obs,
                            'ensemble_anomaly': model_anom, f'{reference.lower()}_anomaly': obs_anom}, attrs=attrs)
    anomalies = anomalies.assign_coords(valid_start=('year', [d[0].to_datetime64() for d in dates]),
                                         valid_end=('year', [(d[-1]+pd.offsets.MonthEnd()).to_datetime64() for d in dates]))
    for var in anomalies.data_vars:
        anomalies[var].attrs['units'] = units
    save_atomic(anomalies, output / f'{stem}_anomalies.nc')
    LOG.info('%s %s: anomalias gravadas; calculando correlacoes', variant.title, season)
    correlation = compute_correlation_skill(obs_anom, model_anom)
    signed = xr.corr(model_anom, obs_anom, dim='year')
    metrics = xr.Dataset({'corskill': correlation, 'pearson_r': signed,
                          'n_pairs': (model_anom.notnull() & obs_anom.notnull()).sum('year')}, attrs=attrs)
    metrics.attrs.pop('units')
    metrics.corskill.attrs.update(units='1', long_name='Correlation skill; negative Pearson correlations clipped to zero, seasonal convention')
    metrics.pearson_r.attrs.update(units='1', long_name='Signed Pearson correlation of leave-one-out anomalies')
    save_atomic(metrics, output / f'{stem}_correlation.nc')
    plot_correlation(correlation, variant, month, output, variable)
    LOG.info('CONCLUIDO: %s %s', variant.title, season)


def plot_correlation(correlation, variant, month, output, variable='prec'):
    season = SEASONS[month]
    stem = product_stem(variant, month, variable)
    model_title = {'default': 'CAM6, MOM6', 'cam7': 'CAM7, MOM6'}.get(variant.name, variant.title)
    if variant.name == 'cam7':
        # Tighten the visual gap between the slanted 7 and the comma.
        model_title = r'$\mathregular{CAM7\!{,}\ MOM6}$'
    issued = calendar.month_abbr[month].upper()
    _, _, reference, _, label = VARIABLES[variable]
    titles = (
        f'CORRELATION: {model_title}  REF: {reference}',
        f'{label} ANOMALY (1993-2012)',
        f'ISSUED: {issued} VALID FOR {season}',
    )
    style = _verification_style(variable, 'corskill', 'seas')
    palette = verification_palette(style.palette_files)
    for region in REGIONS:
        if region.name in ('gl', 'as'):
            path = output / 'figures' / 'verification' / f'{stem}_corskill_{region.name}.png'
            render_map(correlation, region, style, path, titles, palette, skip_existing=False)
            LOG.info('Mapa salvo: %s', path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variants', nargs='+', choices=['default', 'cam7'], default=['default', 'cam7'])
    parser.add_argument('--months', nargs='+', type=int, choices=SEASONS, default=[8, 11])
    parser.add_argument('--variables', nargs='+', choices=VARIABLES, default=['prec'])
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--only-maps', action='store_true', help='Regenera mapas dos NetCDFs existentes.')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    if args.only_maps:
        for name in args.variants:
            variant = get_model_variant(name)
            for month in args.months:
                for variable in args.variables:
                    stem = product_stem(variant, month, variable)
                    with xr.open_dataset(args.output_dir / f'{stem}_correlation.nc') as ds:
                        plot_correlation(ds.corskill.load(), variant, month, args.output_dir, variable)
        return
    preflight(args.variants, args.months, args.output_dir, args.variables)
    if not args.validate_only:
        for variant in args.variants:
            for month in args.months:
                for variable in args.variables:
                    run(variant, month, args.output_dir, variable)
        LOG.info('CONCLUIDO: todos os NetCDFs e mapas')


if __name__ == '__main__':
    main()
