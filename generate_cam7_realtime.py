"""CAM7 monthly initialization: six seasonal anomaly maps and one Niño-3.4 plume.

Uses the August pipeline's conversions, accumulators, ensemble/climatology
formulas and rendering. No monthly maps or verification products are generated.
"""
from __future__ import annotations

import argparse
import calendar
import csv
import hashlib
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import xarray as xr

from config import CLIM_START_YEAR, CLIM_END_YEAR, INPUTS_DIR, MEMBERS, OUTPUT_DIR, get_model_variant
from process_climatology import add_to_accumulator, build_dataset
from process_anomalies import build_output_dataset
from plot_anomaly_maps import SON_LEVELS
from plot_sst_anomaly_maps import LEVELS as SST_LEVELS
from plot_trefht_anomaly_maps import LEVELS as T2M_LEVELS
from plot_nino34_plume import nino34_member_anomalies, LINE_WIDTH
from utils.calculations import prect_to_monthly_mm, precipitation_son, sst_son, kelvin_to_celsius
from utils.io import discover_member_files
from utils.plotting import REGIONS, plot_precipitation_anomaly, plot_t2m_anomaly, plot_sst_anomaly

LOG = logging.getLogger(__name__)
def forecast_months(year, init_month):
    return [divmod(year * 12 + init_month - 1 + lead, 12) for lead in range(4)]


def forecast_periods(init_month):
    months = [calendar.month_abbr[month + 1].upper() for _, month in forecast_months(2000, init_month)]
    return (*months, ''.join(month[0] for month in months[1:]))


def valid_label(year, init_month):
    months = forecast_months(year, init_month)
    first, last = months[1][0], months[-1][0]
    season = forecast_periods(init_month)[-1]
    return f'{season} {first}' if first == last else f'{season} {first}/{last % 100:02d}'


SST_PERIODS = forecast_periods(11)
FORECAST_PERIODS = SST_PERIODS[:4]
VARIABLES = ('prect', 'sst', 'trefht')


def member_fields(ds, year, init_month=11):
    """Aggregate the three months after initialization."""
    expected = [(y, m + 1) for y, m in forecast_months(year, init_month)]
    periods = forecast_periods(init_month)
    season = periods[-1]
    actual = list(zip(ds.time.dt.year.values.tolist(), ds.time.dt.month.values.tolist()))
    if actual != expected:
        raise ValueError(f'Datas invalidas: {actual}; esperadas {expected}')
    for name in ('PRECT', 'SST', 'TREFHT'):
        if set(ds[name].dims) != {'time', 'lat', 'lon'}:
            raise ValueError(f'Dimensoes inesperadas para {name}: {ds[name].dims}')
    if ds.PRECT.attrs.get('units') != 'm/s':
        raise ValueError(f'Unidade PRECT inesperada: {ds.PRECT.attrs.get("units")}')
    for name in ('SST', 'TREFHT'):
        if ds[name].attrs.get('units') not in ('K', 'Kelvin', 'kelvin'):
            raise ValueError(f'Unidade {name} inesperada: {ds[name].attrs.get("units")}')
    monthly = ds.isel(time=slice(1, 4))
    precipitation = prect_to_monthly_mm(monthly.PRECT, monthly.time.dt.days_in_month).load()
    precipitation = precipitation_son(precipitation).expand_dims(period=[season])
    temperature = kelvin_to_celsius(monthly.TREFHT).load().mean('time').expand_dims(period=[season])
    sst_k = ds.SST.where((ds.SST >= 270) & (ds.SST <= 330))
    sst = kelvin_to_celsius(sst_k).load()
    fields = [sst.isel(time=i, drop=True) for i in range(4)]
    fields.append(sst_son(sst.isel(time=slice(1, 4))))
    sea = xr.concat(fields, dim=xr.IndexVariable('period', list(periods)))
    return dict(prect=precipitation, sst=sea, trefht=temperature)


def file_paths(output, year, init_month=11):
    return {
        name: {
            'climatology': output / 'climatology' / f'cesm_cam7_{name}_climatology_{CLIM_START_YEAR}-{CLIM_END_YEAR}_init{init_month:02d}.nc',
            'forecast': output / 'forecast' / f'cesm_cam7_{name}_anomaly_{year}_init{init_month:02d}.nc',
        } for name in VARIABLES
    }


def process_data(year, data_dir, output, init_month=11, exclude_years=()):
    paths = file_paths(output, year, init_month)
    periods = forecast_periods(init_month)
    years = set(range(CLIM_START_YEAR, CLIM_END_YEAR + 1))
    excluded = set(exclude_years)
    if excluded - years or not years - excluded or year in years - excluded:
        raise ValueError('Anos de exclusão ou ano da previsão incompatíveis com a climatologia')
    climatology_years = sorted(years - excluded)
    manifest = []
    total, count = {v: None for v in VARIABLES}, {v: None for v in VARIABLES}
    reference_grid = None
    samples = 0
    forecast_fields = []
    for sample_year in [*climatology_years, year]:
        files = discover_member_files(data_dir / str(sample_year) / f'{init_month:02d}', MEMBERS)
        LOG.info('Processando %s: %d membros', sample_year, len(files))
        for member, path in zip(MEMBERS, files):
            with xr.open_dataset(path) as ds:
                if reference_grid is None:
                    reference_grid = (ds.lat.values.copy(), ds.lon.values.copy())
                if not (np.array_equal(ds.lat, reference_grid[0]) and np.array_equal(ds.lon, reference_grid[1])):
                    raise ValueError(f'Grade diferente: {path}')
                fields = member_fields(ds, sample_year, init_month)
                manifest.append(dict(year=sample_year, member=member, path=str(path), bytes=path.stat().st_size,
                                     calendar=ds.time.encoding.get('calendar', 'standard'),
                                     months=[str(value)[:7] for value in ds.time.values]))
            if sample_year == year:
                forecast_fields.append(fields)
            else:
                for name in VARIABLES:
                    total[name], count[name] = add_to_accumulator(fields[name].values, total[name], count[name])
                samples += 1
    if samples != len(climatology_years) * len(MEMBERS) or len(forecast_fields) != len(MEMBERS):
        raise ValueError(f'Amostras inesperadas: hindcast={samples}; previsao={len(forecast_fields)}')
    outputs = []
    for name in VARIABLES:
        variable_periods = periods if name == 'sst' else periods[-1:]
        units = 'mm' if name == 'prect' else 'degC'
        long_name = {'prect': 'CAM7 precipitation', 'sst': 'CAM7 sea surface temperature',
                     'trefht': 'CAM7 2-metre air temperature'}[name]
        climatology = np.divide(total[name], count[name], out=np.full_like(total[name], np.nan), where=count[name] > 0)
        climate_ds = build_dataset(climatology, *reference_grid, units, long_name + ' climatology',
                                   CLIM_START_YEAR, CLIM_END_YEAR, samples, periods=variable_periods)
        months = ' + '.join(periods[1:4])
        aggregation = (f'{periods[-1]} precipitation accumulation: {months}'
                       if name == 'prect' else f'Arithmetic mean of {months}')
        if name == 'sst':
            aggregation += '; monthly SST retained for plume'
        provenance = dict(climatology_years=climatology_years,
                          excluded_climatology_years=','.join(map(str, sorted(excluded))))
        climate_ds.attrs.update(model='CESM (CAM 7)', variant='cam7',
                                initialization_month=calendar.month_name[init_month],
                                number_of_members=len(MEMBERS), aggregation=aggregation, **provenance)
        climate_ds.climatology.attrs['aggregation'] = aggregation
        climate_path = paths[name]['climatology']
        climate_path.parent.mkdir(parents=True, exist_ok=True)
        climate_ds.to_netcdf(climate_path, encoding={'climatology': {'zlib': True, 'complevel': 4, 'dtype': 'float32'}})
        # Read the saved float32 climatology as in the original August pipeline.
        with xr.open_dataset(climate_path) as ds:
            clim = ds.climatology.load()
        members = xr.concat([f[name] for f in forecast_fields], dim=xr.IndexVariable('member', list(MEMBERS)))
        result = build_output_dataset(members, clim, units, long_name, year, init_month, aggregation)
        result.attrs.update(model='CESM (CAM 7)', variant='cam7', valid_season=valid_label(year, init_month), **provenance,
                            history='Generated by generate_cam7_realtime.py; original CESM August calculation conventions')
        if name == 'sst':
            result.attrs.update(sst_mask='270 K <= SST <= 330 K; derived from SST only',
                                sst_conversion='Kelvin to Celsius before anomaly calculation')
        forecast_path = paths[name]['forecast']
        forecast_path.parent.mkdir(parents=True, exist_ok=True)
        encoding = {v: {'zlib': True, 'complevel': 4, 'dtype': 'float32'} for v in result.data_vars}
        result.to_netcdf(forecast_path, encoding=encoding)
        outputs.extend([str(climate_path), str(forecast_path)])
        LOG.info('Gravado: %s', forecast_path)
    return dict(input_files=manifest, supporting_netcdf=outputs, hindcast_samples=samples,
                forecast_members=list(MEMBERS), climatology='1993-2012', initialization=f'{year}-{init_month:02d}',
                season=valid_label(year, init_month), **provenance)


def load_observed(path, year, init_month=11):
    """Optional documented OISST observations, never the fixed August values."""
    if path is None:
        return [], np.array([], dtype=float)
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    dates = [row['month'] for row in rows]
    expected = [f'{y}-{m+1:02d}' for y, m in
                (divmod(year * 12 + init_month - 1 - lead, 12) for lead in range(8, 0, -1))]
    if dates != expected:
        raise ValueError(f'CSV observado deve conter month,anomaly para {expected}; recebeu {dates}')
    values = np.asarray([float(row['anomaly']) for row in rows])
    if not np.isfinite(values).all():
        raise ValueError('Serie observada contem valores invalidos')
    return dates, values


def plot_new_plume(values, output, year, observed_csv=None, *, init_month=11, y_limits=None):
    observed_dates, observed = load_observed(observed_csv, year, init_month)
    dates = [f'{y}-{m+1:02d}' for y, m in forecast_months(year, init_month)]
    all_dates = observed_dates + dates
    labels = [f'{calendar.month_abbr[int(d[5:])]}/{d[2:4]}' for d in all_dates]
    x = np.arange(len(labels))
    offset = len(observed)
    fig, ax = plt.subplots(figsize=(12, 7))
    handles = []
    if offset:
        ax.plot(x[:offset], observed, color='#163a5f', linestyle='--', linewidth=LINE_WIDTH,
                marker='o', markersize=5, zorder=4)
        handles.append(Line2D([0], [0], color='#163a5f', linestyle='--', marker='o',
                              linewidth=LINE_WIDTH, label='Obs. (OISST.v2.1)'))
    def series(forecast):
        return (x[offset-1:], np.concatenate(([observed[-1]], forecast))) if offset else (x, forecast)
    for member in values.member.values:
        forecast = values.sel(member=member).values.astype(float)
        px, py = series(forecast)
        ax.plot(px, py, color='#d62728', linewidth=LINE_WIDTH, zorder=2)
        ax.scatter(x[offset:], forecast, color='#d62728', s=24, zorder=3)
    mean = values.mean('member').values.astype(float)
    px, py = series(mean)
    ax.plot(px, py, color='black', linewidth=LINE_WIDTH, marker='o', markersize=5, zorder=5)
    ax.axhline(0, color='0.35', linewidth=.8, zorder=1)
    ax.set_xticks(x, labels)
    ax.set_ylabel('Niño 3.4 SST anomaly (°C)')
    if y_limits is not None:
        ax.set_ylim(*y_limits)
        ax.set_yticks(range(y_limits[0], y_limits[1] + 1))
    ax.set_title(f'NINO 3.4 SST anomaly - CESM (CAM 7) Forecast from {calendar.month_name[init_month]} {year}\n'
                 'Monthly Mean Anomalies to 1993-2012 Climatology')
    ax.grid(True, color='0.85', linewidth=.7)
    handles.extend([Line2D([0], [0], color='#d62728', marker='o', linewidth=LINE_WIDTH, label='CESM Members'),
                    Line2D([0], [0], color='black', marker='o', linewidth=LINE_WIDTH, label='CESM Ensemble Mean')])
    ax.legend(handles=handles, loc='best', frameon=False)
    if not offset:
        fig.text(.5, .01, 'Forecast only: updated OISST observations were not supplied.', ha='center', fontsize=9, color='0.4')
        fig.tight_layout(rect=(0,.03,1,1))
    else:
        fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300, bbox_inches='tight')
    plt.close(fig)
    table = output.with_suffix('.csv')
    with table.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['member', *all_dates])
        for member in values.member.values:
            writer.writerow([int(member), *observed.tolist(), *values.sel(member=member).values.astype(float).tolist()])
        writer.writerow(['ensemble_mean', *observed.tolist(), *mean.tolist()])
    return dict(observed_source=str(observed_csv) if observed_csv else None, observed_months=observed_dates,
                forecast_months=dates, csv=str(table))


def generate_figures(year, output, observed_csv=None, skip_plume=False, *, init_month=11):
    paths = file_paths(output, year, init_month)
    periods = forecast_periods(init_month)
    season = periods[-1]
    outputs = []
    settings = [('prect', 'precipitation', plot_precipitation_anomaly, SON_LEVELS),
                ('trefht', 'trefht', plot_t2m_anomaly, T2M_LEVELS),
                ('sst', 'sst', plot_sst_anomaly, SST_LEVELS)]
    for name, folder, plotter, levels in settings:
        with xr.open_dataset(paths[name]['forecast']) as ds:
            field = ds.anomaly_ensemble_mean.sel(period=season).load()
        for region in REGIONS:
            path = output / 'figures' / folder / f'cesm_cam7_{name}_anomaly_ensemble_mean_{year}_init{init_month:02d}_{season.lower()}_{region.code}.png'
            plotter(field, region, levels, season, path, 'CESM (CAM 7)',
                    issued_label=f'{calendar.month_abbr[init_month]} {year}', valid_label=valid_label(year, init_month))
            outputs.append(str(path))
            LOG.info('Figura: %s', path)
    if skip_plume:
        return outputs, dict(status='pending', reason='Awaiting updated OISST observations; user requested no plume yet.')
    with xr.open_dataset(paths['sst']['forecast']) as ds:
        values = nino34_member_anomalies(ds.anomaly_member, periods[:4]).load()
    plume = output / 'figures/nino34' / f'cesm_cam7_nino34_sst_anomaly_plume_{year}_init{init_month:02d}.png'
    plume_metadata = plot_new_plume(values, plume, year, observed_csv, init_month=init_month)
    outputs.append(str(plume))
    LOG.info('Pluma: %s', plume)
    return outputs, plume_metadata


def august_fingerprints(output):
    files = []
    for folder in ('climatology', 'forecast'):
        files.extend((output / folder).glob('*init08*'))
    files.extend((output / 'figures').glob('*/*init08*'))
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--year', type=int, default=2026)
    parser.add_argument('--init-month', type=int, choices=range(1, 13), default=11)
    parser.add_argument('--exclude-year', type=int, action='append', default=None,
                        help='Ano a excluir, repetível. Dezembro exclui 2010 por padrão.')
    parser.add_argument('--data-dir', type=Path, default=get_model_variant('cam7').data_dir)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--observed-csv', type=Path,
                        help=f'Optional OISST.v2.1 month,anomaly CSV. CESM inputs: {INPUTS_DIR}')
    parser.add_argument('--stage', choices=('data', 'figures', 'all'), default='all')
    parser.add_argument('--skip-plume', action='store_true', help='Generate only the six maps; leave plume pending.')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    before = august_fingerprints(args.output_dir) if args.init_month != 8 else {}
    season = forecast_periods(args.init_month)[-1].lower()
    report_path = args.output_dir / f'cam7_{season}_{args.year}_generation.json'
    excluded = args.exclude_year if args.exclude_year is not None else ([2010] if args.init_month == 12 else [])
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    if args.stage in ('data', 'all'):
        report.update(process_data(args.year, args.data_dir, args.output_dir, args.init_month, excluded))
    if args.stage in ('figures', 'all'):
        figures, plume = generate_figures(args.year, args.output_dir, args.observed_csv, args.skip_plume, init_month=args.init_month)
        report.update(figures=figures, plume=plume)
    after = august_fingerprints(args.output_dir) if args.init_month != 8 else {}
    if before != after:
        raise AssertionError('Os produtos de agosto foram modificados')
    report.update(august_outputs_unchanged=True, august_files_checked=len(before))
    report_path.write_text(json.dumps(report, indent=2))
    LOG.info('Relatorio: %s', report_path)


if __name__ == '__main__':
    main()
