"""BAM1.2 Egeon: mesmo fluxo SON/DJF, 1993-2012, usado no CESM."""
import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from config import ModelVariant, OUTPUT_DIR
from process_verification import (
    YEARS, SEASONS, valid_dates, interpolate_to_gpcp, LAT_GPCP, LON_GPCP,
    aggregate_season, finish_products, plot_correlation,
)

ROOT = Path('/dados/mmclima/multimodelo/seasonal/hindcast/bam_egeon')
VARIANT = ModelVariant('bam_egeon', 'BAM1.2', 'bam12_egeon', ROOT)
LOG = logging.getLogger(__name__)


def source_file(year, month):
    return ROOT / str(year) / f'prec_monthly_bam12_hcst_{year}{month:02d}01.nc'


def select_months(ds, year, month):
    da = ds.varx
    if set(da.dims) != {'ens', 'time', 'lev', 'lat', 'lon'} or ds.sizes['lev'] != 1:
        raise ValueError(f'Dimensoes inesperadas: {da.dims}')
    np.testing.assert_array_equal(ds.ens, np.arange(1, 11))
    units = ds.time.attrs.get('units', '')
    if not units.startswith('months since '):
        raise ValueError(f'Tempo inesperado: {units}')
    origin = pd.Timestamp(units.removeprefix('months since '))
    if (origin.year, origin.month) != (year, month):
        raise ValueError(f'Inicializacao inconsistente: {origin}')
    leads = ds.time.values
    if not np.isfinite(leads).all() or not np.equal(leads, np.round(leads)).all():
        raise ValueError('Leads mensais nao inteiros')
    dates = [origin + pd.DateOffset(months=int(lead)) for lead in leads]
    keys = [(date.year, date.month) for date in dates]
    wanted = [(date.year, date.month) for date in valid_dates(year, month)]
    if any(keys.count(key) != 1 for key in wanted):
        raise ValueError(f'Meses invalidos: {keys}')
    if (float(ds.lat.min()) > LAT_GPCP.min() or float(ds.lat.max()) < LAT_GPCP.max()
            or float(ds.lon.min()) > LON_GPCP.min() or float(ds.lon.max()) < LON_GPCP.max()):
        raise ValueError('Grade nao cobre GPCP')
    if da.attrs.get('units', 'mm') not in ('mm', 'mm/month'):
        raise ValueError(f'Unidade BAM inesperada: {da.attrs}')
    # BAM no seasonal ja e acumulado mensal; nao aplicar conversao CESM m/s.
    return da.isel(time=[keys.index(key) for key in wanted], lev=0, drop=True).assign_coords(time=valid_dates(year, month))


def model_season(year, month):
    with xr.open_dataset(source_file(year, month), decode_times=False) as ds:
        selected = select_months(ds, year, month)
        members = []
        for member in selected.ens.values:
            field = interpolate_to_gpcp(selected.sel(ens=member, drop=True).load())
            if not np.isfinite(field).all():
                raise ValueError(f'{year}/{month}: dados invalidos no membro {member}')
            members.append(field)
        monthly = xr.concat(members, dim=xr.IndexVariable('member', np.arange(1,11)), join='exact').mean('member', skipna=False)
    return aggregate_season('seas00', {f'mnth{i:02d}': monthly.isel(time=i, drop=True) for i in range(3)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--only-maps', action='store_true')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    if args.only_maps:
        for month, season in SEASONS.items():
            path = args.output_dir / f'bam12_egeon_prec_nocalib_1993-2012_init{month:02d}_{season}_correlation.nc'
            with xr.open_dataset(path) as ds:
                plot_correlation(ds.corskill.load(), VARIANT, month, args.output_dir)
        return
    manifest = []
    for month in SEASONS:
        for year in YEARS:
            path = source_file(year, month)
            with xr.open_dataset(path, decode_times=False) as ds:
                select_months(ds, year, month)
            manifest.append({'file': str(path), 'bytes': path.stat().st_size, 'year': year, 'month': month, 'members': 10})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'bam12_egeon_verification_input_manifest.json').write_text(json.dumps(manifest, indent=2))
    LOG.info('Validados 40 arquivos BAM: 20 anos, duas inicializacoes, 10 membros')
    for month, season in SEASONS.items():
        fields = []
        for year in YEARS:
            fields.append(model_season(year, month))
            LOG.info('BAM1.2 %s %s: 10 membros interpolados, media e acumulado calculados', season, year)
        model = xr.concat(fields, dim=xr.IndexVariable('year', YEARS), join='exact')
        finish_products(model, VARIANT, month, args.output_dir, {
            'source': str(ROOT),
            'input_units_assumption': 'mm monthly accumulation, following seasonal BAM contract; source varx has no units attribute',
            'aggregation': 'sum of three BAM monthly accumulations; GPCP mm/day converted with Gregorian month lengths',
        })
    LOG.info('CONCLUIDO: BAM1.2 SON/DJF, NetCDFs e quatro mapas')


if __name__ == '__main__':
    main()
