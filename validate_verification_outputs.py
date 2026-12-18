"""Audita os oito NetCDFs e oito PNGs da verificacao SON/DJF."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import pearsonr
import xarray as xr

from config import OUTPUT_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prefixes', nargs='+', default=['cesm', 'cesm_cam7'])
    parser.add_argument('--report-name', default='cesm_verification_validation.json')
    args = parser.parse_args()
    summary = []
    for prefix in args.prefixes:
        for month, season in ((8, 'SON'), (11, 'DJF')):
            stem = f'{prefix}_prec_nocalib_1993-2012_init{month:02d}_{season}'
            with xr.open_dataset(OUTPUT_DIR / f'{stem}_anomalies.nc') as a, xr.open_dataset(OUTPUT_DIR / f'{stem}_correlation.nc') as c:
                assert dict(a.sizes) == {'year': 20, 'lat': 72, 'lon': 144}, dict(a.sizes)
                np.testing.assert_array_equal(a.year, np.arange(1993, 2013))
                for name in ('ensemble', 'gpcp'):
                    total = a[f'{name}_total']
                    anomaly = a[f'{name}_anomaly']
                    assert np.isfinite(total).all()
                    # Identidade independente para leave-one-out com 20 anos.
                    expected = (total - total.mean('year')) * 20 / 19
                    np.testing.assert_allclose(anomaly, expected, rtol=2e-5, atol=0.002)
                np.testing.assert_array_equal(c.n_pairs, np.full((72, 144), 20))
                signed = c.pearson_r.values
                assert np.nanmin(signed) >= -1.000001 and np.nanmax(signed) <= 1.000001
                np.testing.assert_allclose(c.corskill, np.maximum(signed, 0), equal_nan=True)
                # Amostras independentes com scipy; inclui hemisferios e equador.
                for lat, lon in ((10,10), (35,70), (55,120)):
                    result = pearsonr(a.ensemble_anomaly[:,lat,lon], a.gpcp_anomaly[:,lat,lon]).statistic
                    np.testing.assert_allclose(signed[lat,lon], result, atol=1e-6)
                assert str(a.valid_end.values[-1])[:10] == ('2012-11-30' if month == 8 else '2013-02-28')
                images = []
                for region in ('gl','as'):
                    path = OUTPUT_DIR / 'figures' / 'verification' / f'{stem}_corskill_{region}.png'
                    with Image.open(path) as image:
                        image.verify()
                    images.append(str(path))
                summary.append({'model': prefix, 'season': season, 'pairs': 20,
                                'pearson_min': float(np.nanmin(signed)),
                                'pearson_max': float(np.nanmax(signed)),
                                'finite_cells': int(np.isfinite(signed).sum()), 'maps': images})
    text = json.dumps(summary, indent=2)
    (OUTPUT_DIR / args.report_name).write_text(text)
    print(text)
    print(f'OK: {len(summary)*2} NetCDFs e {len(summary)*2} PNGs; LOO, anos, datas, grade, correlacoes e pares validados.')


if __name__ == '__main__':
    main()
