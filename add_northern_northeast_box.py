"""Create a supplemental Northern Northeast box and unchanged correlation subsets."""
from pathlib import Path
import argparse
import json
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
from cartopy.io.shapereader import Reader

from config import REGION_BOXES_DIR

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lat-min', type=float, required=True)
    args = p.parse_args()
    out = REGION_BOXES_DIR
    out.mkdir(parents=True, exist_ok=True)
    original = json.loads((REGION_BOXES_DIR / 'region_boxes.json').read_text())
    b = dict(original['Nordeste'], lat_min=args.lat_min)
    name = 'Norte do Nordeste'
    (out/'region_boxes_norte_do_nordeste.json').write_text(json.dumps({name:b}, ensure_ascii=False, indent=2)+'\n')
    records = list(Reader(str(ROOT.parent/'seasonal/src/plotting/shapes/BR_UF_2022.shp')).records())
    # Simplification is for display only; the data selection uses exact coordinates.
    shapes = [r.geometry.simplify(.01, preserve_topology=True) for r in records]
    fig, ax = plt.subplots(figsize=(8,7), subplot_kw={'projection':ccrs.PlateCarree()})
    ax.set_extent([-51,-33,-20,1], crs=ccrs.PlateCarree())
    ax.add_geometries(shapes, ccrs.PlateCarree(), facecolor='white', edgecolor='0.55', linewidth=.7)
    ax.add_patch(Rectangle((b['lon_min'],b['lat_min']), b['lon_max']-b['lon_min'], b['lat_max']-b['lat_min'], fill=False, edgecolor='#b8860b', linewidth=2, transform=ccrs.PlateCarree(), zorder=5))
    gl = ax.gridlines(draw_labels=True, xlocs=range(-50,-30,5), ylocs=range(-20,5,5), color='0.85', linewidth=.4)
    gl.top_labels=False
    gl.right_labels=False
    ax.set_title(f"Norte do Nordeste\n{abs(b['lon_min']):g}°W–{abs(b['lon_max']):g}°W | {abs(b['lat_min']):g}°S–{abs(b['lat_max']):g}°S", fontsize=14, pad=14)
    for ext in ['png','pdf']:
        fig.savefig(out/f'regional_box_norte_do_nordeste.{ext}', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    for f in sorted(Path('/dados/mmclima/multimodelo/cesm/posproc').glob('*_correlation.nc')):
        with xr.open_dataset(f) as src:
            ds=src.assign_coords(lon=((src.lon+180)%360)-180).sortby('lon').sortby('lat')
            sub=ds.sel(lon=slice(b['lon_min'],b['lon_max']),lat=slice(b['lat_min'],b['lat_max'])).load()
        sub.attrs.update(region=name,selection='Inclusive box grid centers, arithmetic means; no state or ocean mask', **b)
        sub.to_netcdf(out/f'{f.stem}_norte_do_nordeste.nc')
    (out/'README_norte_do_nordeste.md').write_text(f'''# Norte do Nordeste\n\nCaixa complementar: longitude {b['lon_min']} a {b['lon_max']} graus; latitude {b['lat_min']} a {b['lat_max']} graus. Longitude negativa: oeste; latitude negativa: sul.\n\nMantém as longitudes da caixa Nordeste aprovada. Seleciona centros de grade com bordas inclusivas, incluindo oceano e pontos externos aos estados do Nordeste. As seis caixas anteriores permanecem iguais.\n\nAs barras usam a média aritmética de corskill (correlações negativas zeradas na origem), sem ponderação por latitude. Cores: BAM azul escuro, CAM6, MOM6 verde escuro e CAM7, MOM6 preto. SON e DJF, 1993–2012.\n\nA Bahia alcança aproximadamente 8,53°S: uma caixa começando em 10°S inclui um pequeno trecho do estado; uma caixa começando em 8,5°S o exclui.\n''')
    print(out)

if __name__ == '__main__':
    main()
