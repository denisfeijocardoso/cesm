"""Delimita caixas continentais e máscaras regionais na grade de correlação."""
from pathlib import Path
import argparse
import json
import math
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
from cartopy.io.shapereader import Reader
from shapely.ops import unary_union
from shapely import contains_xy

from config import OUTPUT_DIR, REGION_BOXES_DIR

ROOT = Path(__file__).resolve().parent
SHAPE = ROOT.parent / 'seasonal/src/plotting/shapes/BR_UF_2022.shp'
NAMES = ['Sudeste', 'Nordeste', 'Centro-oeste', 'Norte', 'Sul', 'Brasil']
COLORS = ['#a63603', '#b8860b', '#7a3e9d', '#16805d', '#2367ad', '#222222']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir', type=Path, default=OUTPUT_DIR)
    p.add_argument('--output-dir', type=Path, default=REGION_BOXES_DIR)
    args = p.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    records = list(Reader(str(SHAPE)).records())
    # Largest polygon of each state avoids oceanic islands extending continental boxes.
    mainland = [max(r.geometry.geoms, key=lambda g: g.area) if r.geometry.geom_type == 'MultiPolygon' else r.geometry for r in records]
    geometries = {n: unary_union([r.geometry for r in records if n == 'Brasil' or r.attributes['NM_REGIAO'] == n]) for n in NAMES}
    boxes = {}
    for n in NAMES:
        g = unary_union([g for r, g in zip(records, mainland) if n == 'Brasil' or r.attributes['NM_REGIAO'] == n])
        w, s, e, north = g.bounds
        boxes[n] = dict(lon_min=math.floor(w*2)/2, lon_max=math.ceil(e*2)/2,
                        lat_min=math.floor(s*2)/2, lat_max=math.ceil(north*2)/2)
    (out / 'region_boxes.json').write_text(json.dumps(boxes, indent=2, ensure_ascii=False)+'\n')
    pd.DataFrame.from_dict(boxes, orient='index').rename_axis('region').to_csv(out/'region_bounds.csv')
    summary = []
    files = sorted(args.input_dir.glob('*_correlation.nc'))
    if not files:
        raise FileNotFoundError(f'No correlation files in {args.input_dir}')
    for path in files:
        with xr.open_dataset(path) as source:
            ds = source.assign_coords(lon=((source.lon+180)%360)-180).sortby('lon').load()
        xx, yy = np.meshgrid(ds.lon.values, ds.lat.values)
        masks, region_masks = [], []
        for n in NAMES:
            b = boxes[n]
            mask = (xx >= b['lon_min']) & (xx <= b['lon_max']) & (yy >= b['lat_min']) & (yy <= b['lat_max'])
            exact = contains_xy(geometries[n], xx, yy)
            masks.append(mask.astype('int8'))
            region_masks.append(exact.astype('int8'))
            sub = ds.sel(lon=slice(b['lon_min'], b['lon_max']), lat=slice(b['lat_min'], b['lat_max']))
            sub.attrs.update(region=n, selection='Grid centers inside inclusive continental bounding box; ocean and neighboring regions may be included', **b)
            sub.to_netcdf(out / f'{path.stem}_{n.lower().replace("-", "_")}.nc')
            row = dict(source=path.name, region=n, box_grid_points=int(mask.sum()), region_grid_points=int(exact.sum()),
                       grid_lon_min=float(sub.lon.min()), grid_lon_max=float(sub.lon.max()), grid_lat_min=float(sub.lat.min()), grid_lat_max=float(sub.lat.max()))
            for v in ('corskill', 'pearson_r'):
                row[f'{v}_finite_box_points'] = int(np.isfinite(ds[v].values[mask]).sum())
            summary.append(row)
        mask_ds = xr.Dataset({'box_mask': (('region','lat','lon'), np.array(masks)), 'region_mask': (('region','lat','lon'), np.array(region_masks))}, coords={'region': NAMES, 'lat':ds.lat, 'lon':ds.lon})
        mask_ds.attrs.update(source_file=path.name, shape_source=str(SHAPE), box_method='Largest polygon per state, envelope rounded outward to 0.5 degree; inclusive grid centers', region_method='Grid center inside full state polygons; not fractional cell coverage')
        mask_ds.to_netcdf(out/f'{path.stem}_region_masks.nc')
    pd.DataFrame(summary).to_csv(out/'correlation_region_grid.csv', index=False)

    def draw(ax, selected):
        ax.set_extent([-77, -32, -36, 8], crs=ccrs.PlateCarree())
        ax.set_facecolor('white')
        ax.add_geometries(mainland, ccrs.PlateCarree(), facecolor='white', edgecolor='0.65', linewidth=.45)
        gl = ax.gridlines(draw_labels=True, linewidth=.3, color='0.87', xlocs=range(-75,-29,10), ylocs=range(-30,11,10))
        gl.top_labels=False
        gl.right_labels=False
        gl.xlabel_style={'size':8}
        gl.ylabel_style={'size':8}
        for n in selected:
            b=boxes[n]
            color=COLORS[NAMES.index(n)]
            ax.add_patch(Rectangle((b['lon_min'], b['lat_min']), b['lon_max']-b['lon_min'], b['lat_max']-b['lat_min'], fill=False, edgecolor=color, linewidth=1.7, linestyle='--' if n=='Brasil' else '-', transform=ccrs.PlateCarree(), zorder=5))
        return ax
    fig, axes=plt.subplots(2,3, figsize=(12,10), subplot_kw={'projection':ccrs.PlateCarree()})
    for ax,n in zip(axes.flat,NAMES):
        draw(ax,[n]); ax.set_title(n, color=COLORS[NAMES.index(n)], fontsize=13, weight='bold')
        b=boxes[n]
        ax.text(.5,-.12,f"Lon: {b['lon_min']:g} a {b['lon_max']:g}° | Lat: {b['lat_min']:g} a {b['lat_max']:g}°", transform=ax.transAxes, ha='center', fontsize=8)
    fig.suptitle('Áreas de seleção — Brasil e regiões', fontsize=17)
    fig.subplots_adjust(top=.93,bottom=.09,hspace=.27,wspace=.25)
    for ext in ('png','pdf'):
        fig.savefig(out/f'regional_boxes_clean.{ext}',dpi=220,facecolor='white',bbox_inches='tight')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,10),subplot_kw={'projection':ccrs.PlateCarree()})
    draw(ax,NAMES)
    handles=[plt.Line2D([0],[0],color=c, label=n, linestyle='--' if n=='Brasil' else '-') for n,c in zip(NAMES,COLORS)]
    ax.legend(handles=handles,loc='upper right',framealpha=1,fontsize=10)
    ax.set_title('Caixas de seleção regional',fontsize=16,pad=15)
    for ext in ('png','pdf'):
        fig.savefig(out/f'regional_boxes_overview.{ext}',dpi=220,facecolor='white',bbox_inches='tight')
    plt.close(fig)
    print(json.dumps(boxes,ensure_ascii=False,indent=2))
    print(f'Processed {len(files)} correlation files; products in {out}')

if __name__ == '__main__':
    main()
