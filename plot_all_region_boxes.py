"""Plot all configured selection boxes in separate, adjacent map panels."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.io.shapereader import Reader

from config import REGION_BOXES_DIR

ROOT = Path(__file__).resolve().parent


def main():
    out = REGION_BOXES_DIR
    boxes = json.loads((out / 'region_boxes.json').read_text())
    # Simplify boundaries for display only; selection boxes remain exact.
    states = [g.simplify(.01, preserve_topology=True) for g in Reader(str(ROOT.parent / 'seasonal/src/plotting/shapes/BR_UF_2022.shp')).geometries()]
    crs = ccrs.PlateCarree()
    fig, axes = plt.subplots((len(boxes)+2)//3, 3, figsize=(17, 15), subplot_kw={'projection': crs})
    for i, (ax, (name, b)) in enumerate(zip(axes.flat, boxes.items())):
        worldwide = b['lon_min'] == -180 and b['lon_max'] == 180
        if worldwide:
            ax.set_global()
        else:
            ax.set_extent([-80, -30, -38, 10], crs=crs)
        ax.add_feature(cfeature.LAND.with_scale('110m'), facecolor='#eeeeea')
        ax.coastlines(resolution='110m', linewidth=.55)
        ax.add_feature(cfeature.BORDERS.with_scale('110m'), linewidth=.35, edgecolor='0.5')
        if not worldwide:
            ax.add_geometries(states, crs, facecolor='none', edgecolor='0.6', linewidth=.35)
        color = plt.get_cmap('tab10')(i)
        ax.add_patch(Rectangle((b['lon_min'], b['lat_min']), b['lon_max']-b['lon_min'], b['lat_max']-b['lat_min'], facecolor=color, alpha=.12, edgecolor='none', transform=crs, zorder=3))
        ax.add_patch(Rectangle((b['lon_min'], b['lat_min']), b['lon_max']-b['lon_min'], b['lat_max']-b['lat_min'], fill=False, edgecolor=color, linewidth=2.2, transform=crs, clip_on=False, zorder=5))
        gl = ax.gridlines(draw_labels=True, linewidth=.3, color='0.65', xlocs=range(-180,181,60) if worldwide else range(-80,-29,10), ylocs=range(-90,91,30) if worldwide else range(-30,11,10))
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {'size': 8}
        ax.set_title(name, fontsize=14, weight='bold', pad=12)
        ax.text(.5, -.30 if worldwide else -.17, f"Longitude: {b['lon_min']:g}° a {b['lon_max']:g}°\nLatitude: {b['lat_min']:g}° a {b['lat_max']:g}°", transform=ax.transAxes, ha='center', fontsize=9)
    for ax in list(axes.flat)[len(boxes):]:
        ax.set_visible(False)
    fig.suptitle('Caixas de seleção — todas as áreas', fontsize=21, y=.98)
    fig.subplots_adjust(top=.93, bottom=.07, hspace=.42, wspace=.22)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'regional_boxes_all.{ext}', dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main()
