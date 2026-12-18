"""Plot arithmetic means of correlation or AROC inside approved boxes."""
from pathlib import Path
import argparse
import json
import unicodedata
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from config import OUTPUT_DIR, REGION_BOXES_DIR

MODELS = [('BAM', 'bam12_egeon', '#003366'), ('CAM6, MOM6', 'cesm', '#006400'),
          ('CAM7, MOM6', 'cesm_cam7', '#000000')]
SEASONS = [('SON', '08', 'Primavera - SON'), ('DJF', '11', 'Verão - DJF')]


def display_model(name):
    # Tighten punctuation optically while retaining plain names in the CSV.
    return r'$\mathregular{CAM7\!{,}\ MOM6}$' if name == 'CAM7, MOM6' else name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=OUTPUT_DIR)
    parser.add_argument('--boxes', type=Path, default=REGION_BOXES_DIR / 'region_boxes.json')
    parser.add_argument('--output-dir', type=Path, default=REGION_BOXES_DIR / 'bars')
    parser.add_argument('--metric', choices=['correlation', 'arocmed'], default='correlation')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    boxes = json.loads(args.boxes.read_text())
    is_aroc = args.metric == 'arocmed'
    variable = 'arocmed' if is_aroc else 'corskill'
    mean_column = f'mean_{variable}'
    product = 'arocmed' if is_aroc else 'correlation'
    rows = []
    for model, prefix, color in MODELS:
        for season, month, label in SEASONS:
            path = args.input_dir/f'{prefix}_prec_nocalib_1993-2012_init{month}_{season}_{product}.nc'
            with xr.open_dataset(path) as source:
                ds = source.assign_coords(lon=((source.lon+180)%360)-180).sortby('lon').sortby('lat')
                for region, b in boxes.items():
                    sub = ds.sel(lon=slice(b['lon_min'], b['lon_max']), lat=slice(b['lat_min'], b['lat_max']))
                    values = sub[variable].values
                    finite = np.isfinite(values)
                    if not finite.any():
                        raise ValueError(f'No valid {variable}: {model}, {season}, {region}')
                    row = dict(region=region, model=model, season=season,
                        valid_points=int(finite.sum()), total_points=values.size,
                        source_file=str(path), **b)
                    row[mean_column] = float(values[finite].mean())
                    if not is_aroc:
                        row['mean_pearson_r'] = float(sub.pearson_r.where(np.isfinite(sub.pearson_r)).mean())
                    rows.append(row)
    table = pd.DataFrame(rows)
    csv_name = 'norte_do_nordeste_correlation_means.csv' if list(boxes) == ['Norte do Nordeste'] else 'regional_correlation_means.csv'
    if is_aroc:
        csv_name = 'regional_arocmed_means.csv'
    table.to_csv(args.output_dir/csv_name, index=False)
    plt.rcParams.update({'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False})

    def draw(ax, region):
        frame = table[table.region == region]
        x = np.arange(2)
        spacing = .26
        width = spacing
        for i, (model, _, color) in enumerate(MODELS):
            vals = [float(frame[(frame.model == model) & (frame.season == s)][mean_column].iloc[0]) for s, _, _ in SEASONS]
            bars = ax.bar(x + (i-1)*spacing, vals, width=width, color=color, label=model, zorder=3)
            bar_name = model.replace(', ', ',\n')
            ax.bar_label(bars, labels=[bar_name] * len(vals), padding=5, fontsize=8,
                         rotation=0, multialignment='center')
        ax.set_xticks(x, [s[2] for s in SEASONS])
        ax.set_ylim(0,1)
        ax.set_yticks(np.arange(0,1.01,.2))
        ax.set_xlim(-.55,1.55)
        ax.set_ylabel('AROC médio' if is_aroc else 'Correlação média')
        if is_aroc:
            ax.axhline(.5, color='0.45', linestyle='--', linewidth=.8, zorder=2)
        ax.set_title(region, fontsize=14, weight='bold', pad=12)
        ax.grid(axis='y', color='0.9', linewidth=.7, zorder=0)
        ax.tick_params(axis='x', length=0, pad=10)

    handles = [Patch(facecolor=c, label=display_model(n)) for n, _, c in MODELS]
    ncols = min(3, len(boxes))
    nrows = (len(boxes) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(14 if ncols == 3 else 7, 4.25*nrows if nrows > 1 else 5.5), squeeze=False)
    for ax, region in zip(axes.flat, boxes):
        draw(ax, region)
    for ax in list(axes.flat)[len(boxes):]:
        ax.set_visible(False)
    title = 'AROC — acima/abaixo da média | 1993–2012' if is_aroc else 'Correlação média por região | 1993–2012'
    fig.suptitle(title, fontsize=18, y=.985)
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,.95), ncol=3, frameon=False)
    fig.subplots_adjust(top=.85, bottom=.09, left=.065, right=.985, hspace=.43, wspace=.28)
    if len(boxes) > 1:
        for ext in ('png','pdf'):
            fig.savefig(args.output_dir/f'regional_{product}_bars.{ext}', dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    for region in boxes:
        fig, ax = plt.subplots(figsize=(7,5))
        draw(ax, region)
        if is_aroc:
            ax.set_title(f'{region}\nAROC — acima/abaixo da média (1993–2012)', fontsize=12, weight='bold', pad=12)
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5,.94), ncol=3, frameon=False)
        fig.subplots_adjust(top=.77, bottom=.14, left=.12, right=.97)
        for ext in ('png','pdf'):
            fig.savefig(args.output_dir/f"{product}_bars_{unicodedata.normalize('NFKD', region).encode('ascii', 'ignore').decode().lower().replace('-', '_').replace(' ', '_')}.{ext}", dpi=220, bbox_inches='tight', facecolor='white')
        plt.close(fig)
    print(table.pivot(index='region', columns=['season','model'], values=mean_column).round(4).to_string())
    print('Saved plots and means to', args.output_dir)


if __name__ == '__main__':
    main()
