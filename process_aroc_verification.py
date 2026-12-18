"""AROC mean event, using seasonal nocalib LOO probabilities and AUROC modules."""
from pathlib import Path
import argparse
import json
import logging
import numpy as np
import pandas as pd
import xarray as xr
from config import AROC_DIR, MEMBERS, OUTPUT_DIR, get_model_variant
from utils.io import discover_member_files
from utils.calculations import prect_to_monthly_mm
from process_verification import (YEARS, SEASONS, valid_dates, validate_member,
    interpolate_to_gpcp, aggregate_season, save_atomic, REGIONS, render_map,
    _verification_style, verification_palette)
from process_bam_verification import source_file, select_months
from audit_aroc_members import audit
from src.verification.cross_validation import (compute_nocalib_model_year,
    compute_hcst_statistics, compute_obs_statistics, build_observation_reference)
from src.verification.metrics import compute_auroc

MODELS={'bam':('bam12_egeon','BAM'), 'default':('cesm','CAM6, MOM6'), 'cam7':('cesm_cam7','CAM7, MOM6')}
LOG=logging.getLogger(__name__)


def member_totals(model, year, month):
    dates=valid_dates(year,month)
    fields=[]
    if model=='bam':
        with xr.open_dataset(source_file(year,month),decode_times=False) as ds:
            selected=select_months(ds,year,month)
            for member in MEMBERS:
                monthly=interpolate_to_gpcp(selected.sel(ens=member,drop=True).load())
                fields.append(aggregate_season('seas00',{f'mnth{i:02d}':monthly.isel(time=i,drop=True) for i in range(3)}))
    else:
        variant=get_model_variant(model)
        for path in discover_member_files(variant.data_dir/str(year)/f'{month:02d}',MEMBERS):
            with xr.open_dataset(path) as ds:
                indices=validate_member(ds,dates,path)
                field=interpolate_to_gpcp(ds.PRECT.isel(time=indices).load()).assign_coords(time=dates)
                monthly=prect_to_monthly_mm(field,field.time.dt.days_in_month)
                fields.append(aggregate_season('seas00',{f'mnth{i:02d}':monthly.isel(time=i,drop=True) for i in range(3)}))
    result=xr.concat(fields,dim=xr.IndexVariable('member',list(MEMBERS)),join='exact').reset_coords(drop=True)
    if not np.isfinite(result).all():
        raise ValueError(f'Nonfinite member values: {model} {year} {month}')
    return result


def probabilities(members,obs):
    """Call the existing seasonal nocalib and observation LOO routines."""
    members,obs=xr.align(members,obs,join='exact')
    if not np.isfinite(members).all() or not np.isfinite(obs).all():
        raise ValueError('Inputs must be finite before binary comparisons')
    ensemble=members.mean('member')
    probs=[]; events=[]; model_thresholds=[]; obs_thresholds=[]
    for year in members.year.values:
        y=int(year)
        hstats=compute_hcst_statistics({'season':ensemble},y)
        forecast=compute_nocalib_model_year({'season':members},{'season':ensemble.sel(year=y)},y,hstats)['season']
        ostats=compute_obs_statistics({'season':obs},y)
        ref=build_observation_reference({'season':obs},ostats,y)['season']
        probs.append(forecast['above_mean'].reset_coords(drop=True))
        events.append((ref['total']>=ref['mean']).astype('int8').reset_coords(drop=True))
        model_thresholds.append(hstats['season']['mean'].reset_coords(drop=True))
        obs_thresholds.append(ref['mean'].reset_coords(drop=True))
    coord=xr.IndexVariable('year',members.year.values)
    return xr.Dataset({
        'probability_above_mean':xr.concat(probs,dim=coord),
        'event_above_mean':xr.concat(events,dim=coord),
        'model_mean_loo':xr.concat(model_thresholds,dim=coord),
        'observation_mean_loo':xr.concat(obs_thresholds,dim=coord),
    })


def verify_ensemble_reference(members, reference, model, month):
    """Account explicitly for memberwise clipping, never relax tolerances blindly."""
    members, reference = xr.align(members, reference, join='exact')
    difference = members.mean('member') - reference
    for year in members.year.values:
        diff = difference.sel(year=year)
        if np.allclose(diff, 0, atol=1e-8, rtol=0):
            continue
        if model == 'bam':
            raise ValueError('Unexpected BAM ensemble mismatch')
        variant = get_model_variant(model)
        dates = valid_dates(int(year), month)
        raw = []
        for path in discover_member_files(variant.data_dir / str(year) / f'{month:02d}', MEMBERS):
            with xr.open_dataset(path) as ds:
                indices = validate_member(ds, dates, path)
                raw.append(interpolate_to_gpcp(ds.PRECT.isel(time=indices).load()).assign_coords(time=dates))
        rates = xr.concat(raw, dim='member')
        expected = (prect_to_monthly_mm(rates, rates.time.dt.days_in_month).mean('member')
                    - prect_to_monthly_mm(rates.mean('member'), rates.time.dt.days_in_month)).sum('time')
        np.testing.assert_allclose(diff, expected, atol=1e-8, rtol=0)
        LOG.info('%s %s %s: diferença explicada pelo corte de negativos por membro; máximo %.8f mm',
                 model, SEASONS[month], year, float(abs(diff).max()))
    return difference


def plot(aroc,model,month,out):
    prefix,title=MODELS[model]
    if model=='cam7':
        title=r'$\mathregular{CAM7\!{,}\ MOM6}$'
    titles=(f'ROC AREA: {title}  REF: GPCP',
            'POS. OR NEG. PRECIPITATION ANOMALY (1993-2012)',
            f'ISSUED: { {8:"AUG",11:"NOV"}[month]} VALID FOR {SEASONS[month]}')
    style=_verification_style('prec','arocmed','seas')
    palette=verification_palette(style.palette_files)
    for region in REGIONS:
        if region.name in ('gl','as'):
            path=out/'figures/verification'/f'{prefix}_prec_nocalib_1993-2012_init{month:02d}_{SEASONS[month]}_arocmed_{region.name}.png'
            render_map(aroc,region,style,path,titles,palette,skip_existing=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=AROC_DIR)
    p.add_argument('--models',nargs='+',choices=list(MODELS),default=list(MODELS))
    p.add_argument('--only-maps',action='store_true')
    args=p.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    if not args.only_maps:
        audit(out/'member_audit.json')
    for model in args.models:
        prefix,title=MODELS[model]
        for month,season in SEASONS.items():
            stem=f'{prefix}_prec_nocalib_1993-2012_init{month:02d}_{season}'
            metric_path=out/f'{stem}_arocmed.nc'
            if args.only_maps:
                with xr.open_dataset(metric_path) as ds:
                    plot(ds.arocmed.load(),model,month,out)
                continue
            fields=[]
            for year in YEARS:
                cache=out/'member_cache'/f'{prefix}_init{month:02d}_{year}_members.nc'
                if cache.exists():
                    with xr.open_dataset(cache) as ds:
                        field=ds.member_total.load()
                else:
                    field=member_totals(model,year,month)
                    cache.parent.mkdir(exist_ok=True)
                    save_atomic(xr.Dataset({'member_total':field}),cache)
                fields.append(field)
                LOG.info('%s %s %s: 10 membros prontos',title,season,year)
            members=xr.concat(fields,dim=xr.IndexVariable('year',YEARS),join='exact')
            with xr.open_dataset(OUTPUT_DIR/f'{stem}_anomalies.nc') as reference:
                obs=reference.gpcp_total.reset_coords(drop=True).load()
                ensemble=reference.ensemble_total.reset_coords(drop=True).load()
            difference = verify_ensemble_reference(members, ensemble, model, month)
            LOG.info('%s %s: consistência com a verificação de correlação validada',title,season)
            cv=probabilities(members,obs)
            cv['probability_below_mean']=1-cv.probability_above_mean
            cv['event_below_mean']=1-cv.event_above_mean
            LOG.info('%s %s: calculando AROC',title,season)
            above=compute_auroc(cv.event_above_mean,cv.probability_above_mean)
            below=compute_auroc(cv.event_below_mean,cv.probability_below_mean)
            np.testing.assert_allclose(above,below,atol=1e-12,equal_nan=True)
            attrs=dict(model=title,climatology_period='1993-2012',initialization_month=month,
                season=season,number_of_members=10,calibration='nocalib',observation='GPCP',
                cross_validation='leave-one-year-out; 19 years and 10 members for model threshold; 19 years for observation threshold',
                above_event='total >= respective leave-one-year-out climatological mean',
                below_event='total < respective leave-one-year-out climatological mean; exact complement',
                probability_method='seasonal.compute_nocalib_model_year: fraction of members >= model LOO mean',
                metric_method='seasonal.compute_auroc: sklearn ROC AUC; NaN if fewer than 3 valid pairs or a single observed class',
                aggregation='sum of 3 monthly precipitation accumulations; same GPCP grid and units as correlation',
                year_definition='initialization year; DJF ends in following year',
                complementary_auc='Above and below mean AUC agree; arocmed represents both, not an average')
            attrs['member_clipping'] = 'CESM negative monthly rates clipped per member by existing converter; correlation clipped ensemble-mean rates. Any difference is checked against raw monthly members.'
            attrs['max_ensemble_difference_mm'] = float(abs(difference).max())
            cv.attrs.update(attrs)
            cv['member_total']=members
            cv['ensemble_difference_from_correlation']=difference
            cv['observation_total']=obs
            cv.member_total.attrs['units']='mm'
            cv.observation_total.attrs['units']='mm'
            dates=[valid_dates(y,month) for y in YEARS]
            cv=cv.assign_coords(valid_start=('year',[d[0].to_datetime64() for d in dates]),
                                valid_end=('year',[(d[-1]+pd.offsets.MonthEnd()).to_datetime64() for d in dates]))
            save_atomic(cv,out/f'{stem}_arocmed_inputs.nc')
            metrics=xr.Dataset({'arocmed':above,'aroc_below_mean':below,
                'n_pairs':(np.isfinite(cv.probability_above_mean)&np.isfinite(cv.event_above_mean)).sum('year'),
                'n_events_above':cv.event_above_mean.sum('year')},attrs=attrs)
            metrics.arocmed.attrs.update(units='1',long_name='ROC area for precipitation above/equal climatological mean; identical to complementary below-mean AUC')
            metrics.aroc_below_mean.attrs.update(units='1',long_name='ROC area for precipitation strictly below climatological mean')
            save_atomic(metrics,metric_path)
            plot(above,model,month,out)
            LOG.info('CONCLUIDO %s %s',title,season)

if __name__=='__main__':
    main()
