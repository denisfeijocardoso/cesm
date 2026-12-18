"""Independent checks for produced AROC products and configured regional summaries."""
import unicodedata
from pathlib import Path
import json
import numpy as np
import pandas as pd
import xarray as xr
from PIL import Image
from config import AROC_DIR, OUTPUT_DIR, REGION_BOXES_DIR
from process_aroc_verification import MODELS, SEASONS

OUT = AROC_DIR


def pairwise_auc(event,prob):
    good=np.isfinite(event)&np.isfinite(prob)
    event=event[good]; prob=prob[good]
    pos=prob[event==1]; neg=prob[event==0]
    if len(prob)<3 or not len(pos) or not len(neg):
        return np.nan
    return float(((pos[:,None]>neg).astype(float)+.5*(pos[:,None]==neg)).mean())


def main():
    report=[]
    observations={}
    audit=json.loads((OUT/'member_audit.json').read_text())
    assert len(audit)==120
    assert all(row['members']==list(range(1,11)) for row in audit)
    for model,(prefix,_) in MODELS.items():
        for month,season in SEASONS.items():
            stem=f'{prefix}_prec_nocalib_1993-2012_init{month:02d}_{season}'
            with xr.open_dataset(OUT/f'{stem}_arocmed_inputs.nc') as s, xr.open_dataset(OUT/f'{stem}_arocmed.nc') as m:
                s=s.load();m=m.load()
                np.testing.assert_array_equal(s.year,np.arange(1993,2013))
                np.testing.assert_array_equal(s.member,np.arange(1,11))
                assert str(s.valid_end.values[-1])[:10] == ('2012-11-30' if month==8 else '2013-02-28')
                with xr.open_dataset(OUTPUT_DIR/f'{stem}_anomalies.nc') as original:
                    difference = s.get('ensemble_difference_from_correlation', 0)
                    np.testing.assert_allclose(s.member_total.mean('member')-difference,original.ensemble_total,atol=1e-8,rtol=0)
                    np.testing.assert_array_equal(s.observation_total,original.gpcp_total)
                members=s.member_total.transpose('year','member','lat','lon').values
                obs=s.observation_total.transpose('year','lat','lon').values
                probs=s.probability_above_mean.transpose('year','lat','lon').values
                events=s.event_above_mean.transpose('year','lat','lon').values
                assert np.isfinite(members).all() and np.isfinite(obs).all()
                if month in observations:
                    np.testing.assert_array_equal(obs,observations[month])
                observations[month]=obs
                for i in range(20):
                    train=np.arange(20)!=i
                    threshold=members[train].mean(axis=(0,1))
                    observed_mean=obs[train].mean(axis=0)
                    np.testing.assert_allclose(s.model_mean_loo.isel(year=i),threshold,atol=1e-8)
                    np.testing.assert_allclose(s.observation_mean_loo.isel(year=i),observed_mean,atol=1e-8)
                    np.testing.assert_array_equal(events[i],obs[i]>=observed_mean)
                    np.testing.assert_allclose(probs[i],(members[i]>=threshold).mean(axis=0),atol=1e-12)
                assert np.all((probs>=0)&(probs<=1))
                np.testing.assert_allclose(probs*10,np.round(probs*10),atol=1e-10)
                np.testing.assert_array_equal(m.n_pairs,20)
                auc=m.arocmed.values
                expected_nan=(events.sum(axis=0)==0)|(events.sum(axis=0)==20)
                np.testing.assert_array_equal(np.isnan(auc),expected_nan)
                assert ((auc[np.isfinite(auc)]>=0)&(auc[np.isfinite(auc)]<=1)).all()
                np.testing.assert_allclose(m.arocmed,m.aroc_below_mean,atol=1e-12,equal_nan=True)
                idx=np.linspace(0,auc.size-1,80,dtype=int)
                e=events.reshape(20,-1);p=probs.reshape(20,-1)
                independent=np.array([pairwise_auc(e[:,j],p[:,j]) for j in idx])
                np.testing.assert_allclose(auc.ravel()[idx],independent,atol=1e-12,equal_nan=True)
                report.append(dict(model=model,season=season,grid_points=auc.size,valid_aroc=int(np.isfinite(auc).sum()),undefined_aroc=int(np.isnan(auc).sum()),independent_auc_checks=len(idx)))
    table=pd.read_csv(OUT/'figures/verification/regions/bars/regional_arocmed_means.csv')
    approved=json.loads((REGION_BOXES_DIR/'region_boxes.json').read_text())
    approved.update(json.loads((REGION_BOXES_DIR/'region_boxes_norte_do_nordeste.json').read_text()))
    assert len(table) == len(approved)*len(MODELS)*len(SEASONS)
    assert set(table.region) == set(approved)
    for row in table.itertuples():
        for key,value in approved[row.region].items():
            assert getattr(row,key)==value
        path=OUT/Path(row.source_file).name
        with xr.open_dataset(path) as source:
            src=source.assign_coords(lon=((source.lon+180)%360)-180).sortby('lon')
            sub=src.arocmed.sel(lat=slice(row.lat_min,row.lat_max),lon=slice(row.lon_min,row.lon_max))
            assert np.isclose(float(sub.mean()),row.mean_arocmed)
            assert int(np.isfinite(sub).sum())==row.valid_points
    for prefix,_ in MODELS.values():
        for month,season in SEASONS.items():
            for region in ['as','gl']:
                path=OUT/f'figures/verification/{prefix}_prec_nocalib_1993-2012_init{month:02d}_{season}_arocmed_{region}.png'
                assert path.stat().st_size>10000
                with Image.open(path) as image:
                    image.verify()
    for name in ['regional_arocmed_bars']+['arocmed_bars_'+unicodedata.normalize('NFKD', n).encode('ascii', 'ignore').decode().lower().replace('-','_').replace(' ','_') for n in approved]:
        base=OUT/'figures/verification/regions/bars'/name
        with Image.open(base.with_suffix('.png')) as image:
            image.verify()
        assert base.with_suffix('.pdf').stat().st_size>1000
    (OUT/'arocmed_validation.json').write_text(json.dumps({'checks':report,'regional_means_checked':len(table),'member_configurations_checked':120},indent=2)+'\n')
    print(json.dumps(report,indent=2))
    print('All 42 regional means and 12 maps verified.')

if __name__=='__main__':
    main()
