"""Audit actual member IDs before AROC processing."""
import json
import xarray as xr
from config import AROC_DIR, MEMBERS, get_model_variant
from utils.io import discover_member_files, member_from_filename
from process_bam_verification import source_file

def audit(output):
    rows=[]
    for name in ['default','cam7','bam']:
        for month in [8,11]:
            for year in range(1993,2013):
                if name=='bam':
                    path=source_file(year,month)
                    with xr.open_dataset(path,decode_times=False) as ds:
                        ids=ds.ens.values.tolist()
                    files=[str(path)]
                else:
                    variant=get_model_variant(name)
                    paths=discover_member_files(variant.data_dir/str(year)/f'{month:02d}',MEMBERS)
                    ids=[member_from_filename(p) for p in paths]
                    files=[str(p) for p in paths]
                if ids!=list(MEMBERS):
                    raise ValueError((name,year,month,ids))
                rows.append(dict(model=name,year=year,month=month,members=ids,files=files))
        print(name,': 10 membros em todos os 20 anos e ambas inicializações',flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(rows,indent=2))
    return rows

if __name__=='__main__':
    audit(AROC_DIR / 'member_audit.json')
