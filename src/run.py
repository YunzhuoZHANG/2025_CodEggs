"""Build numerical deliverables and fail on changes to the reference results."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml
from scipy.io import loadmat

from core import (CFG, YEARS, YEAR0, REGION_NAMES, REGIONAL_PERIODS, CLASS_NAMES,
                  annual_class_counts, bootstrap, load_inputs, monthly_sst, table_s1)


def verify(condition, label):
    if not condition:
        raise ValueError(label)


def compare(actual, expected, name):
    np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=0, equal_nan=True, err_msg=name)


def validation(root, out):
    source = root/'heatwave_validation'
    mat = loadmat(source/'check_all.mat')
    df = pd.DataFrame({'year': YEARS})
    for suffix, length in [('oisst',42), ('oista',40), ('awim',104), ('awif',104)]:
        for metric in ['mtp','meand']:
            key = f'{metric}_{suffix}_space'
            values = mat[key].squeeze()
            verify(values.shape == (length,), key)
            df[key] = pd.Series(values)
    name = 'meanspace_wide.csv'
    df.to_csv(out/name, index=False, float_format='%.6f')
    pd.testing.assert_frame_equal(pd.read_csv(out/name), pd.read_csv(source/name), check_exact=True)
    print('PASS validation 104 rows, 8 series including missing periods')


def audit(root, reference, out):
    data, hashes = load_inputs(root)
    counts = {key: annual_class_counts(value) for key,value in data.items()}
    # Preserve the reference key order and line endings for the delivery checksum.
    annual = dict(years=YEARS.tolist(), class_names=CLASS_NAMES,
                  definition='Annual days where stored mhw_class == 1 and temperature_class == k; '
                             'eight-region arithmetic average; legacy 104 x 365 convention.',
                  source_sha256=hashes)
    for key, values in counts.items():
        yearly = values.mean(axis=0)
        annual[key] = yearly.tolist()
        # Independent region-by-day reduction.
        x = data[key]
        for k in range(5):
            valid = (x['mhw_class']==1) & (x['temperature_class']==k)
            compare(valid.sum(axis=0).reshape(104,365).sum(axis=1)/8, yearly[:,k], key)
    payload = json.dumps(annual, indent=2).replace('\n','\r\n').encode()
    (out/'annual_exposure.json').write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    print('annual SHA256',digest)
    verify(digest == 'b86dd4f0852fe4e8b784e0574c8f4bd5de6c030278241659ecf0e797debd2a45',
           'annual series delivery checksum')
    print('PASS 2 x 104 x 5 annual values')
    results = reference/'results'
    tail = json.loads((results/'tail4-summary.json').read_text())
    table = table_s1(data['moving'])
    original = json.loads((results/'table1-summary.json').read_text())
    verify(len(table)==8, 'region count')
    for row, main, last in zip(table,original,tail['table'],strict=True):
        for expected in (main,last):
            for key, value in expected.items():
                if expected is last and key=='peak_period':
                    continue
                if isinstance(value,str):
                    verify(row[key]==value, (row['region'],key,row[key],value))
                else:
                    compare(row[key], value, key)
    pd.DataFrame(table).to_csv(out/'TableS1.csv',index=False)
    columns = [f'{lo}-{hi}' for lo,hi in REGIONAL_PERIODS+[CFG['tail']]]
    for item in table:
        print('S1', item['region'], *(item[k] for k in columns), item['peak_period'])
    print('PASS TableS1 48 means/SD/CI/n, formatted cells and 8 peaks')
    summaries = []
    for row in json.loads((results/'overall-summary.json').read_text())+tail['overall']:
        base,metric,period = (row[k] for k in ('baseline','metric','period'))
        lo,hi = map(int, period.split()[0].split('-'))
        series = counts[base].mean(axis=0)[lo-YEAR0:hi-YEAR0+1]
        values = series[:,4] if metric=='Severe' else series[:,3:].sum(axis=1)
        seed = CFG['bootstrap']['overall_seed_base'] + len(base)+len(metric)+len(period)
        stats = bootstrap(values,seed)
        compare(stats+[len(values)], [row[k] for k in ('mean_days_per_year','sd','ci95_low','ci95_high','n_years')],period)
        summaries.append([base,metric,period,*stats])
    verify(len(summaries)==24,'overall row count')
    pd.DataFrame(summaries,columns=['baseline','metric','period','mean','sd','low','high']).to_csv(out/'overall.csv',index=False)
    print('PASS overall 24 estimates including tail')
    category = pd.read_csv(results/'all-category-statistics.csv')
    verify(len(category)==60,'class row count')
    for row in category.itertuples():
        lo,hi = map(int,row.period.split('-'))
        values = np.array(annual[row.baseline])[lo-YEAR0:hi-YEAR0+1,CLASS_NAMES.index(row.metric)]
        seed = CFG['bootstrap']['overall_seed_base']+len(row.baseline)+len(row.metric)+len(row.period)
        compare(bootstrap(values,seed),[row.mean,row.sd,row.ci_low,row.ci_high],row.period)
    month = pd.read_csv(results/'monthly-samples.csv')
    verify(len(month)==1152,'month row count')
    cache = {(b,lo,hi): monthly_sst(data[b],lo,hi) for b in data
             for lo,hi in REGIONAL_PERIODS+[CFG['tail']]}
    for row in month.itertuples():
        idx = REGION_NAMES.index(row.region), row.month-1
        mean, n = cache[row.baseline,row.start,row.end]
        compare([mean[idx],n[idx]],[row.conditional_mean_C,row.MHW_day_samples],row.region)
    print('PASS 60 class summaries and 1152 regional monthly SST/sample counts')
    validation(root,out)
    return data, counts, table


def main():
    paths = yaml.safe_load(Path(sys.argv[1]).read_text())
    root, ref, maps = [Path(paths[k]).resolve(strict=True) for k in ('data_root','reference','map_dir')]
    code = Path(__file__).resolve().parents[1]
    if any(Path.cwd().is_relative_to(x) for x in (code,root,ref,maps)):
        raise ValueError('Use a fresh run directory outside inputs and code')
    out = Path.cwd()/'products'
    out.mkdir()
    subprocess.run(['Rscript','--vanilla',str(code/'R/tpc.R'),'replay',str(root/'Polar cod TPC')],
                   cwd=out,check=True)
    data,counts,table = audit(root,ref,out)
    if '--figures' in sys.argv:
        from figures import render
        render(root,maps,out,data,counts,table,ref)
    print('PASS all requested stages')


if __name__=='__main__':
    main()
