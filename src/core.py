"""Scientific definitions and verified input loaders for the V5 analysis."""
import hashlib
from pathlib import Path

import numpy as np
import yaml
from netCDF4 import Dataset

CFG = yaml.safe_load((Path(__file__).resolve().parents[1]/'config/science.yml').read_text())
YEAR0 = CFG['first_year']
NYEARS = CFG['years']
YEARS = np.arange(YEAR0, YEAR0+NYEARS)
MONTH_DAYS = np.array(CFG['month_days'])
NDAY = int(MONTH_DAYS.sum())
MONTH_STARTS = np.r_[0, MONTH_DAYS.cumsum()[:-1]]
MONTH_ORDER = np.roll(np.arange(12), -7)
DAY_ORDER = np.roll(np.arange(NDAY), -MONTH_STARTS[7])
REGION_NAMES = list(CFG['regions'])
REGION_ORDER = CFG['display_order']
SPAWNING_MONTHS = list(CFG['regions'].values())
REGIONAL_PERIODS = CFG['periods']
MAIN_PERIODS = [(f'{lo}–{hi}', lo, hi) for lo,hi in REGIONAL_PERIODS]
CLASS_NAMES = CFG['classes']
CLASS_COLORS = ['#595959', '#73B3F2', '#FAD948', '#F26633', '#CC1A1A']
THRESHOLDS = np.array(CFG['bounds_c'])
REPAIRED = Path('revisions/20261011/maintenance/data/event-id-int32-v1')


def classify(sst):
    """Each lower boundary belongs to the warmer class."""
    return np.where(np.isfinite(sst), np.digitize(sst, THRESHOLDS), -1)


def check_ids(ids, shape):
    if ids.shape != shape or ids.dtype != np.int32 or np.ma.getmaskarray(ids).any():
        raise ValueError('Expected aligned, complete int32 event IDs')
    if ids.min() < 0:
        raise ValueError('Negative event ID')


def load_inputs(root):
    result, digests = {}, {}
    for name in CFG['baselines']:
        path = root/REPAIRED/f'codarea_mhw_{name}baseline_compressed.nc'
        if path.resolve() != path or path.stat().st_size > 5000000:
            raise ValueError('Unexpected path or size')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != CFG['inputs_sha256'][name]:
            raise ValueError(f'Input checksum mismatch for {name}')
        digests[path.name] = digest
        with Dataset(path, 'r') as ds:
            ids = ds['mhw_if_2'][:]
            check_ids(ids, (8, NYEARS*NDAY))
            arr = {k: ds[k][:].filled(np.nan if k == 'sst_all' else -1)
                   for k in ('sst_all','temperature_class','mhw_class')}
        if any(x.shape != ids.shape for x in arr.values()):
            raise ValueError('Unexpected region or time dimensions')
        labels = arr['temperature_class']
        if not np.array_equal(ids > 0, arr["mhw_class"] == 1):
            raise ValueError("Event IDs disagree with detection mask")
        valid = np.isfinite(arr['sst_all']) & (labels >= 0)
        delta = valid & (classify(arr['sst_all']) != labels)
        if delta.any() and (np.abs(arr['sst_all'][delta,None]-THRESHOLDS).min(axis=1) > .0006).any():
            raise ValueError('Temperature labels disagree away from rounded edges')
        print(name, digest, 'event IDs', int(ids.min()), int(ids.max()),
              'classification discrepancies', int(delta.sum()))
        result[name] = arr
    return result, digests


def bootstrap(values, seed):
    v = np.asarray(values, dtype=float)
    if not len(v) or not np.isfinite(v).all():
        raise ValueError('Incomplete annual series')
    rng = np.random.default_rng(seed)
    means = rng.choice(v, (CFG['bootstrap']['draws'], len(v))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return [float(x) for x in (v.mean(), v.std(), low, high)]


def spawn_counts(arrays, region):
    # Months are selected inside each calendar year, even for Nov–Jan.
    months = np.repeat(np.arange(1,13), MONTH_DAYS)
    mask = np.isin(months, SPAWNING_MONTHS[region])
    hot = (arrays['temperature_class'][region] == 4) & (arrays['mhw_class'][region] == 1)
    return hot.reshape(-1, NDAY)[:, mask].sum(axis=1)


def display(stats):
    return f'{stats[0]:.1f} ({stats[2]:.1f}-{stats[3]:.1f})'


def table_s1(moving):
    rows = []
    for i, name in enumerate(REGION_NAMES):
        annual = spawn_counts(moving, i)
        months = SPAWNING_MONTHS[i]
        row = dict(region=name, spawning_months=','.join(map(str, months)),
                   season_days=int(MONTH_DAYS[np.array(months)-1].sum()))
        ranking = {}
        for j, (lo,hi) in enumerate(REGIONAL_PERIODS+[CFG['tail']]):
            period = f'{lo}-{hi}'
            seed = CFG['bootstrap']['regional_seed_base'] + len(name) + j % len(REGIONAL_PERIODS)
            stats = bootstrap(annual[lo-YEAR0:hi-YEAR0+1], seed)
            row[period] = display(stats)
            for key,value in zip(('mean','sd','ci_low','ci_high','n'), stats+[hi-lo+1]):
                row[period+'_'+key] = value
            if j < len(REGIONAL_PERIODS):
                ranking[period] = stats[0]
        row['peak_period'] = max(ranking, key=ranking.get)
        rows.append(row)
    return rows

def annual_class_counts(arrays):
    """Eight-region annual class exposure in MHW days; zero denotes no exposure."""
    cls = arrays['temperature_class'].reshape(8,NYEARS,NDAY)
    mhw = arrays['mhw_class'].reshape(8,NYEARS,NDAY)
    return np.stack([((cls == k) & (mhw == 1)).sum(axis=-1) for k in range(5)],axis=-1)


def daily_occurrence(arrays, start, end, category):
    """Percent of all selected years with MHW and category, per region/day."""
    cls = arrays['temperature_class'].reshape(8,NYEARS,NDAY)
    mhw = arrays['mhw_class'].reshape(8,NYEARS,NDAY)
    select = (YEARS >= start) & (YEARS <= end)
    return ((cls[:,select] == category) & (mhw[:,select] == 1)).mean(axis=1)*100


def monthly_sst(arrays, start, end):
    """Regional monthly SST conditional on detected MHW; missing stays missing.

    Return mean and number of finite MHW samples (region, month). Means pool
    detected days within the selected period, matching the old notebook before
    its interpolation and whole-curve removal.
    """
    sst = arrays['sst_all'].reshape(8,NYEARS,NDAY)
    mhw = arrays['mhw_class'].reshape(8,NYEARS,NDAY)
    select = (YEARS >= start) & (YEARS <= end)
    means = np.full((8,12),np.nan)
    counts = np.zeros((8,12),dtype=int)
    for month,(first,ndays) in enumerate(zip(MONTH_STARTS,MONTH_DAYS)):
        vals = sst[:,select,first:first+ndays]
        valid = (mhw[:,select,first:first+ndays] == 1) & np.isfinite(vals)
        counts[:,month] = valid.sum(axis=(1,2))
        np.divide(np.where(valid,vals,0).sum(axis=(1,2)),counts[:,month],
                  out=means[:,month],where=counts[:,month]>0)
    return means,counts


def finite_region_mean(means):
    """Equal-weight mean across regions with a finite regional conditional mean."""
    counts = np.isfinite(means).sum(axis=0)
    out = np.full(means.shape[1],np.nan)
    np.divide(np.nansum(means,axis=0),counts,out=out,where=counts>0)
    return out,counts
