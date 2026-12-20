"""V5 vector layouts and supplementary panels adapted from equal-period figures."""
import csv
import json
import subprocess

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from PIL import Image
from core import (CLASS_COLORS, CLASS_NAMES, DAY_ORDER, MAIN_PERIODS, MONTH_DAYS,
                  MONTH_ORDER, REGION_NAMES, REGION_ORDER, REGIONAL_PERIODS,
                  SPAWNING_MONTHS, THRESHOLDS, YEARS, daily_occurrence,
                  finite_region_mean, monthly_sst)


def render(root, maps, out, DATA, COUNTS, table, reference):
    RUN_DIR = out
    def save(fig, name, old=None):
        for ext in ('png','pdf'):
            fig.savefig(out/f'{name}.{ext}', dpi=400 if old else 220,
                        bbox_inches='tight' if old else None, facecolor='white')
        plt.close(fig)
        if old:
            with Image.open(out/f'{name}.png') as im, Image.open(reference/'figures'/f'{old}_equal20.png') as ref:
                match = im.size==ref.size and im.tobytes()==ref.tobytes()
                print(name, 'reference raster', ref.size, 'new raster', im.size, 'pixels equal:',match)

                if not match:
                    raise ValueError(f'Raster regression: {name}')

    # Original SI sizing and typography
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,
     'axes.titlesize':9,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,
     'lines.linewidth':1.15,'axes.linewidth':.7,'savefig.dpi':400,
     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,
     'savefig.facecolor':'white','figure.facecolor':'white'})
    fig,axes=plt.subplots(2,2,figsize=(9,5.8),gridspec_kw={'width_ratios':[1.12,1]},layout='constrained')
    period_hatches=['','///','xxx','...','+++']; summary=[]
    for row,baseline in enumerate(['fixed','moving']):
        yearly=COUNTS[baseline].mean(axis=0)
        ax=axes[row,0]
        for k,(name,color) in enumerate(zip(CLASS_NAMES,CLASS_COLORS)):
            ax.plot(YEARS,yearly[:,k],color=color,label=name)
        for period_idx,(name,y0,y1) in enumerate(MAIN_PERIODS):
            yy=.945
            ax.plot([y0,y1],[yy,yy],transform=ax.get_xaxis_transform(),color='.4',lw=2,clip_on=False)
            ax.text((y0+y1)/2,yy+.009,name,transform=ax.get_xaxis_transform(),ha='center',fontsize=7)
        ax.axvspan(2081.5,2085,color='#EEEEEE',zorder=-2)
        ax.text(2083.2,.76,'4-year tail',rotation=90,ha='center',va='center',fontsize=6,transform=ax.get_xaxis_transform())
        upper=365 if baseline=='fixed' else max(10,float(yearly.max())*1.18)
        ax.set(xlim=(1982,2085),ylim=(0,upper),ylabel='MHW exposure (days yr$^{-1}$)',
               title=f'({chr(97+row*2)}) {baseline.capitalize()} baseline')
        ax.set_xticks([1982,2000,2020,2040,2060,2085]); ax.set_xlabel('Year')
        bx=axes[row,1];x=np.arange(5);width=.15
        for p,(name,y0,y1) in enumerate(MAIN_PERIODS):
            selected=yearly[(YEARS>=y0)&(YEARS<=y1)]
            means=selected.mean(axis=0);std=selected.std(axis=0,ddof=0)
            for k in range(5):
                bx.bar(x[k]+(p-2)*width,means[k],width=width,facecolor=CLASS_COLORS[k],
                       edgecolor='.3',linewidth=.5,hatch=period_hatches[p],yerr=std[k],
                       error_kw={'lw':.8,'capsize':2,'capthick':.8})
                summary.append({'baseline':baseline,'period':name,'start_year':y0,'end_year':y1,
                                'n_years':len(selected),'category':CLASS_NAMES[k],
                                'mean_days':float(means[k]),'SD_days':float(std[k])})
        bar_upper=365 if baseline=='fixed' else max(10,max(r['mean_days']+r['SD_days'] for r in summary if r['baseline']==baseline)*1.15)
        bx.set(xticks=x,xticklabels=CLASS_NAMES,ylim=(0,bar_upper),
               title=f'({chr(98+row*2)}) Period mean ± SD')
        bx.tick_params(axis='x',rotation=30)
    fig.legend(handles=[Patch(facecolor=c,label=n) for c,n in zip(CLASS_COLORS,CLASS_NAMES)],
               loc='outside lower center',ncol=5,frameon=False)
    # Keep the period legend one row, separate from the category colors.
    fig.legend(handles=[Patch(facecolor='white',edgecolor='.3',hatch=h,
                      label=f'{y0}–{y1}') for h,(name,y0,y1) in zip(period_hatches,MAIN_PERIODS)],
                      loc='outside upper center',ncol=5,frameon=False,fontsize=6.8)
    save(fig,'FigureS1','Figure2_full_year_exposure')
    with (RUN_DIR/'figure2_period_SD.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=summary[0].keys());writer.writeheader();writer.writerows(summary)
    import cartopy.crs as ccrs
    from cartopy.io import shapereader
    from matplotlib.path import Path as MplPath
    from matplotlib.colors import LinearSegmentedColormap,Normalize
    from shapely.geometry import box
    from shapely.ops import unary_union
    CARTOPY_DIR=maps
    land_path=CARTOPY_DIR/'ne_110m_land.shp'
    if not land_path.is_file():
        raise FileNotFoundError(f'Local Natural Earth land data required; no download attempted: {land_path}')
    land=list(shapereader.Reader(str(land_path)).geometries()); land_union=unary_union(land)

    boxes=[(-128,-125,69,72),(-54,-51,70,73),(30,70,63,76),(15,30,76,81),
           (-178,-160,67,72),(-40,-15,67,76),(-95,-74,51,64),(90,108,77,82)]
    fig=plt.figure(figsize=(7,9.7),layout='constrained')
    gs=fig.add_gridspec(5,4,height_ratios=[1.5,1,1,1,1],width_ratios=[1.14,1,1.14,1],hspace=.3,wspace=.17)
    axm=fig.add_subplot(gs[0,:2],projection=ccrs.NorthPolarStereo(central_longitude=0))
    axm.set_extent([-180,180,50,90],crs=ccrs.PlateCarree())
    theta=np.linspace(0,2*np.pi,400)
    axm.set_boundary(MplPath(np.column_stack([.5+.5*np.cos(theta),.5+.5*np.sin(theta)])),transform=axm.transAxes)
    axm.add_geometries(land,ccrs.PlateCarree(),facecolor='#dddddd',edgecolor='#666666',linewidth=.35)
    axm.gridlines(crs=ccrs.PlateCarree(),xlocs=np.arange(-180,181,60),ylocs=np.arange(50,91,10),
                 color='.7',linewidth=.4,linestyle=':')
    for number,index in enumerate(REGION_ORDER,1):
        w,e,s,n=boxes[index]; geom=box(w,s,e,n).difference(land_union)
        axm.add_geometries([geom],ccrs.PlateCarree(),facecolor='#64CBB3',edgecolor='#087F66',linewidth=.65,alpha=.75)
        # Number coordinates refer to geographic box centers, never data coordinates.
        lon,lat=(w+e)/2,(s+n)/2
        axm.text(lon,lat,str(number),transform=ccrs.PlateCarree(),fontsize=7,weight='bold',
                 ha='center',va='center',bbox={'facecolor':'white','alpha':.85,'edgecolor':'none','pad':.7})
    axm.set_title('North polar stereographic; 50–90°N',fontsize=8)
    key=fig.add_subplot(gs[0,2:]);key.axis('off')
    for number,index in enumerate(REGION_ORDER,1):
        key.text(0 if number<=4 else .54,.91-((number-1)%4)*.10,
                 f'{number}. {REGION_NAMES[index]}',fontsize=7)
    key.text(0,.49,'Green outlines: spawning months',color='#087F66',fontsize=7)
    key.text(0,.41,'Daily MHW occurrence (% of years)',fontsize=8)
    cmaps=[LinearSegmentedColormap.from_list('optimum',['white',CLASS_COLORS[1],'#124A7B']),
           LinearSegmentedColormap.from_list('severe',['white',CLASS_COLORS[4],'#780000'])]
    for k,cmap in enumerate(cmaps):
        cax=key.inset_axes([0,.26-k*.16,.90,.035])
        cb=fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0,25),cmap=cmap),cax=cax,orientation='horizontal',ticks=[0,5,10,15,20,25])
        cb.ax.tick_params(labelsize=6,pad=1);cb.ax.set_title(['Optimum','Severe'][k],fontsize=7,pad=2)
    # Daily August–July axis with six readable month labels, identical in every panel.
    new_month_days=MONTH_DAYS[MONTH_ORDER]
    month_mids=np.r_[0,new_month_days.cumsum()[:-1]]+new_month_days/2
    month_labels=np.array(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'])[MONTH_ORDER]
    frequency_records=[]
    for number,index in enumerate(REGION_ORDER,1):
        row=1+(number-1)//2; firstcol=0 if number%2 else 2
        for k,category in enumerate([1,4]):
            ax=fig.add_subplot(gs[row,firstcol+k])
            block=np.stack([daily_occurrence(DATA['moving'],a,b,category)[index] for a,b in REGIONAL_PERIODS])
            ax.imshow(block[:,DAY_ORDER],extent=[0,365,0,5],origin='lower',aspect='auto',interpolation='nearest',
                      cmap=cmaps[k],vmin=0,vmax=25,rasterized=True)
            ax.set_xticks(month_mids[::2],month_labels[::2]);ax.tick_params(axis='x',labelsize=7,rotation=35)
            ax.set_yticks(np.arange(5)+.5,[f'{a}–{b}' for a,b in REGIONAL_PERIODS] if k==0 else [])
            ax.tick_params(axis='y',labelsize=6)
            ax.set_title(f'{number}. {REGION_NAMES[index]}\n{CLASS_NAMES[category]}' if k==0 else CLASS_NAMES[category],fontsize=7.5)
            for month in SPAWNING_MONTHS[index]:
                display_month=list(MONTH_ORDER+1).index(month)
                start=int(new_month_days[:display_month].sum());length=int(new_month_days[display_month])
                ax.add_patch(Rectangle((start,0),length,5,fill=False,edgecolor='#087F66',lw=.9))
            frequency_records.append({'region':REGION_NAMES[index],'category':CLASS_NAMES[category],
                                       'minimum_pct':float(block.min()),'maximum_pct':float(block.max())})
    save(fig,'FigureS2','Figure3_regional_occurrence')
    (RUN_DIR/'figure3_frequency_report.json').write_text(json.dumps(frequency_records,indent=2))
    curves=[];sample_counts=[];region_counts=[]
    for start,end in REGIONAL_PERIODS:
        means,counts=monthly_sst(DATA['moving'],start,end)
        overall,nregions=finite_region_mean(means)
        curves.append(np.vstack([overall,means[REGION_ORDER]]))
        sample_counts.append(counts.tolist());region_counts.append(nregions.tolist())
    curves=np.stack(curves)
    fig,axes=plt.subplots(3,3,figsize=(7,6.05),sharex=True,sharey=True,layout='constrained')
    period_colors=['#440154','#414487','#2A788E','#22A884','#A0B80A']
    titles=['Mean of available regions']+[f'{i}. {REGION_NAMES[index]}' for i,index in enumerate(REGION_ORDER,1)]
    for panel,(ax,title) in enumerate(zip(axes.flat,titles)):
        ax.axhspan(THRESHOLDS[0],THRESHOLDS[1],color=CLASS_COLORS[1],alpha=.18)
        for start in THRESHOLDS:
            ax.axhline(start,color='.6',lw=.5,ls='--',zorder=0)
        for p,(start,end) in enumerate(REGIONAL_PERIODS):
            ax.plot(np.arange(12),curves[p,panel,MONTH_ORDER],color=period_colors[p],marker='o',ms=2,
                    label=f'{start}–{end}')
        if panel>0:
            region_index=REGION_ORDER[panel-1]
            for month in SPAWNING_MONTHS[region_index]:
                x=list(MONTH_ORDER+1).index(month)
                ax.axvspan(x-.46,x+.46,ymin=0,ymax=.035,color='#087F66')
        ax.set(title=title,xlim=(-.5,11.5));ax.grid(axis='y',color='.9',lw=.4)
        ax.set_xticks(np.arange(12)[::2],month_labels[::2]);ax.tick_params(axis='x',rotation=35)
        if panel%3==0:ax.set_ylabel('SST during MHWs (°C)')
        if panel>=6:ax.set_xlabel('Month (August–July)')
    fig.legend(handles=[Line2D([0],[0],color=c,label=f'{a}–{b}') for c,(a,b) in zip(period_colors,REGIONAL_PERIODS)],
               loc='outside lower center',ncol=5,frameon=False,fontsize=6.8)
    save(fig,'monthly','Figure4_monthly_MHW_SST')
    sampling={'monthly_mhw_sample_counts_original_region_order':sample_counts,
     'finite_regions_in_mean_by_month':region_counts,'interpolated':False,'amplitude_filter':False,
     'overall_mean':'equal-weight across finite regional conditional means; not area-weighted Arctic mean'}
    (RUN_DIR/'figure4_sampling_report.json').write_text(json.dumps(sampling,indent=2))
    # Supplied *_space summaries originate in check_all.mat. The retained export does not record spatial bounds, masks, aggregation weights or event-versus-day averaging order.
    VALIDATION=out/'meanspace_wide.csv'
    with VALIDATION.open() as handle:validation=list(csv.DictReader(handle))
    def column(name):
        return np.array([float(r[name]) if r[name] else np.nan for r in validation])
    validation_year=column('year'); assert np.array_equal(validation_year,YEARS)
    fig,axes=plt.subplots(2,2,figsize=(7,4.9),sharex=True,layout='constrained')
    source_colors={'OISST':'#2B6CB0','OSTIA':'#128C7E','AWI-CM3':'#D1495B'}
    for row,base in enumerate(['moving','fixed']):
        for col,(prefix,label) in enumerate([('mtp','Mean MHW temperature (°C)'),('meand','Mean duration (days)')]):
            ax=axes[row,col];awisuffix='awim' if base=='moving' else 'awif'
            for source,suffix in [('OISST','oisst'),('OSTIA','oista'),('AWI-CM3',awisuffix)]:
                vals=column(f'{prefix}_{suffix}_space')
                ax.plot(validation_year,vals,color=source_colors[source],label=source)
            ax.axvspan(2023,2085,color='#EEF2F7',zorder=-2)
            for endpoint,source in [(2021,'OSTIA'),(2023,'OISST')]:
                ax.axvline(endpoint,color=source_colors[source],ls=':',lw=.9)
            ax.set(title=f'({chr(97+2*row+col)}) {base.capitalize()} baseline',ylabel=label,xlim=(1982,2085))
            ax.set_xticks([1982,2000,2020,2040,2060,2085]);ax.grid(color='.9',lw=.5)
            if row:ax.set_xlabel('Year')
    fig.legend(handles=[Line2D([0],[0],color=color,label=source) for source,color in source_colors.items()],
               loc='outside lower center',ncol=3,frameon=False)
    save(fig,'FigureS3','Figure5_validation')
    for file in ['figure3_frequency_report.json','figure4_sampling_report.json']:
        expected = reference/'results/figure_execution_equal20_v3'/file
        if json.loads((out/file).read_text()) != json.loads(expected.read_text()):
            raise ValueError(file)
    print('PASS S2 frequency ranges and monthly sample composition')
    tpc = root/'Polar cod TPC'
    fit = np.genfromtxt(out/'tpc/tpc_central_fit_95CI.txt', names=True, delimiter='\t')
    with (tpc/'tpc_temperature_ranges.txt').open() as handle:
        warm = [float(r['t_max_C']) for r in csv.DictReader(handle,delimiter='\t') if r['side']=='warm']
    np.testing.assert_allclose(warm[:2],THRESHOLDS[2:])
    # Linear warm-side crossings on the regenerated median response.
    curve = fit['central_fit_pct']
    peak = curve.argmax()
    for fraction, threshold in zip((.80, .50), warm[:2]):
        level = fraction*curve[peak]
        index = peak + np.flatnonzero(curve[peak:] < level)[0]
        cols = [index,index-1]
        crossing = np.interp(level,curve[cols],fit['temp_C'][cols])
        np.testing.assert_equal(round(crossing,3), threshold)
        print('Warm crossing',fraction, crossing, 'rounded',threshold)
    fig = plt.figure(figsize=(512/72,535/72))
    fig.text(.016,.977,'a   Experimental thermal performance',size=10,weight='bold')
    ax = fig.add_axes([.103,.565,.856,.366])
    with (tpc/'egg data R.txt').open() as handle:
        eggs=[{key.strip():value.strip() for key,value in row.items()} for row in csv.DictReader(handle,delimiter='\t')]
    t=fit['temp_C']; central=fit['central_fit_pct']/100
    ax.fill_between(t,fit['lo95_pct']/100,fit['hi95_pct']/100,color='.86',alpha=.8,zorder=1)
    ax.plot(t,central,color='.25',lw=1.6,zorder=3)
    bounds=np.r_[-np.inf,THRESHOLDS,np.inf]
    for k,color in enumerate(CLASS_COLORS):
        selector=(t>=bounds[k]) & (t<bounds[k+1])
        ax.fill_between(t,0,central,where=selector,color=color,alpha=.20,zorder=2)
        ax.plot(t[selector],central[selector],color=color,lw=1.9,zorder=4)
    for study,marker,name in [('A','o','Barents Sea'),('B','^','Beaufort Sea'),('C','s','Bering Sea')]:
        samples=[x for x in eggs if x['Study'].strip()==study]
        ax.scatter([float(x['temp']) for x in samples],[float(x['hatch']) for x in samples],
                   marker=marker,s=17,c='.25',label=name,zorder=5)
    ax.errorbar(.491,1.08,xerr=np.array([[.491+.92],[1.352-.491]]),fmt='o',
                color=CLASS_COLORS[1],capsize=3,ms=4,zorder=6)
    ax.text(.02,.98,r'$T_{\mathrm{opt}}=0.491$ °C; 95% CrI: −0.920 to 1.352 °C',
            color='#2078A8',ha='left',va='top',transform=ax.transAxes,fontsize=8)
    ax.set(xlabel='Temperature (°C)',ylabel='Normalized hatching success',xlim=(-1.15,9.15),ylim=(-.015,1.17))
    ax.legend(loc='upper right',frameon=False)
    fig.legend(handles=[Patch(facecolor=c,label=n,alpha=.6) for c,n in zip(CLASS_COLORS,CLASS_NAMES)],
               title='Thermal-exposure categories',loc='lower center',ncol=5,frameon=False)
    annual = COUNTS['moving'].mean(axis=0)
    ax = fig.add_axes([.09,.19,.48,.255])
    colors = ['#888888','#67a9df','#d4ba3e','#ed9b6d','#bc2435']
    for k,color in enumerate(colors):
        ax.plot(YEARS, annual[:,k], color=color, lw=1.6 if k==4 else .75, alpha=1 if k==4 else .7)
    ax.axvspan(2081.5,2085.5,color='.9',zorder=0)
    ax.set(xlim=(1982,2085),ylim=(0,150),xticks=[1982,2002,2022,2042,2062,2085],
           xlabel='Year',ylabel='Annual exposure (days per year)')
    ax.set_title('b   Moving-baseline MHW exposure',loc='left',weight='bold',size=9)
    ax.grid(axis='y',alpha=.15)
    ax = fig.add_axes([.695,.19,.277,.255])
    for i, (label,lo,hi) in enumerate(MAIN_PERIODS):
        vals = annual[(YEARS>=lo)&(YEARS<=hi),4]
        ax.scatter(i+np.linspace(-.17,.17,len(vals)),vals,s=12,color=colors[4],
                   edgecolor='white',lw=.25,alpha=.75,zorder=3)
        ax.errorbar(i+.27,vals.mean(),yerr=vals.std(ddof=0),fmt='D',ms=3,color='k',capsize=2,lw=.9)
    ax.set_xticks(range(5),[p[0] for p in MAIN_PERIODS],rotation=48,ha='right')
    ax.set(ylim=(-20,150),ylabel='Severe exposure (days per year)')
    ax.set_title('c   Severe annual exposure',loc='left',weight='bold',size=9)
    ax.axhline(0,color='.7',lw=.5)
    ax.grid(axis='y',alpha=.15)
    save(fig,'Figure1')

    # Preserve the original 740 pt canvas above a new 23 pt legend strip.
    width,height,shift = 512.4,740,23
    fig = plt.figure(figsize=(width/72,(height+shift)/72))

    def frame(x,y,w,h):
        return [x/width,(height+shift-y-h)/(height+shift),w/width,h/(height+shift)]

    def label(x,y,text,size=10):
        fig.text(x/width,1-y/(height+shift),text,size=size,weight='bold' if size==10 else 'normal')

    label(6,13,'a   Study regions')
    label(202,13,'b   Regional severe exposure')
    label(6,299,'c   Seasonal temperatures during moving-baseline MHWs')
    label(8,241,'North polar stereographic; 50–90°N',7.5)
    axm = fig.add_axes(frame(8,52,167,167),projection=ccrs.NorthPolarStereo(central_longitude=0))
    axm.set_extent([-180,180,50,90],crs=ccrs.PlateCarree())
    theta=np.linspace(0,2*np.pi,400)
    axm.set_boundary(MplPath(np.column_stack([.5+.5*np.cos(theta),.5+.5*np.sin(theta)])),transform=axm.transAxes)
    axm.add_geometries(land,ccrs.PlateCarree(),facecolor='#dddddd',edgecolor='#666666',linewidth=.35)
    axm.gridlines(crs=ccrs.PlateCarree(),xlocs=np.arange(-180,181,60),ylocs=np.arange(50,91,10),
                 color='.7',linewidth=.4,linestyle=':')
    for number,index in enumerate(REGION_ORDER,1):
        w,e,s,n=boxes[index]; geom=box(w,s,e,n).difference(land_union)
        axm.add_geometries([geom],ccrs.PlateCarree(),facecolor='#64CBB3',edgecolor='#087F66',linewidth=.65,alpha=.75)
        # Number coordinates refer to geographic box centers, never data coordinates.
        lon,lat=(w+e)/2,(s+n)/2
        axm.text(lon,lat,str(number),transform=ccrs.PlateCarree(),fontsize=10.5,weight='bold',ha='center',va='center',color='black',zorder=10)
    ax = fig.add_axes(frame(305,30,202,205))
    rows = [table[i] for i in REGION_ORDER]
    for k,(lo,hi) in enumerate(REGIONAL_PERIODS):
        prefix = f'{lo}-{hi}_'
        mean,low,high = [np.array([row[prefix+field] for row in rows])
                         for field in ('mean','ci_low','ci_high')]
        ax.errorbar(mean,np.arange(8)+np.linspace(-.27,.27,5)[k],xerr=[mean-low,high-mean],
                    fmt='o',color=period_colors[k],ms=3,capsize=1.8,lw=.8)
    ax.set_yticks(range(8),[f"{i+1}. {r['region']}" for i,r in enumerate(rows)],fontsize=7.5)
    ax.set(ylim=(7.6,-.6),xlim=(-.35,16.2),xticks=[0,4,8,12,16],
           xlabel='Severe exposure during spawning months\n(days per year; moving baseline)')
    ax.grid(axis='x',alpha=.18)
    axes = np.array([[fig.add_axes(frame(42+160*j,337+129*i,139,94))
                      for j in range(3)] for i in range(3)])
    for panel,(ax,title) in enumerate(zip(axes.flat,titles)):
        ax.axhspan(THRESHOLDS[0],THRESHOLDS[1],color=CLASS_COLORS[1],alpha=.18)
        for start in THRESHOLDS:
            ax.axhline(start,color='.6',lw=.5,ls='--',zorder=0)
        for p,(start,end) in enumerate(REGIONAL_PERIODS):
            ax.plot(np.arange(12),curves[p,panel,MONTH_ORDER],color=period_colors[p],marker='o',ms=2,
                    label=f'{start}–{end}')
        if panel>0:
            region_index=REGION_ORDER[panel-1]
            for month in SPAWNING_MONTHS[region_index]:
                x=list(MONTH_ORDER+1).index(month)
                ax.axvspan(x-.46,x+.46,ymin=0,ymax=.035,color='#087F66')
        ax.set(title=title,xlim=(-.5,11.5));ax.grid(axis='y',color='.9',lw=.4)
        ax.set_xticks(np.arange(12)[::2],month_labels[::2]);ax.tick_params(axis='x',rotation=35)
        if panel%3==0:ax.set_ylabel('SST during MHWs (°C)')
        if panel>=6:ax.set_xlabel('Month (August–July)')
    low = min(ax.get_ylim()[0] for ax in axes.flat)
    high = max(ax.get_ylim()[1] for ax in axes.flat)
    for index,ax in enumerate(axes.flat):
        ax.set_ylim(low,high)
        ax.tick_params(labelbottom=index>=6,labelleft=index%3==0)
    fig.legend(handles=[Line2D([0],[0],color=c,label=p[0]) for c,p in zip(period_colors,MAIN_PERIODS)],
               loc='lower center',bbox_to_anchor=(.5,shift/(height+shift)),ncol=5,frameon=False,fontsize=6.8)
    for x,color,title in [(142,'#087f66','Spawning season'),(280,'#e6f1fd','Optimum category')]:
        fig.add_artist(Rectangle((x/width,9/(height+shift)),15/width,7/(height+shift),
                                 transform=fig.transFigure,color=color,lw=0))
        fig.text((x+20)/width,10/(height+shift),title,size=8)
    save(fig,'Figure2')
    for name in ('Figure1','Figure2','FigureS1','FigureS2','FigureS3'):
        pdf = out/f'{name}.pdf'
        text = subprocess.check_output(['pdftotext',str(pdf),'-']).decode()
        if name=='Figure1' and text.count('Thermal-exposure categories')!=1:
            raise ValueError('shared category legend')
        if name=='Figure2' and not all(t in text for t in ('Spawning season','Optimum category')):
            raise ValueError('seasonal keys')
        subprocess.run(['pdftoppm','-singlefile','-scale-to','650','-png',str(pdf),str(out/(name+'-preview'))],check=True)
        print('Rendered',name,pdf.stat().st_size,'bytes')
