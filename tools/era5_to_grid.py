"""Convert user-supplied ERA5 CDS *monthly averaged* NetCDF into one CP Lab field/month.
Install numpy pandas xarray netCDF4. Input units must be original ERA5 units.
"""
import argparse, calendar, json
from pathlib import Path
import numpy as np
import xarray as xr
import pandas as pd
FIELDS={'z500':('z','geopotential','m'),'t850':('t','temperature','°C'),'t2m':('t2m','2m_temperature','°C'),'mslp':('msl','mean_sea_level_pressure','hPa'),'rain':('tp','total_precipitation','mm')}
p=argparse.ArgumentParser(description=__doc__);p.add_argument('file');p.add_argument('field',choices=FIELDS);p.add_argument('month',type=int,choices=range(1,13));p.add_argument('--out',required=True);p.add_argument('--precip-kind',choices=['daily-mean-m','monthly-total-m','monthly-total-mm']);a=p.parse_args()
with xr.open_dataset(a.file) as ds:
    names=FIELDS[a.field];v=next((x for x in names[:2] if x in ds.data_vars),None)
    if not v:raise SystemExit('Variable missing: '+str(names[:2]))
    x=ds[v];x=x.rename({k:n for k,n in [('valid_time','time'),('latitude','lat'),('longitude','lon'),('pressure_level','level')] if k in x.dims})
    if 'level' in x.dims:
        if a.field not in ('z500','t850'):raise SystemExit('Unexpected pressure level')
        x=x.sel(level=500 if a.field=='z500' else 850)
    if set(x.dims)!={'time','lat','lon'}:raise SystemExit('Resolve extra dimensions first: '+str(x.dims))
    # Units are checked, not guessed. CDS ERA5 geopotential, temperature and pressure.
    u=str(x.attrs.get('units','')).lower().replace(' ','')
    if a.field=='z500':
        if u not in ('m**2s**-2','m2s-2','m^2s^-2','m2/s2'):raise SystemExit('Expected geopotential m2 s-2, got '+u)
        x=x/9.80665
    elif a.field in ('t850','t2m'):
        if u not in ('k','kelvin'):raise SystemExit('Expected K, got '+u)
        x=x-273.15
    elif a.field=='mslp':
        if u not in ('pa','pascal','pascals'):raise SystemExit('Expected Pa, got '+u)
        x=x/100
    elif not a.precip_kind:raise SystemExit('Set --precip-kind based on original precipitation metadata')
    x=x.assign_coords(lon=((x.lon+180)%360)-180).sortby('lon').sortby('lat').sel(lon=slice(-80,80),lat=slice(0,83)).transpose('time','lat','lon')
    if len(x.lat)<2 or len(x.lon)<2 or len(x.lat)*len(x.lon)>2000000:raise SystemExit('Invalid/oversized domain')
    if np.any(np.diff(x.lat.values)<=0) or np.any(np.diff(x.lon.values)<=0):raise SystemExit('Duplicate grid coordinates')
    values={}
    for i,t in enumerate(pd.to_datetime(x.time.values)):
        if t.month!=a.month:continue
        if str(t.year) in values:raise SystemExit('Duplicate year/month: input must be monthly, not daily/hourly')
        z=x.isel(time=i).values.astype(float)
        if a.field=='rain':
            if a.precip_kind=='daily-mean-m':z*=1000*calendar.monthrange(t.year,t.month)[1]
            elif a.precip_kind=='monthly-total-m':z*=1000
        values[str(t.year)]=[round(float(v),3) if np.isfinite(v) else None for v in z.ravel()]
    if not values:raise SystemExit('No selected month in data')
    obj=dict(schema=1,model='custom',source='ERA5 / user-supplied CDS monthly NetCDF: '+Path(a.file).name,field=a.field,month=a.month,unit=names[2],lat=x.lat.values.tolist(),lon=x.lon.values.tolist(),values=values)
Path(a.out).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False));print('Saved',a.out,len(values),'years',len(obj['lat']),'×',len(obj['lon']))
