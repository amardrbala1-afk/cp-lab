"""Regenerate the geographic vector data using basemap + basemap-data (LGPL)."""
from mpl_toolkits.basemap import Basemap
import json
from pathlib import Path
m=Basemap(projection='cyl',llcrnrlon=-80,urcrnrlon=80,llcrnrlat=0,urcrnrlat=85,resolution='i')
obj={k:[[[round(float(x),3),round(float(y),3)] for x,y in s] for s in ss if len(s)>1] for k,ss in [('coast',m.coastsegs),('countries',m.drawcountries().get_segments())]}
Path('data/boundaries.json').write_text(json.dumps(obj,separators=(',',':')))
