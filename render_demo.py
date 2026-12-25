import sys,time,csv,numpy as np
from PIL import Image,ImageDraw,ImageFont
import core
n=sys.argv[1]; t=time.time(); c=core.CASES[n]; sc=core.build(n); print(n,'built %.0fs'%(time.time()-t),sc['stats'],flush=True)
R=[core.renderer(sc,0),core.renderer(sc,1)]; F=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',19)
views=[(0,0,'0°'),(30,0,'30° up'),(30,90,"30° to patient's left"),(30,180,'30° down'),(30,270,"30° to patient's right")]
S=330; dep=[c['depths'][-1]] if len(sys.argv)<3 else c['depths']; rows=[]
W=csv.writer(open(core.H+'/images/%s_ahead.csv'%n,'w')); W.writerow('approach,depth_mm,lens,structure,nearest_mm,degrees_off_view_centre,bone_on_line_mm,percent_of_view'.split(','))
for dp in dep:
    I=Image.new('RGB',(S*5,S*2+30),(15,15,18)); d=ImageDraw.Draw(I)
    for k,(a,r,l) in enumerate(views):
        tip,v,u=core.scope(c,dp,a,r)
        for j,q in enumerate(core.shoot(R,tip,v,u,S)): I.paste(Image.fromarray(q),(k*S,30+j*S))
        d.text((k*S+8,4),'%s   %g mm in'%(l,dp),fill=(255,230,120),font=F)
        for h in core.ahead(sc,tip,v): W.writerow([n,dp,l,h[0]]+['%.1f'%q for q in h[1:]])
    rows.append(np.array(I))
Image.fromarray(np.vstack(rows)).save(core.H+'/images/%s.png'%n); print(n,'total %.0fs'%(time.time()-t))
