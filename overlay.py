"""Draw the traced lines on MRI so they can be checked by eye."""
import sys,numpy as np,SimpleITK as s,core
from PIL import Image,ImageDraw
for nm,c,cx,cy,zs in(('head',core.CASES['endonasal'],-8,-35,(-40,-28,-22,-18,-14,-10,-4)),('oral',core.CASES['transoral'],0,-12,(-1,4,10,18,22,26,31))):
    m=s.ReadImage('data/'+c['mr']); A=s.GetArrayFromImage(m); hi=np.percentile(A[A>20],97); o=[]
    for z in zs:
        r=s.Resample(m,[270,270,1],s.Transform(),s.sitkLinear,[cx-37.5,cy-37.5,z],[75/270.]*2+[1.],[1,0,0,0,1,0,0,0,1],0)
        I=Image.fromarray(np.clip(s.GetArrayFromImage(r)[0]/hi*255,0,255).astype('u1')).convert('RGB'); d=ImageDraw.Draw(I)
        for n,q in c['tubes'].items():
            p=np.array(q['p'],float)
            for a,b in zip(p[:-1],p[1:]):
                for t in np.linspace(0,1,15):
                    w=a+t*(b-a)
                    if abs(w[2]-z)<.5:
                        x,y=(w[:2]-[cx-37.5,cy-37.5])*3.6; k=q['r']*3.6; d.ellipse((x-k,y-k,x+k,y+k),outline=tuple(int(255*v) for v in q['c']))
        d.text((4,4),'z=%g'%z,fill=(255,255,0)); o.append(np.array(I))
    Image.fromarray(np.hstack(o)).save('images/check_%s.png'%nm)
