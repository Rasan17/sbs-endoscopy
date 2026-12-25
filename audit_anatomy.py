"""Along each traced line: what tissue does the tube occupy on CT, and how far is the vessel centre on MRI?"""
import numpy as np,SimpleITK as s,vtk,core
def spl(p,step=.5):
    pts=vtk.vtkPoints();[pts.InsertNextPoint(*q) for q in p];f=vtk.vtkParametricSpline();f.SetPoints(pts);o=[];u=[0]*3;d=[0]*9
    for t in np.linspace(0,1,400): f.Evaluate([t,0,0],u,d);o.append(list(u))
    o=np.array(o);L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(o,axis=0),axis=1))];g=np.arange(0,L[-1],step);return np.c_[[np.interp(g,L,o[:,k]) for k in range(3)]].T
def samp(im,q):
    A=s.GetArrayViewFromImage(im);i=np.round((q-np.array(im.GetOrigin()))/im.GetSpacing()).astype(int);ok=((i>=0)&(i<im.GetSize())).all(-1);i=i.clip(0,np.array(im.GetSize())-1);v=A[i[...,2],i[...,1],i[...,0]].astype(float);v[~ok]=np.nan;return v
rng=np.random.default_rng(1);b=rng.normal(size=(200,3));b=b/np.linalg.norm(b,axis=1)[:,None]*rng.random((200,1))**(1/3)
for nm,c in((("HEAD",core.CASES["endonasal"]),("ORAL",core.CASES["transoral"])) if __name__=="__main__" else ()):
    ct,mr=[s.ReadImage('data/'+c[k]) for k in('ct','mr')];mr=s.DiscreteGaussian(s.Cast(mr,s.sitkFloat32),.3)
    for n,q in c['tubes'].items():
        p=spl(q['p']);H=samp(ct,p[:,None]+b*q['r']);air=np.nanmean(H<-300,1);bone=np.nanmean(H>300,1)
        g=np.arange(-4,4.1,.5);X,Y=np.meshgrid(g,g);off=np.c_[X.ravel(),Y.ravel(),0*X.ravel()];m=np.hypot(X,Y).ravel()<=4;off=off[m]
        disk=np.array([(x,y,0) for x in(-1,0,1) for y in(-1,0,1)]);V=np.nanmean(samp(mr,p[:,None,None]+off[:,None]+disk),2)
        V=np.where(np.isnan(V),1e9,V)*(1 if nm=='HEAD' else -1);d=np.hypot(*off[V.argmin(1)][:,:2].T)
        bad=[f'({x[0]:.0f},{x[1]:.0f},{x[2]:.0f}) air{a*100:.0f}% bone{e*100:.0f}%' for x,a,e in list(zip(p,air,bone))[::4] if a>.15 or e>.35]
        print(f'{nm} {n}: air {air.mean()*100:.0f}% bone {bone.mean()*100:.0f}% | MRI darkest/brightest within 4 mm: median {np.median(d):.1f} mm off, 90th {np.percentile(d,90):.1f}',*(['   '+'; '.join(bad[:7])] if bad else []),sep='\n')
