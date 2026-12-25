"""python make_viewer.py            -> OPEN_ME_endoscope_view.html (all cases in cases.py, works offline)"""
import sys,base64,gzip,json,numpy as np,vtk,SimpleITK as sitk,core
from vtk.util.numpy_support import vtk_to_numpy
from concurrent.futures import ProcessPoolExecutor
g=lambda a:base64.b64encode(gzip.compress(a.tobytes(),6)).decode()
TITLE=dict(endonasal='Endonasal to sella',transorbital='Transorbital (right)',transoral='Transoral to C1 and dens')
def mesh(p,target,hu=False):
    t=vtk.vtkTriangleFilter(); t.SetInputData(p); t.Update(); p=t.GetOutput(); n=p.GetNumberOfPolys()
    if n>target: d=vtk.vtkQuadricDecimation(); d.SetInputData(p); d.SetTargetReduction(1-target/n); d.Update(); p=d.GetOutput()
    v=vtk_to_numpy(p.GetPoints().GetData()).astype('f4'); q=vtk_to_numpy(p.GetPolys().GetData()).reshape(-1,4)[:,1:].astype('u4'); return v,q
def one(n):
    c=core.CASES[n]; s=core.build(n); ct=s['ct']; A=s['raw']; o,sp=np.array(ct.GetOrigin()),ct.GetSpacing()[0]
    v,q=mesh(s['_wall'],160000); B=sitk.GetArrayFromImage(sitk.GrayscaleDilate(sitk.GetImageFromArray(A),[1,1,1])); k=np.round((v-o)/sp).astype(int).clip(0,np.array(ct.GetSize())-1)
    w=dict(p=g(v),i=g(q),h=g(((B[k[:,2],k[:,1],k[:,0]]-150)/270).clip(0,1).astype('f4')))
    v,q=mesh(s['_bone'],160000); b=dict(p=g(v),i=g(q)); st=[]
    for m,(p,col) in s['_struct'].items():
        v,q=mesh(p,30000); st.append(dict(name=m,c=col,soft=.3 if 'CSF' in m else .12 if 'globe' in m else .35 if 'lobe' in m else 0,m=dict(p=g(v),i=g(q))))
    L=np.linalg.norm(np.subtract(c['target'],c['entry']))
    return n,dict(title=TITLE.get(n,n),note=c['note'],entry=c['entry'],target=c['target'],max=int(L-3),start=c['depths'][-1],wall=w,bone=b if 0 else 0,st=st,vol=g(((A+300)/1500*255).clip(0,255).astype('u1')),dim=ct.GetSize(),o=o.tolist(),sp=sp,_b=b)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as ex: D=dict(ex.map(one,core.CASES))
    for d in D.values(): d['boneMesh']=d.pop('_b'); d['bone']=(250+300)/1500*255
    h=open(core.H+'/viewer.html').read().replace('mesh(r.bone)','mesh(r.boneMesh)').replace('/*DATA*/',json.dumps(D)); open(core.H+'/OPEN_ME_endoscope_view.html','w').write(h); print('%.1f MB'%(len(h)/1e6))
