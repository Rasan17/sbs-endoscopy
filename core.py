"""Virtual endoscope: geometry, scene building, 'what lies ahead' measurement, off-screen rendering."""
import os,sys,time,numpy as np,vtk,SimpleITK as sitk
from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
from cases import CASES
H=os.path.dirname(os.path.abspath(__file__)); FOV=80.
unit=lambda v:np.asarray(v,float)/np.linalg.norm(v)

def scope(case,depth,lens=0.,roll=0.):
    """tip, view direction, picture-up. roll 0 = lens looks up; 90 = patient's left; 180 = down; 270 = right."""
    e,t=np.array(case['entry'],float),np.array(case['target'],float); s=unit(t-e)
    up=unit(np.array(case['up'],float)-s*np.dot(case['up'],s)); left=np.array([1.,0,0]); left=unit(left-s*(left@s)-up*(left@up))
    a,r=np.radians([lens,roll]); side=np.cos(r)*up+np.sin(r)*left
    d=np.cos(a)*s+np.sin(a)*side
    u=unit(up-d*(up@d)); return e+s*depth,d,u

def img(a,ref):
    v=vtk.vtkImageData(); v.SetDimensions(*ref.GetSize()); v.SetSpacing(ref.GetSpacing()); v.SetOrigin(ref.GetOrigin())
    v.GetPointData().SetScalars(numpy_to_vtk(a.astype('f4').ravel(),deep=True)); return v
def surf(a,ref,level,smooth=15,keep=0):
    c=vtk.vtkFlyingEdges3D(); c.SetInputData(img(a,ref)); c.SetValue(0,level); c.ComputeNormalsOff(); p=c
    if keep:
        k=vtk.vtkPolyDataConnectivityFilter(); k.SetInputConnection(p.GetOutputPort()); k.SetExtractionModeToLargestRegion(); p=k
    w=vtk.vtkWindowedSincPolyDataFilter(); w.SetInputConnection(p.GetOutputPort()); w.SetNumberOfIterations(smooth); w.SetPassBand(.1); w.NonManifoldSmoothingOn(); w.NormalizeCoordinatesOn()
    n=vtk.vtkPolyDataNormals(); n.SetInputConnection(w.GetOutputPort()); n.SplittingOff(); n.Update(); return n.GetOutput()
def tube(p,r):
    pts=vtk.vtkPoints(); [pts.InsertNextPoint(*q) for q in p]
    s=vtk.vtkParametricSpline(); s.SetPoints(pts); f=vtk.vtkParametricFunctionSource(); f.SetParametricFunction(s); f.SetUResolution(120)
    t=vtk.vtkTubeFilter(); t.SetInputConnection(f.GetOutputPort()); t.SetRadius(r); t.SetNumberOfSides(20); t.CappingOn(); t.Update(); return t.GetOutput()
def ball(at,r):
    s=vtk.vtkSphereSource(); s.SetThetaResolution(40); s.SetPhiResolution(40); s.SetRadius(1)
    T=vtk.vtkTransform(); T.Translate(*at); T.Scale(*r); f=vtk.vtkTransformPolyDataFilter(); f.SetTransform(T); f.SetInputConnection(s.GetOutputPort()); f.Update(); return f.GetOutput()

def build(name):
    c=CASES[name]; ct=sitk.ReadImage(H+'/data/'+c['ct']); mr=sitk.ReadImage(H+'/data/'+c['mr'])
    for q in(ct,mr): assert np.allclose(q.GetDirection(),np.eye(3).ravel(),atol=1e-4),'tilted scan: run straighten.py first'
    # nearest-axis crop around the corridor keeps meshes small
    P=np.array([c['entry'],c['target']]); lo=P.min(0)-[45,15,42]; hi=P.max(0)+[45,60,42]
    i0=np.maximum(np.floor((lo-ct.GetOrigin())/ct.GetSpacing()),0).astype(int); i1=np.minimum(np.ceil((hi-ct.GetOrigin())/ct.GetSpacing()),ct.GetSize()).astype(int)
    ct=sitk.RegionOfInterest(ct,[int(v) for v in i1-i0],[int(v) for v in i0]); mr=sitk.Resample(mr,ct,sitk.Transform(),sitk.sitkLinear,0)
    ctS=sitk.DiscreteGaussian(sitk.Cast(ct,sitk.sitkFloat32),.35 if 'head' in c['ct'] else .8)
    A=sitk.GetArrayFromImage(ctS); M=sitk.GetArrayFromImage(sitk.DiscreteGaussian(sitk.Cast(mr,sitk.sitkFloat32),.4))
    o,sp=np.array(ct.GetOrigin()),np.array(ct.GetSpacing()); z,y,x=np.meshgrid(*[o[k]+sp[k]*np.arange(ct.GetSize()[k]) for k in(2,1,0)],indexing='ij')
    # open the straight corridor (represents surgical exposure, retraction)
    e,t=map(lambda k:np.array(c[k],float),('entry','target')); L=np.linalg.norm(t-e); s=(t-e)/L
    dx,dy,dz=x-e[0],y-e[1],z-e[2]; al=dx*s[0]+dy*s[1]+dz*s[2]; rad=np.sqrt(np.maximum(dx*dx+dy*dy+dz*dz-al*al,0))
    stop=L-c['open_to']; sdf=np.maximum(rad-c['radius'],al-stop)      # mm outside the opened corridor
    carve=np.clip(c['air']+sdf*500,-1000,3000); O=np.minimum(A,carve)
    if not c['bone_too']: O=np.where(A>=250,A,O)
    out={}
    wall=surf(O,ct,c['air'],12); pr=vtk.vtkProbeFilter(); pr.SetInputData(wall)
    B=sitk.GetArrayFromImage(sitk.GrayscaleDilate(ctS,[1,1,1])); pr.SetSourceData(img(B,ct)); pr.Update()
    nn=vtk.vtkPolyDataNormals(); nn.SetInputConnection(pr.GetOutputPort()); nn.SplittingOff(); nn.ConsistencyOff(); nn.Update(); out['_wall']=nn.GetOutput()
    out['_bone']=surf(A,ct,250,12)
    st={}
    for n,q in c['tubes'].items(): st[n]=(tube(q['p'],q['r']),q['c'])
    for n,q in c['blobs'].items(): st[n]=(ball(q['at'],q['r']),q['c'])
    # brain / cord from MRI inside the skull or canal
    def grow(mask,seeds,opening):
        m=sitk.GetImageFromArray(mask.astype('u1')); m.CopyInformation(ct)
        m=sitk.BinaryErode(m,[opening]*3); g=sitk.ConnectedThreshold(m,[m.TransformPhysicalPointToIndex(q) for q in seeds],1,1)
        return sitk.GetArrayFromImage(sitk.BinaryDilate(g,[opening]*3))>0
    if 'head' in c['ct']:
        # seal foramina and thin roofs: keep only what a 4.5 mm ball can reach from the brainstem
        im=sitk.GetImageFromArray(((A<130)&(A>-100)).astype('u1')); im.CopyInformation(ct)
        far=sitk.SignedMaurerDistanceMap(im,insideIsPositive=True,squaredDistance=False,useImageSpacing=True)
        core_=sitk.ConnectedThreshold(sitk.Cast(far>4.5,sitk.sitkUInt8),[ct.TransformPhysicalPointToIndex((-8.,0.,-10.))],1,1)
        d2=sitk.SignedMaurerDistanceMap(core_,insideIsPositive=False,squaredDistance=False,useImageSpacing=True)
        icv=(sitk.GetArrayFromImage(d2)<4.5)&(sitk.GetArrayFromImage(im)>0)
        csf=np.percentile(M[icv],50)*1.45; br=icv&(M<csf)&(M>np.percentile(M[icv],50)*.45)
        mid=-7.5; stem=br&(abs(x-mid)<19)&(y>-22)&(y<14)&(z<2)
        temp=br&(abs(x-mid)>14)&(y<-12)&(z<4)
        fr=br&(y<-44)&(z>-10)&~temp
        for n,m,col in(('Brainstem',stem,(.75,.6,.8)),('Temporal lobe',temp,(.9,.7,.65)),('Frontal lobe',fr,(.85,.75,.6))):
            if m.sum()>500: st[n]=(surf(m*1.,ct,.5,25,0 if n=='Temporal lobe' else 1),col)
    else:
        # oral MRI: cord 115-150, CSF 40-85 (measured on this scan)
        k=sitk.GetImageFromArray(((M>97)&(M<185)&(abs(x)<10)&(y>-6)&(y<12)&(z<36)).astype('u1')); k.CopyInformation(ct)
        k=sitk.RelabelComponent(sitk.ConnectedComponent(sitk.BinaryErode(k,[1]*3)),sortByObjectSize=True)
        g=sitk.GetArrayFromImage(sitk.BinaryDilate(sitk.Cast(k==1,sitk.sitkUInt8),[1]*3))
        st['Cord and medulla']=(surf(g*1.,ct,.5,25,1),(.75,.6,.8))
    out['_struct']=st; out['ct']=ct; out['A']=O; out['raw']=A; out['stats']={n:p.GetNumberOfPoints() for n,(p,_) in st.items()}; return out

def ahead(sc,tip,d,half=FOV/2,n=1500):
    """Cone of rays from the lens: which structures lie in the field of view, first distance, bone crossed."""
    u=unit(np.cross(d,[0.3,.9,.1])); v=np.cross(d,u); k=np.arange(n)+.5
    ca=1-k/n*(1-np.cos(np.radians(half))); ph=k*np.pi*(1+5**.5); sa=np.sqrt(1-ca**2)
    R=ca[:,None]*d+(sa*np.cos(ph))[:,None]*u+(sa*np.sin(ph))[:,None]*v
    ct=sc['ct']; o,sp=np.array(ct.GetOrigin()),np.array(ct.GetSpacing()); res=[]
    for name,(poly,_) in sc['_struct'].items():
        T=sc.setdefault('_loc',{}).get(name)
        if T is None: T=vtk.vtkStaticCellLocator(); T.SetDataSet(poly); T.BuildLocator(); sc['_loc'][name]=T
        best=None; hits=0; tt=vtk.mutable(0.); q=[0.]*3; pc=[0.]*3; sub=vtk.mutable(0); cid=vtk.mutable(0)
        for r in R:
            if T.IntersectWithLine(tip,tip+r*80,1e-4,tt,q,pc,sub,cid):
                hits+=1; g=tt.get()*80
                if best is None or g<best[0]: best=(g,r.copy())
        if best:
            m=tip+best[1]*np.arange(0,best[0],.3)[:,None]; ii=np.round((m-o)/sp).astype(int); ok=((ii>=0)&(ii<ct.GetSize())).all(1); ii=ii[ok]
            bone=.3*(sc['raw'][ii[:,2],ii[:,1],ii[:,0]]>250).sum()
            res.append((name,best[0],np.degrees(np.arccos(np.clip(best[1]@d,-1,1))),bone,100*hits/n))
    return sorted(res,key=lambda q:q[1])

def actor(p,c,op=1.,wall=False):
    m=vtk.vtkPolyDataMapper(); m.SetInputData(p); a=vtk.vtkActor(); a.SetMapper(m); q=a.GetProperty()
    if wall:
        f=vtk.vtkColorTransferFunction(); f.AddRGBPoint(150,.80,.36,.33); f.AddRGBPoint(420,.93,.85,.70); m.SetLookupTable(f); m.UseLookupTableScalarRangeOn(); m.SetScalarRange(-1000,2000)
    else: m.ScalarVisibilityOff(); q.SetColor(*c)
    q.SetOpacity(op); q.SetSpecular(.35); q.SetSpecularPower(25); q.SetAmbient(.12); return a
def renderer(sc,see):
    r=vtk.vtkRenderer(); r.SetBackground(0,0,0) if not see else r.SetBackground(.05,.07,.11)
    if see:
        a=actor(sc['_bone'],(.93,.88,.75),.22); r.AddActor(a)
        for n,(p,c) in sc['_struct'].items(): r.AddActor(actor(p,c,.15 if 'globe' in n else .3 if 'CSF' in n else .45 if 'lobe' in n else 1))
        r.SetUseDepthPeeling(1); r.SetMaximumNumberOfPeels(12); r.SetOcclusionRatio(0.02)
    else: r.AddActor(actor(sc['_wall'],None,1,True))
    r.RemoveAllLights(); l=vtk.vtkLight(); l.SetLightTypeToHeadlight(); l.SetIntensity(1.); r.AddLight(l); return r
def aim(r,tip,d,u):
    c=r.GetActiveCamera(); c.SetPosition(*tip); c.SetFocalPoint(*(tip+d*10)); c.SetViewUp(*u); c.SetViewAngle(FOV); c.SetClippingRange(.4,160)
def shoot(rens,tip,d,u,size=420):
    out=[]
    for r in rens:
        aim(r,tip,d,u); w=vtk.vtkRenderWindow(); w.SetOffScreenRendering(1); w.SetAlphaBitPlanes(1); w.SetMultiSamples(0); w.SetSize(size,size); w.AddRenderer(r); w.Render()
        f=vtk.vtkWindowToImageFilter(); f.SetInput(w); f.ReadFrontBufferOff(); f.Update(); a=vtk_to_numpy(f.GetOutput().GetPointData().GetScalars()).reshape(size,size,-1)[::-1,:,:3].copy()
        yy,xx=np.mgrid[:size,:size]-size/2+.5; a[(yy**2+xx**2)>(size/2-3)**2]=0; out.append(a); w.RemoveRenderer(r); w.Finalize()
    return out
