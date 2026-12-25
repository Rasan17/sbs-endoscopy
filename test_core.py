"""Checks: lens angles, left/right, distance measurement against known answers."""
import numpy as np,vtk,SimpleITK as sitk,core
for n,c in core.CASES.items():
    s=core.unit(np.array(c['target'],float)-c['entry'])
    for a in(0,30,45,70):
        for r in range(0,360,15):
            t,d,u=core.scope(c,50,a,r); assert abs(np.degrees(np.arccos(np.clip(d@s,-1,1)))-a)<1e-4 and abs(np.linalg.norm(d)-1)<1e-9 and abs(u@d)<1e-9
            assert abs(np.linalg.norm(t-c['entry'])-50)<1e-9
    f=lambda r:core.scope(c,50,30,r)[1]-core.scope(c,50,0)[1]
    assert f(0)[2]>0 and f(180)[2]<0 and f(90)[0]>0 and f(270)[0]<0,n
    d,u=core.scope(c,50)[1:]; assert np.cross(d,u)[0]>0   # patient's left is on the picture's right
print('PASS lens angle, depth, left/right, up/down')
g=sitk.Image([80,80,80],sitk.sitkInt16); g.SetOrigin((-40,-10,-40)); raw=np.zeros((80,80,80)); raw[:,20:24,:]=1000   # 4 mm bone plate
sc={'_struct':{'ball':(core.ball((0,40,0),(5,5,5)),None),'behind':(core.ball((0,-40,0),(5,5,5)),None)},'ct':g,'raw':raw}
r=core.ahead(sc,np.zeros(3),np.array([0,1.,0])); print(r); assert len(r)==1 and abs(r[0][1]-35)<.2 and abs(r[0][3]-4)<1.1
print('PASS distance (35 mm), bone thickness (4 mm), nothing behind the lens reported')

# positions in the built scene must match positions read independently from the scan in patient space
from vtk.util.numpy_support import vtk_to_numpy
for n,box in(('transoral',((-9,9),(-20,-4),(8,12))),('endonasal',((-20,5),(-35,-24),(-10,-7)))):
    sc=core.build(n); im=sitk.ReadImage('data/'+core.CASES[n]['ct']); 
    pts=vtk_to_numpy(sc['_bone'].GetPoints().GetData()); k=np.all([(pts[:,i]>box[i][0])&(pts[:,i]<box[i][1]) for i in range(3)],0); mesh=pts[k].mean(0)
    G=[np.arange(a,b,.6) for a,b in box]; V=np.array([(x,y,z) for x in G[0] for y in G[1] for z in G[2] if im[im.TransformPhysicalPointToIndex((float(x),float(y),float(z)))]>250]).mean(0)
    print(n,'bone centre: mesh',mesh.round(1),'scan',V.round(1)); assert abs(mesh-V).max()<1.5
    if n=='transoral':
        c=vtk_to_numpy(sc['_struct']['Cord and medulla'][0].GetPoints().GetData()).mean(0); print('cord centre x %.1f, dens centre x %.1f'%(c[0],V[0])); assert abs(c[0]-V[0])<2.5
print('PASS anatomy sits where the scan says')

# anatomy: vessels and nerves must not run through solid bone or sinus air
from audit_anatomy import spl,samp
ct=sitk.ReadImage('data/head_ct.nii.gz'); T=core.CASES['endonasal']['tubes']
for n,q in T.items():
    h=samp(ct,spl(q['p'])); assert (h>400).mean()<.03 and (h<-300).mean()==0,(n,(h>400).mean(),(h<-300).mean())
print('PASS head vessel and nerve centre lines avoid solid bone and air')
def gap(a,b): return np.linalg.norm(spl(T[a]['p'])[:,None]-spl(T[b]['p'])[None],axis=2).min()-T[a]['r']-T[b]['r']
for x in('Right','Left'): g_=gap(x+' ICA',x+' optic nerve'); print(x,'carotid-optic surface gap %.1f mm'%g_); assert g_>-1
b=core.CASES['endonasal']['blobs']['Pituitary (flattened)']; print('gland centre HU',samp(ct,np.array([b['at']],float))); assert samp(ct,np.array([b['at']],float))[0]>-100
