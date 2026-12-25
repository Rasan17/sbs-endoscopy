"""Lowest-bone route between two points on CT: used for the optic canals and petrous carotid canals."""
import heapq,itertools,numpy as np,SimpleITK as s
def canal(ct,a,b,sig=.5,pad=7):
    g=s.SmoothingRecursiveGaussian(s.Cast(ct,s.sitkFloat32),sig);a,b=np.array(a,float),np.array(b,float);lo=np.minimum(a,b)-pad;n=np.ceil((np.maximum(a,b)+pad-lo)/.6).astype(int)+1
    r=s.Resample(g,[int(v) for v in n],s.Transform(),s.sitkLinear,lo.tolist(),[.6]*3);V=s.GetArrayFromImage(r).transpose(2,1,0)
    C=1+np.clip((V-120)/60,0,40)**1.5+np.where(V<-60,40,0);S=tuple(np.round((a-lo)/.6).astype(int));E=tuple(np.round((b-lo)/.6).astype(int))
    D=np.full(V.shape,np.inf);D[S]=0;Q=[(0,S)];F={};N=[(d,np.linalg.norm(d)) for d in itertools.product((-1,0,1),repeat=3) if any(d)]
    while Q:
        c,p=heapq.heappop(Q)
        if p==E:break
        if c>D[p]:continue
        for d,l in N:
            q=(p[0]+d[0],p[1]+d[1],p[2]+d[2])
            if all(0<=q[k]<V.shape[k] for k in range(3)):
                e=c+l*C[q]
                if e<D[q]:D[q]=e;F[q]=p;heapq.heappush(Q,(e,q))
    P=[E]
    while P[-1]!=S:P.append(F[P[-1]])
    P=np.array(P[::-1])*.6+lo;k=np.exp(-.5*(np.arange(-4,5)/2.)**2);k/=k.sum();X=np.vstack([[P[0]]*4,P,[P[-1]]*4]);P=np.c_[[np.convolve(X[:,j],k,'valid') for j in range(3)]].T;P[0],P[-1]=a,b
    h=[V[tuple(np.round((p-lo)/.6).astype(int))] for p in P];i=np.unique(np.r_[np.arange(0,len(P)-3,7),len(P)-1]);return P[i].round(1).tolist(),float(np.max(h)),float(np.mean(np.array(h)>300))
if __name__=='__main__':
    ct=s.ReadImage('data/head_ct.nii.gz')
    for n,a,b in(('R petrous',(-38.5,-14.3,-37),(-19.5,-25.6,-23.5)),('L petrous',(20.2,-14,-36),(6.2,-25.4,-23.5)),('R optic',(-28,-61,-11),(-18,-42,-8)),('L optic',(13.5,-61,-11),(3.5,-42,-8))):
        p,m,f=canal(ct,a,b);print(n,'max HU on centre line %.0f, share over 300 HU %.0f%%'%(m,f*100));print('  ',p)
