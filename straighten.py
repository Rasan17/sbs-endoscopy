"""Resample a CT and its aligned MRI on to a straight (untilted) 0.6 mm LPS grid. core.build() refuses tilted grids."""
import sys,numpy as np,SimpleITK as s
def straight(im,fill,ref=None):
    if ref is None:
        n=im.GetSize(); C=np.array([im.TransformIndexToPhysicalPoint([int(a*(k-1)) for a,k in zip(q,n)]) for q in np.ndindex(2,2,2)]); lo,hi=C.min(0),C.max(0)
        ref=s.Image([int(v) for v in np.ceil((hi-lo)/.6)],s.sitkInt16); ref.SetOrigin(lo.tolist()); ref.SetSpacing([.6]*3)
    return s.Resample(im,ref,s.Transform(),s.sitkLinear,fill,s.sitkInt16)
if __name__=='__main__':
    ct,mr=s.ReadImage(sys.argv[1]),s.ReadImage(sys.argv[2]); print(sys.argv[1],'tilt matrix',np.round(ct.GetDirection(),3).tolist())
    c=straight(ct,-1000); s.WriteImage(c,sys.argv[3]); s.WriteImage(straight(mr,0,c),sys.argv[4])
