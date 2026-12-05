import numpy as np, pickle
from PIL import Image
from scipy import ndimage
from digi import fit_affine, components
g = np.array(Image.open("hi-14.png").convert("L")); img=g<128
# fig 9 calibration
bot9=lambda c:-5.68134e-3*c+1189.374; left9=lambda r:7.96937e-3*r+638.809
pix=[];dat=[]
for x,c in [(0,650.5),(5,872.0),(10,1092.5),(15,1313.5),(20,1537.5),(25,1762.0)]:
    pix.append((c,bot9(c))); dat.append((x,0))
for v,r in [(3,320.5),(2.5,464.0),(2,608.0),(1.5,754.0),(1,899.0),(0.5,1044.5),(0,1189.0)]:
    pix.append((left9(r),r)); dat.append((0,v))
f9=fit_affine(pix,dat); print("fig9 res",f9[2])
bot10=lambda c:-6.64409e-3*c+2627.03; left10=lambda r:7.37491e-3*r+645.928
pix=[];dat=[]
for i in range(0,11):
    c=667+111.7*i
    pix.append((c,bot10(c))); dat.append((i,0.5))
for k,r in enumerate([1729.0,1817.5,1906.0,1995.5,2085.5,2176.0,2265.5,2355.5,2445.5,2535.5,2624.5]):
    pix.append((left10(r),r)); dat.append((0,1.5-0.1*k))
f10=fit_affine(pix,dat); print("fig10 res",f10[2])
pickle.dump({"f9":f9[:0],},open("/dev/null","wb"))
yy,xx=np.mgrid[-18:19,-18:19]; rr=np.hypot(yy,xx)
def ringscore(r_in, r_out, region, filled=False):
    c0,r0,c1,r1=region
    sub=img[r0:r1,c0:c1].astype(float)
    ring=((rr>=r_in)&(rr<=r_out)).astype(float); ring/=ring.sum()
    inner=(rr<r_in-2.5).astype(float); inner/=inner.sum()
    if filled:
        disk=(rr<=r_out).astype(float); disk/=disk.sum()
        s=ndimage.correlate(sub,disk)
    else:
        s=ndimage.correlate(sub,ring)-ndimage.correlate(sub,inner)
    return s
def peaks(s, region, thr, mind=18):
    c0,r0,_,_=region
    mx=ndimage.maximum_filter(s,size=mind)
    pk=np.argwhere((s==mx)&(s>=thr))
    return [(c0+p[1],r0+p[0],round(float(s[p[0],p[1]]),2)) for p in pk]
