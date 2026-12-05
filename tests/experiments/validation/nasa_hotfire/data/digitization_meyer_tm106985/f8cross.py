import numpy as np, pickle
from PIL import Image
from digi import fit_affine
g = np.array(Image.open("hi-13.png").convert("L")); img=g<128
pix,dat=pickle.load(open("cal8.pkl","rb")); fwd,inv,res=fit_affine(pix,dat)
def lrow(c):
    x = inv([[c,0]])[0][0]; T = 597 + (708-597)*x/25.4
    return fwd([[x,T]])[0][1]
cols=[];rows=[]
for c in range(700,1785,3):
    r0=int(lrow(c)); band=img[r0-25:r0+25,c]
    idx=np.where(band)[0]
    if 3<=len(idx)<=9 and np.ptp(idx)<=9:
        cols.append(c); rows.append(r0-25+idx.mean())
a=np.polyfit(cols,rows,1); print("line px fit", a, "n", len(cols))
xy=inv(np.c_[[700,1780],np.polyval(a,[700,1780])])
sl=(xy[1,1]-xy[0,1])/(xy[1,0]-xy[0,0]); ic=xy[0,1]-sl*xy[0,0]; print("Tline(x) = %.3f + %.4f x"%(ic,sl))
for xg in [0.8,5.7,10.9,13.7,16.5,19.4,22.2,24.2,11.5]:
    T=ic+sl*xg; c,r=fwd([[xg,T]])[0]; c=int(c); r=int(r)
    w=img[r-22:r+22,c-22:c+22].copy()
    for j in range(w.shape[1]):
        lr=np.polyval(a,c-22+j)-(r-22)
        lo=int(max(0,lr-4)); hi=int(min(44,lr+5)); w[lo:hi,j]=False
    yy,xx=np.nonzero(w)
    cc=c-22+xx.mean(); rr=r-22+yy.mean()
    d=inv([[cc,rr]])[0]
    print(f"guess x={xg}: centroid x={d[0]:.2f} T={d[1]:.1f}  npix={len(xx)} lineT={ic+sl*d[0]:.1f}")
