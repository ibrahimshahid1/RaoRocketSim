import numpy as np, json, sys
from PIL import Image, ImageDraw
from scipy import ndimage

def fit_affine(pix, dat):
    """pix: N x 2 (col,row); dat: N x 2 (xd,yd). returns fwd(data->pix), inv(pix->data)."""
    pix = np.asarray(pix, float); dat = np.asarray(dat, float)
    A = np.c_[dat, np.ones(len(dat))]
    M, *_ = np.linalg.lstsq(A, pix, rcond=None)   # 3x2
    res = A @ M - pix
    Mi, *_ = np.linalg.lstsq(np.c_[pix, np.ones(len(pix))], dat, rcond=None)
    fwd = lambda d: np.c_[np.atleast_2d(d), np.ones(len(np.atleast_2d(d)))] @ M
    inv = lambda p: np.c_[np.atleast_2d(p), np.ones(len(np.atleast_2d(p)))] @ Mi
    return fwd, inv, np.abs(res).max()

def components(img, box, smin=30, smax=3000):
    c0, r0, c1, r1 = box
    sub = img[r0:r1, c0:c1]
    lab, n = ndimage.label(sub)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == i
        s = m.sum()
        if s < smin or s > smax: continue
        h = sl[0].stop - sl[0].start; w = sl[1].stop - sl[1].start
        cy = (sl[0].start + sl[0].stop - 1) / 2 + r0
        cx = (sl[1].start + sl[1].stop - 1) / 2 + c0
        fill = s / (h * w)
        out.append(dict(col=cx, row=cy, w=w, h=h, npix=int(s), fill=round(fill, 2)))
    return out

def overlay(path, gray, pts, out, grid=None, fwd=None, crop=None, scale=1):
    im = Image.fromarray(gray).convert("RGB")
    d = ImageDraw.Draw(im)
    if grid and fwd:
        for xd in grid[0]:
            p = fwd([[xd, grid[1][0]], [xd, grid[1][-1]]]); d.line([tuple(p[0]), tuple(p[1])], fill=(0, 200, 255), width=1)
        for yd in grid[1]:
            p = fwd([[grid[0][0], yd], [grid[0][-1], yd]]); d.line([tuple(p[0]), tuple(p[1])], fill=(0, 200, 255), width=1)
    for i, p in enumerate(pts):
        c, r = p["col"], p["row"]
        d.ellipse([c - 4, r - 4, c + 4, r + 4], outline=(255, 0, 0), width=2)
        d.text((c + 12, r - 10), str(i), fill=(255, 0, 0))
    if crop: im = im.crop(crop)
    if scale != 1: im = im.resize((int(im.width * scale), int(im.height * scale)))
    im.save(out)
