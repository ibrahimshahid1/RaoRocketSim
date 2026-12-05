import sys, numpy as np
from PIL import Image
im = np.array(Image.open(sys.argv[1]).convert("L"))
dark = im < 128
H, W = dark.shape
# long horizontal runs
rows = [(r, dark[r].sum()) for r in range(H) if dark[r].sum() > 600]
cols = [(c, dark[:, c].sum()) for c in range(W) if dark[:, c].sum() > 500]
print("rows", rows)
print("cols", cols)
