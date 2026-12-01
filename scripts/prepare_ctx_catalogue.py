"""Tile the Mars Crater Catalogue (Francis et al., CC BY 4.0) into a YOLO dataset.

Usage: python scripts/prepare_ctx_catalogue.py <path/to/mars-crater-catalogue> data/processed/ctx
640 px tiles, 480 px stride, craters kept if >=3 of 6 annotators agree.
MC11E-D and MC11E-K are held out entirely for validation.
"""
import glob,re,os,random,sys
from PIL import Image
SRC=sys.argv[1]; OUT=sys.argv[2]
VAL={'MC11E-D','MC11E-K'}           # held-out images
T=640; S=480
for split in ('train','val'):
    for k in ('images','labels'): os.makedirs(f'{OUT}/{k}/{split}',exist_ok=True)
n={'train':0,'val':0}; nb={'train':0,'val':0}
for xml in sorted(glob.glob(f'{SRC}/data/annotations/clustered/*.xml')):
    name=os.path.basename(xml)[:-4]; split='val' if name in VAL else 'train'
    t=open(xml).read(); boxes=[]
    for m in re.finditer(r'<xmin>(\d+)</xmin>\s*<ymin>(\d+)</ymin>\s*<xmax>(\d+)</xmax>\s*<ymax>(\d+)</ymax>.*?<confidence>(\d+)</confidence>',t,re.S):
        x0,y0,x1,y1,cf=map(int,m.groups())
        if cf>=3: boxes.append((x0,y0,x1,y1))
    im=Image.open(f'{SRC}/data/images/{name}.png').convert('RGB'); W,H=im.size
    xs=list(range(0,W-T+1,S)); ys=list(range(0,H-T+1,S))
    if xs[-1]!=W-T: xs.append(W-T)
    if ys[-1]!=H-T: ys.append(H-T)
    for ox in xs:
        for oy in ys:
            lines=[]
            for x0,y0,x1,y1 in boxes:
                cx0,cy0,cx1,cy1=max(x0,ox),max(y0,oy),min(x1,ox+T),min(y1,oy+T)
                if cx1<=cx0 or cy1<=cy0: continue
                if (cx1-cx0)*(cy1-cy0) < 0.6*(x1-x0)*(y1-y0): continue
                lines.append(f'0 {((cx0+cx1)/2-ox)/T:.6f} {((cy0+cy1)/2-oy)/T:.6f} {(cx1-cx0)/T:.6f} {(cy1-cy0)/T:.6f}')
            stem=f'{name}_{ox}_{oy}'
            im.crop((ox,oy,ox+T,oy+T)).save(f'{OUT}/images/{split}/{stem}.jpg',quality=95)
            open(f'{OUT}/labels/{split}/{stem}.txt','w').write('\n'.join(lines))
            n[split]+=1; nb[split]+=len(lines)
open(f'{OUT}/data.yaml','w').write(f'path: {OUT}\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n  0: crater\n')
print(n,nb)
