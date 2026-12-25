"""Baseline for the region result: discs of a fixed radius around the detected centres.

Run from dsb2018/:  python region_disc_baseline.py radius          (median nucleus radius of the training set)
                    python region_disc_baseline.py score 9.3       (score discs of that radius on test)
"""
import json,glob,cv2,numpy as np,pandas as pd,sys,time
from pathlib import Path
R=Path('.')
splits=json.load(open('data/splits.json'))
def inst(sid):
    ps=sorted(glob.glob(f'data/processed/{sid}/masks/*.png'))
    m0=cv2.imread(ps[0],0); lab=np.zeros(m0.shape,np.int32)
    for i,p in enumerate(ps,1): lab[cv2.imread(p,0)>0]=i
    return lab
mode=sys.argv[1]
if mode=='radius':
    rad=[]
    for sid in splits['train'][:150]:
        for p in glob.glob(f'data/processed/{sid}/masks/*.png'):
            a=(cv2.imread(p,0)>0).sum()
            if a>0: rad.append(np.sqrt(a/np.pi))
    print('n',len(rad),'median radius',np.median(rad),'q25,q75',np.percentile(rad,[25,75]))
else:
    Rad=float(sys.argv[2])
    cen=pd.read_csv('outputs/dsb2018_geocell/test/final_background_filtered/predicted_centers_retained_and_removed.csv')
    cen=cen[cen.status=='retained']
    out=[]
    for sid in splits['test']:
        gt=inst(sid); h,w=gt.shape
        pts=cen[cen.sample_id==sid][['x','y']].to_numpy(float)
        pred=np.zeros((h,w),np.int32)
        if len(pts):
            yy,xx=np.mgrid[:h,:w]
            best=np.full((h,w),np.inf); 
            for i,(x,y) in enumerate(pts,1):
                d=(xx-x)**2+(yy-y)**2; m=(d<best)&(d<=Rad**2); pred[m]=i; best=np.minimum(best,np.where(d<=Rad**2,d,np.inf))
        g,p=gt>0,pred>0; inter=(g&p).sum()
        dice=2*inter/max(g.sum()+p.sum(),1); iou=inter/max((g|p).sum(),1)
        # IoU>0.5 matching is unique
        gi=np.unique(gt);gi=gi[gi>0]; pi=np.unique(pred);pi=pi[pi>0]
        tp=0;ious=[]
        pa={k:(pred==k).sum() for k in pi}
        for k in gi:
            mk=gt==k; ids,cnt=np.unique(pred[mk],return_counts=True)
            for j,c in zip(ids,cnt):
                if j==0: continue
                u=mk.sum()+pa[j]-c; v=c/u
                if v>0.5: tp+=1; ious.append(v)
        fp=len(pi)-tp; fn=len(gi)-tp
        f1=2*tp/max(2*tp+fp+fn,1); dq=tp/max(tp+.5*fp+.5*fn,1e-8); sq=np.mean(ious) if ious else 0
        out.append(dict(sid=sid,dice=dice,iou=iou,f1_050=f1,pq=dq*sq))
    d=pd.DataFrame(out); print('images',len(d)); print(d[['dice','iou','f1_050','pq']].mean().round(3).to_dict())
    d.to_csv(str(Path.home()/'work'/f'disc_R{Rad:.1f}.csv'),index=False)
