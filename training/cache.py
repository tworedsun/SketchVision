"""Offline SCAS labels, frozen data encoders only, unflipped training pairs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time, os, json
import torch
import torch.nn.functional as F
import base16 as R
from input16 import tr
from data14 import pair
from data12 import pix
from continuous import anchors, mesh

D=R.D
cache=D/'geometry_v2'
cache.mkdir(exist_ok=True)
ids=[r['sample_id'] for r in tr]
assert len(ids)==len(set(ids))==17436
version={f:R.sha(D/f) for f in ['continuous.py','cache.py','base16.py']}
from audited import HASHES
version.update({k:R.ident[k] for k in ['base.safetensors','data14.py']})
version['train.jsonl']=HASHES['train.jsonl']
version['dino']='224-4phases-bf16-fp32'
start=time.time()

def read(row):
    p,s=pair(row)
    return pix(s,336),pix(s,224),pix(p,224)

@torch.no_grad()
def batch(work):
    sk,s,p=[torch.stack(a).cuda() for a in zip(*(f.result() for f in work))]
    ink=F.avg_pool2d((1-sk.float().mean(1)/255>.35).float(),21).flatten(1)>.005
    pad=F.pad(p,(0,7,0,7),mode='reflect')
    offsets=[(0,0),(0,1),(1,0),(1,1)]
    inputs=[s]+[pad[:,:,7*r:224+7*r,7*c:224+7*c] for r,c in offsets]
    sf,*pf=R.df(R.d,torch.cat(inputs)).chunk(5)
    dense=sf.new_empty(len(s),31,31,768)
    for (r,c),f in zip(offsets,pf):
        dense[:,r::2,c::2]=f.reshape(len(s),16,16,768)[:,:16-r,:16-c]
    result=[]
    for a,b,i in zip(sf,dense.flatten(1,2),ink):
        x,shift,confidence=anchors(a,b,i)
        v,w=mesh(x,shift,confidence)
        result.append((v,w,shift,confidence))
    return [ink]+[torch.stack(field) for field in zip(*result)]

def save(q,path):
    tmp=path.with_suffix('.tmp')
    torch.save(q,tmp)
    os.replace(tmp,path)

bs=32
keys=['ink','v','w','shift','confidence']
parts=[]
with ThreadPoolExecutor(7) as pool:
    def submit(i):
        return [pool.submit(read,r) for r in tr[i:i+bs]]
    for lo in range(0,len(tr),512):
        end=min(len(tr),lo+512)
        path=cache/f'{lo:05}.pt'
        if path.exists():
            q=torch.load(path,map_location='cpu',weights_only=True)
            assert q['version']==version and q['ids']==ids[lo:end]
        else:
            work=submit(lo)
            batches=[]
            for i in range(lo,end,bs):
                if (D/'STOP_CACHE').exists(): raise SystemExit('cache paused')
                following=submit(i+bs) if i+bs<end else []
                batches.append(batch(work))
                work=following
            q={k:torch.cat(chunks).cpu() for k,chunks in zip(keys,zip(*batches))}
            assert all(torch.isfinite(v).all() for v in q.values())
            assert (q['w']>=0).all() and (q['w']<=1.00001).all()
            assert not q['w'][~q['ink']].count_nonzero()
            q.update(version=version,ids=ids[lo:end])
            save(q,path)
        parts.append(q)
        print('cached',end,round(time.time()-start,1),'sec','rho',round(float(q['w'].sum()/q['ink'].sum()),4))
out={k:torch.cat([q[k] for q in parts]) for k in ['ink','v','w']}
save(dict(**out,ids=ids,version=version),cache/'train.pt')
q=torch.load(cache/'train.pt',map_location='cpu',weights_only=True)
assert q['ids']==ids and all(torch.equal(q[k],v) for k,v in out.items())
report=dict(version=version,sha256=R.sha(cache/'train.pt'),elapsed=time.time()-start)
for ds in ['fs_coco','sfsd']:
    mask=torch.tensor([r['dataset']==ds for r in tr])
    w,ink=q['w'][mask],q['ink'][mask]
    report[ds]=dict(n=len(w),no_target=int((w.sum(1)==0).sum()),rho=float(w.sum()/ink.sum()))
R.save('geometry_v2/report.json',report)
print('COMPLETE',report)
