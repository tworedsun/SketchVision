import torch
import base16 as R
from audited import HASHES
from input16 import tr

class Geometry:
    def __init__(self):
        path=R.D/'geometry_v2'
        report=R.load(path/'report.json')
        self.sha=R.sha(path/'train.pt')
        assert self.sha==report['sha256']
        q=torch.load(path/'train.pt', map_location='cpu', weights_only=True)
        assert q['ids']==[r['sample_id'] for r in tr]
        self.index={name:i for i,name in enumerate(q['ids'])}
        assert len(self.index)==len(tr)
        assert q['version']==report['version']
        for f in ['cache.py','continuous.py','base16.py']:
            assert q['version'][f]==R.sha(R.D/f)
        assert q['version']['train.jsonl']==HASHES['train.jsonl']
        self.v,self.w,self.ink=q['v'],q['w'],q['ink']
        assert self.w.shape==self.ink.shape==(len(tr),256)
        assert self.v.shape==(len(tr),17,17,2)
        assert torch.isfinite(self.v).all() and torch.isfinite(self.w).all()
        assert not self.w[~self.ink].count_nonzero()

    def batch(self,names,flips):
        ids=[self.index[n] for n in names]
        v,w,ink=self.v[ids],self.w[ids],self.ink[ids]
        for i,flip in enumerate(flips):
            if flip:
                v[i]=v[i].flip(1)
                v[i,:,:,0]=16-v[i,:,:,0]
                w[i]=w[i].view(16,16).flip(1).flatten()
                ink[i]=ink[i].view(16,16).flip(1).flatten()
        return v.cuda(),w.cuda(),ink.cuda()
