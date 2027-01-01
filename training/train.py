"""Scratch GLR + SCAS. resume only accepts this directory's own production state."""
import hashlib, json, os, signal, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
import base16 as R
from audited import INDEX, HASHES
from input16 import tr, jobs, shared, order
from engine16 import advance, lr
from scas_data import Geometry
from scas_policy import Policy, PREFIXES, phase, budget
from rng import rng_state, restore_rng

D=R.D
mode=sys.argv[1]
assert mode in ('smoke','start','resume')
smoke=mode=='smoke'
models=D/'models'
last=models/'last.pt'
seed=R.seed
total=30000
if mode=='start' and any(models.glob('*.pt')):
    raise SystemExit('Existing production run. Only resume is permitted here.')
if not smoke and (D/'STOP').exists():
    raise SystemExit('STOP is present')
geo=Geometry()
policy=Policy(tr,geo)
print('SCAS policy',policy.config)
source={f.name:R.sha(f) for f in sorted(D.glob('*.py'))}
source.update({str(f.relative_to(D.parent)):R.sha(f) for f in sorted((D.parent/'sketchvision').glob('*.py'))})
source.update({f:R.sha(D/f) for f in ['mean.json','val15.json','run.sh']})
mu=R.load(D/'mean.json')
assert mu['info']['train_only'] and mu['info']['order']==hashlib.sha256(
    json.dumps([r['sample_id'] for r in tr]).encode()).hexdigest()
assert source['mean.json']=='db339fb84de8f8c2247d2cee5ef8599d507ea2fd7397ba942cb7dc9ccb4e08ba'
assert R.signature(R.m,R.proj)=='d21e3483435cbc4b1dadba962c773934af684cc1ede3496fa1d15a1bb5511d0a'
R.randseed(seed+1)
bridge=torch.nn.MultiheadAttention(768,12,bias=False,batch_first=True).cuda().train()
torch.nn.init.zeros_(bridge.out_proj.weight)
R.e.route.bridge=bridge
R.e.route.remove=1.
params=R.lp+R.gp+list(bridge.parameters())
assert len(set(params))==len(params) and sum(t.numel() for t in params)==29150752
assert not bridge.out_proj.weight.count_nonzero() and not R.proj[1].weight.count_nonzero()
opt=torch.optim.AdamW(params,lr=lr(1),weight_decay=.01)
assert not opt.state
plan=dict(arch='GLR-SCAS-final-v1',policy=policy.config,seed=seed,source=source,geometry=geo.sha,
          captions="data/audited_indexes",hashes=HASHES,total=total,scas_after=700,scas_interval=2,
          batch=12,micro=4,lr_peak=8e-5,lr_end=6.4e-6,lam=0,bias=-72,cfg=3,
          initialization='fresh, no trained adapter',params=29150752)
def signature():
    h=hashlib.sha256()
    for model in [R.m,R.proj,bridge]:
        for t in model.state_dict().values():
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
plan['init']=signature()
print(mode,plan['arch'],plan['init'],'optimizer states',len(opt.state),'captions',INDEX)

def next_ids(j):
    return [r['sample_id'] for r in order(j+1,seed)]

def next_aux(j):
    step_id=max(702, 2*(j//2+1))
    if step_id>total:
        return []
    names=next_ids(step_id-1)
    return [names[i] for i in policy.select(names,step_id)]

def save(file,j):
    tmp=file.with_suffix('.part')
    with tmp.open('wb') as f:
        torch.save(dict(step=j,model=R.m.state_dict(),projection=R.proj.state_dict(),
                        bridge=bridge.state_dict(),optimizer=opt.state_dict(),rng=rng_state(),
                        plan=plan,next_ids=next_ids(j),signature=signature(),lam=0,
                        counts=policy.state(),next_aux=next_aux(j)),f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,file)
    if not smoke:
        R.save('logs/coverage.json',dict(step=j,coverage=policy.coverage()))

def restore(file, smoke_updates=None):
    assert smoke_updates is None or smoke
    q=torch.load(file,map_location='cpu',weights_only=True)
    j=q['step']
    assert q['plan']==plan and 0<=j<=total and q['next_ids']==next_ids(j)
    policy.restore(q['counts'])
    assert q['next_aux']==next_aux(j)
    assert int(policy.count.sum())==4*max(0,(j-700)//2)
    for net,key in [(R.m,'model'),(R.proj,'projection'),(bridge,'bridge')]:
        net.load_state_dict(q[key],strict=True)
    opt.load_state_dict(q['optimizer'])
    assert signature()==q['signature'] and q['lam']==0
    assert len(opt.state)==(len(params) if j else 0)
    for p,s in opt.state.items():
        assert int(s['step'])==(j if smoke_updates is None else smoke_updates) and s['exp_avg'].shape==p.shape
        assert torch.isfinite(s['exp_avg']).all() and torch.isfinite(s['exp_avg_sq']).all()
    restore_rng(q['rng'])
    assert torch.equal(q['rng']['cuda'],torch.cuda.get_rng_state())
    print('restored',j,'including optimizer, rng, bridge and coverage')
    return j

@torch.inference_mode()
def preview(j, root=D/'previews'):
    state=rng_state()
    keys=[i for pair in zip(R.cfg['fs_coco']['images'],R.cfg['sfsd']['images']) for i in pair][:8]
    dst=root/str(j)
    dst.mkdir(parents=True,exist_ok=True)
    for off in (0,4):
        _,sk=R.batch(keys[off:off+4])
        c,p,h=R.ext(sk)
        images=R.e.render((R.m.glob(c),R.fused(p,h)),list(range(761000+off,761004+off)))
        for name,im in zip(keys[off:off+4],images):
            im.save(dst/(name+'.png'))
    restore_rng(state)

def step(pool,j):
    active=j>plan['scas_after'] and j%plan['scas_interval']==0
    tick=time.monotonic()
    work=jobs(pool,j,seed)
    data=shared(work,j,seed,geo if active else None,policy)
    row=advance((R.m,R.proj,opt),data,j,active)
    if active:
        # The subset order is two FS-COCO pairs followed by two SFSD pairs.
        b=data[1]
        policy.record(b['selected'],j)
        row['selected']=b['selected']
        if not row.get('empty_match'):
            assert row['k']==PREFIXES[phase(j)]
        total_mass=b['loss_weight'].sum().clamp_min(1e-12)
        for ds,idx in [('fs_coco',slice(2)),('sfsd',slice(2,4))]:
            w,ink=data[1]['weight'][idx],data[1]['ink'][idx]
            row[ds+'_rho']=float(w.sum()/ink.sum().clamp_min(1))
            row[ds+'_mass']=float(w.sum())
            row[ds+'_loss_share']=float(b['loss_weight'][idx].sum()/total_mass)
    info=data[-1]
    row.update(valid=info['valid'],batch_sha=info['sha'],seconds=time.monotonic()-tick,
               peak_gib=torch.cuda.max_memory_allocated()/2**30)
    if smoke: row['examples']=info['teacher_examples']
    print(json.dumps(row,allow_nan=False))
    return row

def check(pool):
    from continuous import photo_view
    from input16 import item, caption
    from data14 import pair
    from data12 import pix
    # An audited example known to differ from the earlier index.
    ref=next(r for r in tr if r['sample_id']=='43_000000011324')
    text=item((ref,False))[4]
    assert 'two giraffes stand close together' in text and 'closure picture' not in text
    assert len(R.e.tokenizer(text).input_ids)<=77
    tokens=R.e.tokenizer(['a realistic photograph, '+caption(row,False)+', natural lighting'
                          for row in tr],verbose=False).input_ids
    lengths=list(map(len,tokens))
    print('Caption token lengths: max',max(lengths),'over 77',sum(n>77 for n in lengths))
    print('Audited canary',text)
    photo=pix(pair(ref)[0],512)[None].cuda().float()/255
    v,w,ink=geo.batch([ref['sample_id']]*2,[False,True])
    diff=(photo_view(photo,v[0]).flip(-1)-photo_view(photo.flip(-1),v[1])).abs()
    assert diff.mean()<1e-4 and torch.equal(w[0].view(16,16).flip(1),w[1].view(16,16))
    with tempfile.TemporaryDirectory(dir=D) as folder:
        scratch=Path(folder)/'probe.pt'
        save(scratch,0)
        assert restore(scratch)==0 and not opt.state
        a=step(pool,1)
        d=step(pool,702)
        assert d['k']==5 and d['local_norm']>0
        # Disposable optimizer steps use the actual 702/704 batches and phases.
        save(scratch,702)
        b=step(pool,704)
        assert b['k']==7 and int(policy.count.sum())==8
        assert b['local_norm']>0 and b['local_ratio']>0 and bridge.out_proj.weight.norm()>0
        assert a['valid']+b['valid']>0 and signature()!=plan['init']
        # Only two optimizer steps ran before the simulated step 702 snapshot.
        assert restore(scratch,smoke_updates=2)==702 and int(policy.count.sum())==4
        preview(1,Path(folder))
        assert len(list((Path(folder)/'1').glob('*.png')))==8
        c=step(pool,704)
        assert b['selected']==c['selected'] and int(policy.count.sum())==8
        assert c['batch_sha']==b['batch_sha'] and abs(c['main']-b['main'])<.001
        assert abs(c['scas']-b['scas'])<.003
        for row in (b,c,d):
            assert abs(row['local_limit']-.2*min(1,row['reliability']/policy.reference)**.5)<1e-6
            fs=row['fs_coco_mass']*policy.fs_factor
            assert abs(row['fs_coco_loss_share']-fs/(fs+row['sfsd_mass']))<1e-6
        assert budget(torch.zeros(4,256),torch.ones(4,256),policy.reference)[1].item()==0
        from engine16 import gradient_scale
        assert gradient_scale(torch.tensor(1.),torch.tensor(.01),.2,True).item()==1.
        R.save('logs/smoke.json',dict(plan=plan,canary=text,flip_error=float(diff.mean()),
                                    max_tokens=max(lengths),truncated=sum(n>77 for n in lengths),
                                    temporary_previews=8,restored=[0,702],
                                    first=a,first_aux=d,replay=c,long_prefix=b))
    print('SMOKE OK. All optimizer steps were disposable.')

stop=False
def request_stop(*_):
    global stop
    stop=True

def train(pool):
    signal.signal(signal.SIGTERM,request_stop)
    signal.signal(signal.SIGINT,request_stop)
    if mode=='start':
        R.save('plan.json',plan)
        save(last,0)
        os.link(last,models/'initial.pt')
    j=restore(last)
    (D/'train.pid').write_text(str(os.getpid()))
    with (D/'logs'/f'from-{j}-{time.time_ns()}.jsonl').open('x') as f:
        while j<total and not stop and not (D/'STOP').exists():
            j+=1
            row=step(pool,j)
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
            if j%250==0 or j in (1,700,702):
                save(last,j)
                if j%2500==0:
                    os.link(last,models/f'full-{j:05d}.pt')
                    preview(j)
        save(last,j)
        assert restore(last)==j
        print('COMPLETE' if j==total else 'PAUSED',j)

with ThreadPoolExecutor(6) as pool:
    if smoke:
        check(pool)
    else:
        train(pool)
