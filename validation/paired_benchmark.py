"""Versioned paired validation of corrected SDDE; no original Drive files are edited.
All estimators share literally the same received grid, channel, bits, and noise tensor.
Uses pinned Sionna-bench internals; see README and Colab bootstrap.
"""
import argparse, dataclasses, gc, hashlib, inspect, json, math, os, pathlib, platform, random, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
import torch, sionna
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'candidate'))
import terrestrial_frozen as frozen
import terrestrial_corrected as corrected
from sionna.phy.ofdm import LSChannelEstimator, LMMSEChannelEstimator
from sionna.phy.utils import ebnodb2no
from sionna.bench.mimo_ofdm_chest.configs import umi_3gpp_config
from sionna.bench.mimo_ofdm_chest.benchmarking.channel_estimation import set_random_seed
from sionna.bench.mimo_ofdm_chest.benchmarking.channel_source import build_channel_source
from sionna.bench.mimo_ofdm_chest.benchmarking.communication_system import OFDMChannelEstimationSystem, build_resource_grid
from sionna.bench.mimo_ofdm_chest.papers.delfeld2025.estimator import RKHSChannelEstimator

SDDE=dict(paths=20,oversample=8,margin=12,stop_scale=3.,residual_scale=3.,ridge=1e-6,
          refine_steps=3,doppler_limit=.102,spatial_scale=.125,residual_time_shrink=1.5,
          pool_residual_power=True,adaptive_stop=True,riemannian_residual=True,
          num_rows=4,num_cols=4,gate_limit=2.5,err_var_scale=None)
RKHS=dict(debias_num_iter=15,debias_scale=.00115,err_var_scale=.00102,lambda_scale=58.3,
          num_rows=4,num_cols=4,rank=4,sparse_num_iter=19,step_size=1.57)
ROOT=Path(__file__).resolve().parents[1]
def canonical(x): return json.dumps(x,sort_keys=True,separators=(',',':'),default=str)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x): return hashlib.sha256(canonical(x).encode()).hexdigest()
def atomic_json(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));os.replace(tmp,p)
def atomic_npz(p,**x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.part.npz');np.savez_compressed(tmp,**x);os.replace(tmp,p)
def tensor_hash(*tensors):
    h=hashlib.sha256()
    for t in tensors:
        t=t.detach().contiguous().cpu()
        h.update(str((tuple(t.shape),t.dtype)).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()
def identity():
    import sionna.bench.mimo_ofdm_chest.benchmarking.channel_source as ch
    import sionna.bench.mimo_ofdm_chest.benchmarking.communication_system as cs
    src={p.name:sha(p) for p in (ROOT/'candidate').glob('*.py')}
    src.update({Path(__file__).name:sha(__file__),'rkhs_upstream':sha(inspect.getfile(RKHSChannelEstimator)),
                'sionna_lmmse':sha(inspect.getfile(LMMSEChannelEstimator)),
                'channel_source':sha(ch.__file__),'communication_system':sha(cs.__file__)})
    return {'source':src,'torch':torch.__version__,'sionna':sionna.__version__,
            'numpy':np.__version__,'cuda':torch.version.cuda,'device':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
            'sdde_settings':SDDE,'rkhs_settings':RKHS}
class MicroLMMSE(LMMSEChannelEstimator):
    def call(self,y,no):
        outs=[]
        for i in range(y.shape[0]):
            n=no[i:i+1] if no.ndim>0 and no.shape[0]==y.shape[0] else no
            outs.append(super().call(y[i:i+1],n))
        return tuple(torch.cat([x[k] for x in outs],0) for k in (0,1))

class DFTCore(nn.Module):
    """Integer causal-support ridge LS at each endpoint + linear time interpolation."""
    def __init__(self,ref):
        super().__init__()
        for name in ('J','Fb','time'):
            self.register_buffer(name,getattr(ref,name).clone())
        F=self.J.mH*ref.m
        A=torch.linalg.solve(F.mH@F+1e-6*ref.m*torch.eye(F.shape[-1],device=F.device,dtype=F.dtype),F.mH)
        self.register_buffer('A',A)
    def forward(self,z,v):
        y=z.transpose(-1,-2)
        c=self.A@y
        h=self.Fb[None,None,:,None]@c
        w=(self.time.clamp(-.5,.5)+.5)[None,None,None,:,None,None]
        out=(1-w)*h[...,0:1,:,:]+w*h[...,1:2,:,:]
        WA=self.Fb@self.A
        coeff=WA.abs().square().sum(-1)[None,None,:,None,:,None]
        nv=v.mean(-1)
        var=coeff*((1-w).square()*nv[...,0:1,None,:]+w.square()*nv[...,1:2,None,:])
        return out.transpose(-1,-2),var.transpose(-1,-2)

class OMPGridCore(nn.Module):
    """Joint on-grid delay/Doppler SOMP, independent of SDDE refinement and residual.
    Same support, 5 Doppler hypotheses, oversampling, maximum paths and pilot samples;
    ridge refit each iteration, fixed-posterior conditional variance proxy.
    """
    def __init__(self,ref):
        super().__init__()
        self.n,self.m,self.paths,self.stop,self.ridge=ref.n,ref.m,ref.paths,ref.stop,ref.ridge
        tau=torch.arange(ref.lo*ref.os,ref.hi*ref.os+1,device=ref.pilot.device,dtype=ref.pilot.dtype)/ref.os
        nu=torch.linspace(-ref.nu_limit,ref.nu_limit,5,device=tau.device,dtype=tau.dtype)
        tt,nnn=torch.meshgrid(tau,nu,indexing='ij')
        tau,nu=tt.flatten(),nnn.flatten()
        D=(torch.exp(2j*math.pi*ref.epoch[:,None]*nu)*1)[:,None,:]*torch.exp(-2j*math.pi/ref.n*ref.pilot[:,None]*tau)[None,:,:]
        self.register_buffer('D',D.reshape(2*ref.m,-1))
        for name,t in [('tau',tau),('nu',nu),('target',ref.target),('time',ref.time)]:
            self.register_buffer(name,t.clone())
    def forward(self,z,v):
        B,R,G,K,A,M=z.shape; P=self.paths
        y=z.permute(0,1,2,3,5,4).reshape(-1,2*M,A)
        nv=v.mean((3,5)).reshape(-1,A); L=y.shape[0]
        r=y.clone(); selected=torch.zeros((L,P),device=y.device,dtype=torch.long)
        mask=torch.zeros((L,P),device=y.device,dtype=torch.bool); used=torch.zeros((L,self.D.shape[1]),device=y.device,dtype=torch.bool)
        init=None
        for k in range(P):
            p=(self.D.mH@r).abs().square().mean(-1)/(2*M)**2
            p=p.masked_fill(used,-1); pk,ix=p.max(-1)
            if init is None: init=pk.clamp_min(0)
            alive=(pk>torch.maximum(self.stop*nv.mean(-1)/(2*M),1e-7*init))
            selected[:,k]=ix; mask[:,k]=alive; used.scatter_(1,ix[:,None],True)
            d=self.D[:,selected[:,:k+1]].permute(1,0,2)*mask[:,None,:k+1]
            eye=torch.eye(k+1,device=y.device,dtype=y.dtype)
            inv=torch.linalg.solve(d.mH@d+self.ridge*2*M*eye,d.mH)
            c=inv@y;r=y-d@c
        tau=self.tau[selected].reshape(B,R,G,P);nu=self.nu[selected].reshape(B,R,G,P)
        F=torch.exp(-2j*math.pi/self.n*self.target[None,None,:,:,None]*tau[...,None,:])
        T=torch.exp(2j*math.pi*self.time[:,None]*nu[...,None,:])
        full=(T[..., :,None,:]*F[...,None,:,:])*mask.reshape(B,R,G,1,1,P)
        c=c.reshape(B,R,G,P,A);inv=inv.reshape(B,R,G,P,2*M)
        out=full@c.unsqueeze(-3)
        var=(full@inv.unsqueeze(-3)).abs().square().sum(-1)[...,None]*nv.reshape(B,R,G,1,1,A)
        return out.transpose(-1,-2),var.transpose(-1,-2)
def factory(name,grid,device,cov=None,overrides=None):
    if name=='grid_omp_tuned':name='grid_omp'
    kw=dict(SDDE);kw.update(overrides or {})
    if name in ('ls','lmmse'):
        if name=='ls': return LSChannelEstimator(grid,interpolation_type='lin',precision='single',device=device)
        if cov is None:raise ValueError("LMMSE requires independent development covariance")
        return MicroLMMSE(grid,cov_mat_time=torch.as_tensor(cov['time'],device=device),
            cov_mat_freq=torch.as_tensor(cov['frequency'],device=device),cov_mat_space=torch.as_tensor(cov['space'],device=device),
            order='f-t-s',precision='single',device=device)
    if name.startswith('rkhs'):
        rkw=dict(RKHS);rkw.update(overrides or {})
        return RKHSChannelEstimator(grid,**rkw,time_avg=name=='rkhs_avg',device=device,precision='single')
    if name=='frozen': return frozen.SDDEEstimator(grid,**kw,device=device,precision='single')
    if name=='no_cov': kw['riemannian_residual']=False
    if name=='no_refine': kw['refine_steps']=0
    if name=='huber1': kw['huber_alpha']=1.
    if name=='no_variance': kw['err_var_scale']=1.
    if name=='no_pool': kw['pool_residual_power']=False
    est=corrected.SDDEEstimator(grid,**kw,device=device,precision='single')
    if name=='euclidean': est.core.riemannian_filter.steps=0
    if name=='no_upa': est.core.audit_disable_upa=True
    if name=='fixed_damping': est.core.audit_fixed_damping=.1
    if name=='no_adaptive_damping': est.core.audit_fixed_damping=0.
    if name=='no_fallback': est.audit_disable_fallback=True
    if name in ('dft_ls','grid_omp'):
        est.core=DFTCore(est.core) if name=='dft_ls' else OMPGridCore(est.core)
        est.audit_disable_fallback=True
    return est
def setup(cfg):
    set_random_seed(cfg.seed);grid=build_resource_grid(cfg)
    system=OFDMChannelEstimationSystem(cfg,None,grid,build_channel_source(cfg,grid))
    return grid,system
@torch.no_grad()
def draw(system,cfg,ebno,seed):
    set_random_seed(seed);system.channel_source.sample(cfg.batch_size)
    no=ebnodb2no(torch.tensor(float(ebno),device=cfg.device),cfg.num_bits_per_symbol,cfg.coderate,
          system.rg,precision=cfg.precision,device=cfg.device)
    b,x=system._tx_pipeline(cfg.batch_size);y,h=system.channel_source(x,no)
    return b,y,h,no
def covariances(cfg,store,ident,batches=128):
    meta={'cfg':dataclasses.asdict(cfg),'source':ident,'batches':batches,'seed_range':[810000,810000+batches-1]}
    fp=digest(meta); p=store/'covariances'/f'{fp}.npz'
    if p.exists():
        with np.load(p,allow_pickle=False) as d:
            assert str(d['fingerprint'])==fp
            return {k:d[k] for k in ('time','frequency','space')},sha(p)
    grid,system=setup(cfg); sums={};counts={}
    with torch.no_grad():
        for i in range(batches):
            _,_,h,_=draw(system,cfg,15.,810000+i)
            for key,axis in [('time',-2),('frequency',-1),('space',2)]:
                x=h.movedim(axis,-1).reshape(-1,h.shape[axis]); gram=(x.T@x.conj()).to(torch.complex128)
                sums[key]=sums.get(key,0)+gram; counts[key]=counts.get(key,0)+x.shape[0]
    ret={}
    for k in sums:
        R=sums[k]/counts[k];R=(R+R.mH)/2;l,U=torch.linalg.eigh(R)
        ret[k]=((U*l.clamp_min(0).unsqueeze(0))@U.mH).to(torch.complex64).cpu().numpy()
    atomic_npz(p,**ret,fingerprint=fp,metadata=canonical(meta))
    return ret,sha(p)
def score(hhat,e,h,b,bhat):
    if not (torch.isfinite(hhat).all() and torch.isfinite(e).all() and (e>=0).all()):
        raise RuntimeError('Nonfinite or negative estimator output')
    sq=(hhat-h).abs().square()
    return np.stack([sq.flatten(1).sum(1).cpu().numpy(),h.abs().square().flatten(1).sum(1).cpu().numpy(),
       (b!=bhat).any(-1).flatten(1).sum(1).cpu().numpy(),(b!=bhat).flatten(1).sum(1).cpu().numpy(),
       np.full(b.shape[0],b[0].numel()),np.full(b.shape[0],b[0].numel()//b.shape[-1]),
       e.expand_as(sq).flatten(1).sum(1).cpu().numpy()]).astype(np.float64)
def summarize(a,names,eta):
    # M x Batches x 7 x Batch; paired bootstrap resamples whole batches.
    a=a.sum(-1); n=a[:,:,0].sum(1);d=a[:,:,1].sum(1);bl=a[:,:,2].sum(1);bt=a[:,:,3].sum(1);nt=a[:,:,4].sum(1);bc=a[:,:,5].sum(1)
    ix=np.random.default_rng(42).integers(0,a.shape[1],size=(5000,a.shape[1]))
    base=names.index('corrected') if 'corrected' in names else 0
    ref=a[base]; out=[]
    for i,m in enumerate(names):
        b=a[i]
        g=10*np.log10(b[ix,0].sum(1)/ref[ix,0].sum(1))
        bler_diff=b[ix,2].sum(1)/b[ix,5].sum(1)-ref[ix,2].sum(1)/ref[ix,5].sum(1)
        ber_diff=b[ix,3].sum(1)/b[ix,4].sum(1)-ref[ix,3].sum(1)/ref[ix,4].sum(1)
        out.append(dict(method=m,nmse_db=float(10*np.log10(n[i]/d[i])),bler=float(bl[i]/bc[i]),ber=float(bt[i]/nt[i]),
            goodput_proxy=float((1-bl[i]/bc[i])*eta),blocks=int(bc[i]),variance_over_mse=float(a[i,:,6].sum()/n[i]),
            gain_corrected_db=float(10*np.log10(n[i]/n[base])),gain_ci=np.percentile(g,[2.5,97.5]).tolist(),
            bler_minus_corrected_ci=np.percentile(bler_diff,[2.5,97.5]).tolist(),
            ber_minus_corrected_ci=np.percentile(ber_diff,[2.5,97.5]).tolist(),
            goodput_gain_corrected_ci=(eta*np.percentile(bler_diff,[2.5,97.5])).tolist()))
    return out
def condition(cfg,speed,ebno,names,seeds,out,ident,dev_cov_batches=128,tuned=None,trace=False):
    cov,chash=(covariances(cfg,out,ident,dev_cov_batches) if 'lmmse' in names else (None,None))
    meta={'config':dataclasses.asdict(cfg),'ebno_db':ebno,'methods':names,'source':ident,
          'seed_list':seeds,'covariance_sha':chash,'tuned':tuned,'trace':trace}
    fp=digest(meta); folder=out/'checkpoints'/fp
    folder.mkdir(parents=True,exist_ok=True);atomic_json(folder/'manifest.json',meta)
    grid,sysobj=setup(cfg)
    ests={}
    for m in names:
        overrides=(tuned or {}).get(m,{})
        ests[m]=factory(m,grid,cfg.device,cov,overrides)
    eta=cfg.num_bits_per_symbol*cfg.coderate*int(grid.num_data_symbols)/(grid.num_ofdm_symbols*grid.num_effective_subcarriers)*cfg.num_ue*cfg.num_streams_per_tx
    rows=[]; traces=[]
    for seed in seeds:
        p=folder/f'{seed}.npz'
        if p.exists():
            with np.load(p,allow_pickle=False) as d:
                assert str(d['fingerprint'])==fp and list(d['methods'])==names
                arr=d['stats'];assert arr.shape==(len(names),7,cfg.batch_size)
                assert np.isfinite(arr).all() and (arr>=0).all()
                assert len(str(d['input_sha256']))==64
                rows.append(arr);traces.append(json.loads(str(d['trace'])));continue
        b,y,h,no=draw(sysobj,cfg,ebno,seed); ih=tensor_hash(b,y,h,no)
        stats=[]; tr={}
        with torch.no_grad():
            for m,est in ests.items():
                if trace and not m.startswith('rkhs') and m not in ('ls','lmmse','frozen','dft_ls','grid_omp'):
                    corrected.AUDIT_TRACE={}
                try:
                    hh,e=est(y,no)
                    bh=sysobj._detect_and_decode(y,hh,e,no,cfg.batch_size)
                    stats.append(score(hh,e,h,b,bh))
                    if corrected.AUDIT_TRACE is not None:tr[m]=corrected.AUDIT_TRACE
                finally: corrected.AUDIT_TRACE=None
                del hh,e,bh
                assert tensor_hash(b,y,h,no)==ih, f'shared input mutated by {m}'
        assert tensor_hash(b,y,h,no)==ih,"shared input mutated by estimator"
        arr=np.stack(stats);atomic_npz(p,stats=arr,methods=np.array(names),fingerprint=fp,input_sha256=ih,trace=canonical(tr))
        rows.append(arr);traces.append(tr)
        if len(rows)%8==0 or len(rows)==len(seeds): print(f'{speed} km/h Eb/N0={ebno} {len(rows)}/{len(seeds)} shared batches',flush=True)
    stats=np.stack(rows,axis=1)
    assert np.allclose(stats[:,:,1],stats[0:1,:,1],rtol=0,atol=0)
    res=summarize(stats,names,float(eta))
    for row in res:row.update(speed_kmh=speed,ebno_db=ebno,realizations=len(seeds)*cfg.batch_size,fingerprint=fp)
    atomic_json(folder/'summary.json',res);atomic_json(folder/'traces.json',traces)
    del ests,sysobj,grid;gc.collect()
    if cfg.device.startswith('cuda'):torch.cuda.empty_cache()
    return res

def tune(cfg,out,ident,batches):
    # Equal number of candidates, same dev seeds, two speeds, two Eb/N0 points.
    # Development selection uses NMSE only; report all scores, no test data.
    choices_sd=[{}, {'paths':12}, {'paths':24}, {'doppler_limit':.075}, {'doppler_limit':.15}]
    choices_rk=[{'lambda_scale':v} for v in [.5,1.,5.,15.,58.3]]
    result={}
    for name,choices in [('corrected',choices_sd),('rkhs_lin',choices_rk)]:
        scores=[]
        for params in choices:
            num=den=0.
            for speed in (3,60):
                cfg1=dataclasses.replace(cfg,ue_speed=speed/3.6)
                grid,sysobj=setup(cfg1);est=factory(name,grid,cfg1.device,overrides=params)
                for ebno in (5,15):
                    with torch.no_grad():
                        for seed in range(820000,820000+batches):
                            b,y,h,no=draw(sysobj,cfg1,ebno,seed);hh,_=est(y,no)
                            num+=float((hh-h).abs().square().sum());den+=float(h.abs().square().sum())
                del est,sysobj,grid;gc.collect()
                if cfg.device.startswith('cuda'):torch.cuda.empty_cache()
            scores.append(10*math.log10(num/den));print('dev',name,params,scores[-1],flush=True)
        result[name]={'selected':choices[int(np.argmin(scores))],'candidates':choices,'scores_db':scores}
    atomic_json(out/'tuning.json',{'source':ident,'seed_start':820000,'batches':batches,'config':dataclasses.asdict(cfg),'result':result})
    return {k:v['selected'] for k,v in result.items()}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--stage',choices=['smoke','screen','full','ablation','tune','tuned_full'],default='screen')
    p.add_argument('--methods');p.add_argument('--speed',type=int);p.add_argument('--ebno',type=float);p.add_argument('--batches',type=int)
    p.add_argument('--batch-size',type=int);p.add_argument('--cov-batches',type=int,default=128)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    ident=identity();atomic_json(a.out/'environment.json',ident)
    if a.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA required; select GPU runtime')
    cfg=dataclasses.replace(umi_3gpp_config,device=a.device,batch_size=a.batch_size or (1 if a.stage=='smoke' else 4))
    tuned=None
    if a.stage=='tune':tune(cfg,a.out,ident,a.batches or 16);return
    if a.stage=='tuned_full':
        t=json.loads((a.out/'tuning.json').read_text())
        assert t['source']==ident and canonical(t['config'])==canonical(dataclasses.asdict(cfg)),"Tuning manifest belongs to a different environment/configuration"
        tuned={k:v['selected'] for k,v in t['result'].items()}
    methods={
      'smoke':['frozen','corrected','ls','rkhs_lin'],
      'screen':['frozen','corrected','no_cov','euclidean'],
      'ablation':['corrected','no_cov','euclidean','no_refine','no_upa','fixed_damping','no_adaptive_damping','huber1','no_fallback','no_variance','no_pool'],
      'full':['frozen','corrected','rkhs_avg','rkhs_lin','ls','lmmse','dft_ls','grid_omp'],
      'tuned_full':['corrected','rkhs_lin','ls','lmmse','dft_ls','grid_omp']}[a.stage]
    if a.methods:methods=a.methods.split(',')
    speeds=[a.speed] if a.speed is not None else ([60] if a.stage=='smoke' else ([3,60] if a.stage in ('screen','ablation') else [3,30,60]))
    ebnos=[a.ebno] if a.ebno is not None else ([15] if a.stage=='smoke' else [5,15])
    if a.stage in ('full','tuned_full'): seeds=[s+i for s in (170000,171000,172000) for i in range(a.batches or 63)]
    else:seeds=list(range(830000,830000+(a.batches or (1 if a.stage=='smoke' else 32))))
    allrows=[]
    # Stage result filenames carry a fingerprint; never overwrite another protocol.
    result_path=a.out/f'{a.stage}_{digest([ident,methods,speeds,ebnos,seeds,dataclasses.asdict(cfg),tuned,a.cov_batches])[:16]}.json'
    for speed in speeds:
        for ebno in ebnos:
            cfg1=dataclasses.replace(cfg,ue_speed=speed/3.6)
            rows=condition(cfg1,speed,ebno,methods,seeds,a.out,ident,a.cov_batches,tuned,a.stage=='ablation')
            allrows.extend(rows);atomic_json(result_path,allrows)
            for row in rows:print(row,flush=True)
    print('Saved',result_path)
if __name__=='__main__':main()
