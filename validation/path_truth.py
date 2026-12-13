"""Prospective controlled sparse-path observability experiment. Not 3GPP or measured RF."""
import argparse,json,math,sys
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'candidate'))
from terrestrial_latency_candidate import DelayDopplerCore
from offgrid_baseline import OffgridSOMP
def matching(t,d,t0,d0):
    n=len(t0)
    if len(t)==0:return dict(tp=0,fp=0,miss=n,tau_sq=0.,nu_sq=0.)
    dt=t[:,None]-t0[None,:];dv=d[:,None]-d0[None,:]
    dist=(dt/.5)**2+(dv/.025)**2
    i,j=linear_sum_assignment(np.where((abs(dt)<=.5)&(abs(dv)<=.025),dist,1e6))
    valid=(abs(dt[i,j])<=.5)&(abs(dv[i,j])<=.025);i,j=i[valid],j[valid]
    return dict(tp=len(i),fp=len(t)-len(i),miss=n-len(i),tau_sq=float((dt[i,j]**2).sum()),nu_sq=float((dv[i,j]**2).sum()))
@torch.no_grad()
def run(out,device='cpu',trials=64):
    torch.set_num_threads(2)
    n=128;M=64;A=4;T=7
    ref=DelayDopplerCore(n,torch.arange(0,n,2)[None,:],12,torch.linspace(-.5,.5,T),
        paths=2,margin=3,num_rows=2,num_cols=2,riemannian_residual=True,doppler_limit=.102,device=device)
    ref.record_paths=True
    off=OffgridSOMP(ref,steps=3);grid=OffgridSOMP(ref,steps=0)
    rows=[]; raw=[]
    for sep in (.2,1.,4.):
        for snr in (5,15,30):
            results={k:[] for k in ('sdde','grid','offgrid')}
            for i in range(trials):
                rng=np.random.default_rng(1520000+int(sep*10)*10000+snr*100+i)
                t0=np.array([2.5+rng.uniform(-.2,.2),0.]);t0[1]=t0[0]+sep
                d0=np.array([rng.uniform(-.08,-.02),rng.uniform(.02,.08)])
                c=(rng.normal(size=(2,A))+1j*rng.normal(size=(2,A)))/2
                c[1]*=.75
                tau=torch.tensor(t0,dtype=torch.float32,device=device)[None,None,None,:]
                nu=torch.tensor(d0,dtype=torch.float32,device=device)[None,None,None,:]
                coef=torch.tensor(c,dtype=torch.complex64,device=device)[None,None,None,:,:]
                f=torch.exp(-2j*math.pi/n*ref.target[None,None,:,:,None]*tau[...,None,:])
                tt=torch.exp(2j*math.pi*ref.time[:,None]*nu[...,None,:]);h=((tt[..., :,None,:]*f[...,None,:,:])@coef.unsqueeze(-3)).transpose(-1,-2)
                y=(ref._atoms(tau,nu)@coef).reshape(1,1,1,2,M,A).transpose(-1,-2).contiguous()
                nv=float(y.abs().square().mean())*10**(-snr/10)
                noise=torch.tensor((rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))*math.sqrt(nv/2),device=device,dtype=y.dtype)
                z=y+noise;v=torch.full_like(z.real,nv)
                for name,est in [('sdde',ref),('grid',grid),('offgrid',off)]:
                    hh,e=est(z,v)
                    assert torch.isfinite(hh).all() and torch.isfinite(e).all() and (e>=0).all()
                    if name=='sdde':ta,do,mask=ref.last_paths
                    else:
                        t=est.diagnostics;ta,do,mask=t['tau'],t['nu'],t['mask']
                        assert (t['objective'][1:]<=t['objective'][:-1]+1e-4).all()
                    ta,do=ta[mask].cpu().numpy(),do[mask].cpu().numpy()
                    rs=matching(ta,do,t0,d0);rs.update(num=float((hh-h).abs().square().sum()),den=float(h.abs().square().sum()))
                    results[name].append(rs);raw.append(dict(separation=sep,snr=snr,trial=i,method=name,**rs))
            for name,vals in results.items():
                ss={k:sum(v[k] for v in vals) for k in vals[0]}
                rows.append(dict(separation=sep,snr_db=snr,method=name,trials=trials,
                    nmse_db=10*math.log10(ss['num']/ss['den']),recall=ss['tp']/(2*trials),
                    precision=ss['tp']/max(1,ss['tp']+ss['fp']),delay_rmse_matched=math.sqrt(ss['tau_sq']/ss['tp']) if ss['tp'] else None,
                    doppler_rmse_matched=math.sqrt(ss['nu_sq']/ss['tp']) if ss['tp'] else None,**ss))
            print('path truth',sep,snr,flush=True)
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(complete=True,device=device,torch=torch.__version__,scope='controlled two-path SISO-stream 4-Rx synthetic; matched delay <=0.5 sample, normalized Doppler <=0.025 cycles/gap; conditional RMSE; not field truth',rows=rows,raw=raw),indent=2,allow_nan=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--device',default='cpu');p.add_argument('--trials',type=int,default=64);a=p.parse_args();run(a.out,a.device,a.trials)
