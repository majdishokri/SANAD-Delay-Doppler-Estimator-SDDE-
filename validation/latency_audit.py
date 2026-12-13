"""Checks and isolated benchmarks for opt-in SDDE latency variants.
No result from this script is a full link or real-time timing claim."""
import argparse, dataclasses, gc, hashlib, json, sys, time, traceback, subprocess
from pathlib import Path
import numpy as np
import torch
from paired_benchmark import (SDDE, atomic_json, draw, factory, setup, tensor_hash,
                              umi_3gpp_config, sha, identity)
import terrestrial_latency_candidate as candidate
import terrestrial_corrected as reference

METHODS=('corrected','rkhs_lin','candidate_eager','candidate_conditional',
         'pursuit_graph','pursuit_graph_conditional')
ROOT=Path(__file__).resolve().parents[1]
def configure(est,method):
    est.core.graph_pursuit=method.startswith('pursuit_graph')
    est.core.conditional_half_step=method.endswith('conditional')
    return est
def make(method,grid,device,override=None):
    if method in ('corrected','rkhs_lin'):
        return factory(method,grid,device,overrides=override)
    kw=dict(SDDE);kw.update(override or {})
    return configure(candidate.SDDEEstimator(grid,**kw,device=device,precision='single'),method)

def byte_equal(x,y):
    return x.dtype==y.dtype and x.shape==y.shape and bool(torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8)))

def metric(ref,out):
    h,v=ref;hh,vv=out
    assert all(torch.isfinite(x).all() for x in (h,v,hh,vv)), 'nonfinite output'
    assert (v>=0).all() and (vv>=0).all(),'negative error variance'
    def diff(x,y):
        return {'bitwise_equal':byte_equal(x,y),
                'max_abs':float((x-y).abs().max()),
                'relative_l2':float((x-y).norm()/x.norm().clamp_min(torch.finfo(x.real.dtype).tiny))}
    return {'channel':diff(h,hh),'variance':diff(v,vv)}
def strict(ref,out):
    # No relaxed tolerance: we only label bit-for-bit equality as verified.
    return all(x['bitwise_equal'] for x in metric(ref,out).values())

def make_inputs(core,B,seed,kind):
    rng=torch.Generator(device='cpu').manual_seed(seed)
    G=core.target.shape[0]; A=core.a; M=core.m
    z=torch.randn((B,1,G,2,A,M),generator=rng,dtype=torch.complex128 if core.pilot.dtype==torch.float64 else torch.complex64)
    v=z.real.new_full(z.shape,.04)
    if kind=='zero':z.zero_()
    elif kind=='noiseless':
        # A single fractional path at each distinct stream with valid Doppler.
        tau=z.real.new_full((B,1,G,1),2.37); nu=z.real.new_full(tau.shape,.071)
        d=core._atoms(tau,nu).reshape(B,1,G,2,M,1)
        c=torch.randn((B,1,G,1,1,A),generator=rng,dtype=z.dtype)
        z=(d*c).transpose(-1,-2).contiguous()
        v=z.real.new_full(z.shape,1e-8)
    elif kind=='impulse':z[...,::4]+=30
    return z,v

@torch.no_grad()
def core_cpu():
    rows=[]
    for dt in (torch.float32,torch.float64):
      for n,A,G,B in ((64,1,1,1),(64,4,2,2),(624,16,4,1)):
        M=n//4 if n==64 else n//4
        bins=[list(range(i,n,4)) for i in range(G)]
        settings=dict(n=n,bins=bins,cp=5 if n==64 else 44,times=(torch.arange(14)-6.5)/9,
                      paths=4 if n==64 else 20,margin=2 if n==64 else 12,doppler_limit=.102,
                      num_rows=1 if A<=4 else 4,num_cols=A if A<=4 else 4,dtype=dt,device='cpu')
        ref=reference.DelayDopplerCore(**settings);new=candidate.DelayDopplerCore(**settings)
        new.record_paths=True;ref.record_paths=True
        for kind in ('random','zero','noiseless','impulse'):
            z,v=make_inputs(ref,B,7711,kind)
            before=tensor_hash(z,v)
            expected=ref(z,v);old_paths=ref.last_paths
            new.record_refinement_energy=True
            for policy in ('conditional','always'):
                new.always_half_step=(policy=='always')
                actual=new(z,v);m=metric(expected,actual)
                residual=torch.stack(new.refinement_energy)
                assert torch.isfinite(residual).all() and (residual[1:]<=residual[:-1]).all()
                assert all(byte_equal(x,y) for x,y in zip(old_paths,new.last_paths)), 'path mismatch'
                assert strict(expected,actual), f'core mismatch {settings} {kind} {policy}: {m}'
                assert before==tensor_hash(z,v),'inputs mutated'
                rows.append(dict(n=n,antennas=A,streams=G,batch=B,dtype=str(dt),kind=kind,
                 policy=policy,per_stream_residual_nonincrease=True,paths_bitwise_equal=True,**m))
    return rows

@torch.no_grad()
def full_cpu():
    rows=[];profile=None
    for speed in (3,30,60):
        cfg=dataclasses.replace(umi_3gpp_config,device='cpu',ue_speed=speed/3.6,batch_size=1)
        grid,system=setup(cfg)
        r=make('corrected',grid,'cpu');c=make('candidate_eager',grid,'cpu')
        for ebno in (5,15):
            _,y,h,no=draw(system,cfg,ebno,916000+speed*100+ebno)
            before=tensor_hash(y,no)
            ref=r(y,no)
            for policy in ('conditional','always'):
                c.core.always_half_step=policy=='always'
                out=c(y,no);m=metric(ref,out)
                assert strict(ref,out),f'wrapper mismatch at {speed}/{ebno}/{policy}: {m}'
                assert before==tensor_hash(y,no)
                nmse=lambda x:float(10*torch.log10((x-h).abs().square().sum()/h.abs().square().sum()))
                rows.append(dict(speed=speed,ebno=ebno,batch=1,policy=policy,input_sha=before,
                    nmse_db=nmse(out[0]),reference_nmse_db=nmse(ref[0]),**m))
            if speed==60 and ebno==15:
                c.core.always_half_step=False;c.core.record_stages=True
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    c(y,no)
                c.core.record_stages=False
                events=prof.key_averages()
                profile={'stages_cpu_ms':{e.key:e.cpu_time_total/1000 for e in events if e.key.startswith('SDDE::')},
                  'top_cpu_ops':[{'op':e.key,'self_ms':e.self_cpu_time_total/1000,'count':e.count}
                        for e in sorted(events,key=lambda e:e.self_cpu_time_total,reverse=True)[:15]]}
    # Gate stress control with prospective lower gate threshold and corrupted observations.
    # These are test-only settings, not a changed default or benchmark result.
    a=make('corrected',grid,'cpu',{'gate_limit':1.0})
    b=make('candidate_eager',grid,'cpu',{'gate_limit':1.0})
    observed={'reference':0,'candidate':0}
    def hook(name):
        def count(*unused): observed[name]+=1
        return count
    h1=a.compact.register_forward_hook(hook('reference'));h2=b.compact.register_forward_hook(hook('candidate'))
    yy=y.clone();yy[...,::7]+=40
    before=tensor_hash(yy,no)
    expected=a(yy,no)
    stress=[]
    for policy in ('conditional','always'):
        b.core.always_half_step=policy=='always';actual=b(yy,no)
        assert strict(expected,actual),'fallback stress mismatch'
        assert before==tensor_hash(yy,no),'stress inputs mutated'
        stress.append(dict(kind='gate_limit_1_periodic_impulse',policy=policy,**metric(expected,actual)))
    h1.remove();h2.remove()
    assert observed=={'reference':1,'candidate':2},f'fallback not invoked as expected: {observed}'
    return rows,profile,stress,observed

@torch.no_grad()
def gpu_test(method,batch,round_id,calls,inputs_count,outdir):
    device='cuda:0';assert torch.cuda.is_available()
    torch.cuda.set_device(0)
    cfg=dataclasses.replace(umi_3gpp_config,device=device,batch_size=batch,ue_speed=60/3.6)
    grid,system=setup(cfg)
    inputs=[];hashes=[]
    for k in range(inputs_count):
        _,y,h,no=draw(system,cfg,15.,927000+1000*round_id+k)
        inputs.append((y,no));hashes.append(tensor_hash(y,no))
    del system,h,_;gc.collect();torch.cuda.empty_cache()
    est=make(method,grid,device);parity=[];extra_parity=[]
    if method=='corrected':
        assert strict(est(*inputs[0]),est(*inputs[0])), 'reference repeat not byte-exact; resolve nondeterminism first'
    if method=='rkhs_lin':
        metric(est(*inputs[0]),est(*inputs[0]))  # finite, nonnegative; no exactness claim for competitor
    if method.startswith('candidate') or method.startswith('pursuit_graph'):
        ref=make('corrected',grid,device)
        for inp in inputs:
            expected=ref(*inp)
            if not strict(expected,ref(*inp)):
                raise RuntimeError('Reference is not byte-exact on identical repeated input; cannot establish strict parity')
            actual=est(*inp);parity.append(metric(expected,actual))
            if not strict(expected,actual):
                raise RuntimeError(f'Exact output parity failed; candidate not eligible: {parity[-1]}')
            del expected,actual
        # Test replay with restored first input AFTER cycling distinct inputs.
        assert strict(ref(*inputs[0]),est(*inputs[0])), 'graph replay stale-input mismatch'
        if round_id==0:
            for sp in (3,30,60):
                cc=dataclasses.replace(cfg,ue_speed=sp/3.6)
                _,ss=setup(cc)
                for eb in (5,15):
                    _,yy,hh,nn=draw(ss,cc,eb,929000+sp*100+eb)
                    before=tensor_hash(yy,nn);rr=ref(yy,nn);oo=est(yy,nn)
                    assert strict(rr,ref(yy,nn)), 'reference nondeterminism in six-condition check'
                    assert strict(rr,oo), f'parity failed at {sp} km/h/{eb} dB'
                    assert before==tensor_hash(yy,nn), 'inputs mutated'
                    extra_parity.append(dict(speed_kmh=sp,ebno_db=eb,input_sha=before,**metric(rr,oo)))
                    del yy,hh,nn,rr,oo,_
                del ss
        if method.startswith('pursuit_graph'):
            assert getattr(est.core,'_pursuit_graph',None) is not None,'graph not captured'
        del ref;gc.collect();torch.cuda.empty_cache()
    # All timing uses warmed, synchronized wall clock and CUDA events.
    for i in range(5):est(*inputs[i%len(inputs)])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated=torch.cuda.memory_allocated()
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    wall=[];event=[]
    for i in range(calls):
        inp=inputs[i%len(inputs)]
        torch.cuda.synchronize()
        t=time.perf_counter();a.record()
        result=est(*inp)
        b.record();torch.cuda.synchronize()
        wall.append((time.perf_counter()-t)*1000);event.append(a.elapsed_time(b))
        del result
    assert hashes==[tensor_hash(*inp) for inp in inputs], 'inputs mutated'
    q=lambda x:np.percentile(x,[50,95,99,100]).tolist()
    return {'status':'PASS','method':method,'batch':batch,'round':round_id,
            'device':torch.cuda.get_device_name(0),'torch':torch.__version__,
            'inputs_sha256':hashes,'strict_parity':parity,'six_condition_parity':extra_parity,
            'graph_captured':bool(getattr(getattr(est,'core',None),'_pursuit_graph',None)),
            'wall_ms_p50_p95_p99_max':q(wall),'event_ms_p50_p95_p99_max':q(event),
            'wall_samples_ms':wall,'event_samples_ms':event,
            'allocated_before_mib':allocated/2**20,'peak_allocated_mib':torch.cuda.max_memory_allocated()/2**20,
            'peak_reserved_mib':torch.cuda.max_memory_reserved()/2**20,
            'incremental_peak_allocated_mib':(torch.cuda.max_memory_allocated()-allocated)/2**20}

@torch.no_grad()
def gpu_profile(outdir,batch):
    cfg=dataclasses.replace(umi_3gpp_config,device='cuda:0',batch_size=batch,ue_speed=60/3.6)
    grid,system=setup(cfg);_,y,_,no=draw(system,cfg,15.,928000)
    est=make('candidate_eager',grid,'cuda:0')
    for _ in range(5):est(y,no)
    torch.cuda.synchronize();est.core.record_stages=True
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        est(y,no);torch.cuda.synchronize()
    outdir.mkdir(parents=True,exist_ok=True);prof.export_chrome_trace(str(outdir/f'gpu_trace_b{batch}.json'))
    return {'status':'PASS','scope':'diagnostic only, not timed benchmark',
        'stages':[{'stage':e.key,'cpu_inclusive_ms':e.cpu_time_total/1000,
          'device_inclusive_ms':getattr(e,'device_time_total',0)/1000} for e in prof.key_averages() if e.key.startswith('SDDE::')]}

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['cpu','gpu','gpu-profile'],required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--method',choices=METHODS,default='corrected')
    p.add_argument('--batch',type=int,default=1);p.add_argument('--round',type=int,default=0)
    p.add_argument('--calls',type=int,default=100);p.add_argument('--inputs',type=int,default=8)
    args=p.parse_args();torch.set_num_threads(2);args.out.mkdir(parents=True,exist_ok=True)
    if args.mode=='cpu':
        core=core_cpu();print('core comparisons passed:',len(core),flush=True)
        full,prof,stress,observed=full_cpu();print('full receiver comparisons passed:',len(full),'; gate stress:',len(stress),flush=True)
        result=dict(status='PASS',torch=torch.__version__,core=core,full_receiver=full,gate_stress=stress,gate_invocations=observed,profile=prof,source=identity(),script_sha=sha(__file__))
        atomic_json(args.out/'cpu_audit.json',result);return
    if args.mode=='gpu-profile':
        result=gpu_profile(args.out,args.batch);atomic_json(args.out/f'gpu_stage_profile_b{args.batch}.json',result);return
    dest=args.out/f'{args.method}_b{args.batch}_r{args.round}.json'
    params=dict(method=args.method,batch=args.batch,round=args.round,calls=args.calls,inputs=args.inputs,identity=identity(),script_sha=sha(__file__), gpu_identity=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,name,driver_version','--format=csv,noheader'],text=True).strip())
    if dest.exists():
        old=json.loads(dest.read_text())
        if old.get('params')!=params:raise RuntimeError('Existing checkpoint fingerprint differs: '+str(dest))
        if old.get('status')=='PASS':print('Reused',dest,flush=True);return
    try:
        result=gpu_test(args.method,args.batch,args.round,args.calls,args.inputs,args.out)
    except Exception as e:
        result=dict(status='FAIL',method=args.method,batch=args.batch,round=args.round,error=str(e),traceback=traceback.format_exc())
        print(result['traceback'],flush=True)
    result['params']=params;atomic_json(dest,result)
    print(args.method,args.batch,args.round,result['status'],result.get('wall_ms_p50_p95_p99_max'),flush=True)

if __name__=='__main__':main()
