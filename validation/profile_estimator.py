"""Isolated estimator benchmark, identical pre-generated inputs; no LDPC or channel-generation timing."""
import argparse, dataclasses, gc, json, random, subprocess, threading, time, platform
from pathlib import Path
import numpy as np, torch
from paired_benchmark import (identity,atomic_json,digest,covariances,setup,draw,factory,umi_3gpp_config)
def sync(device):
    if device.startswith('cuda'):torch.cuda.synchronize()
def gpu_text():
    try:return subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,clocks.sm,temperature.gpu,power.limit,memory.total,utilization.gpu','--format=csv'],text=True).strip()
    except Exception:return None
def power():
    return float(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=power.draw','--format=csv,noheader,nounits'],text=True,timeout=3).strip())
def bench(est,inputs,device,warm,repeat,min_seconds):
    gpu=device.startswith('cuda');wall=[];ev=[];p=[];telemetry=[];stop=threading.Event()
    def sample():
        while not stop.is_set():
            try:
                raw=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=power.draw,utilization.gpu,clocks.sm,temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=3).strip().split(',')
                ts=time.perf_counter();p.append((ts,float(raw[0])))
                telemetry.append({'t':ts,'utilization_percent':raw[1].strip(),'clock_sm_mhz':raw[2].strip(),'temperature_c':raw[3].strip()})
            except Exception:pass
            stop.wait(.1)
    with torch.no_grad():
        for i in range(warm):est(*inputs[i%len(inputs)])
        sync(device)
        alloc=torch.cuda.memory_allocated() if gpu else None
        if gpu:torch.cuda.reset_peak_memory_stats()
        worker=threading.Thread(target=sample,daemon=True)
        if gpu:worker.start()
        start=time.perf_counter();i=0
        try:
            while i<repeat or time.perf_counter()-start<min_seconds:
                inp=inputs[i%len(inputs)]
                sync(device);t0=time.perf_counter()
                if gpu:
                    a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True);a.record()
                h,v=est(*inp)
                if gpu:b.record()
                sync(device);wall.append((time.perf_counter()-t0)*1000)
                if gpu:ev.append(a.elapsed_time(b))
                del h,v;i+=1
        finally:
            end=time.perf_counter();stop.set()
            if gpu:worker.join()
    p=np.array([x for x in p if start<=x[0]<=end])
    integ=float(np.trapezoid(p[:,1],p[:,0])) if len(p)>1 else None
    coverage=float((p[-1,0]-p[0,0])/(end-start)) if len(p)>1 else 0.
    # Do not present short, poorly covered board measurements as precise energies.
    q=lambda x:np.percentile(x,[50,95,99,100]).tolist()
    return dict(calls=i,host_ms_p50_p95_p99_max=q(wall),cuda_event_ms_p50_p95_p99_max=q(ev) if ev else None,
        latencies_ms=wall,cuda_event_samples_ms=ev,wall_seconds=end-start,
        peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if gpu else None,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if gpu else None,
        extra_allocated_mib=(torch.cuda.max_memory_allocated()-alloc)/2**20 if gpu else None,
        power_trace=p.tolist(),telemetry=[x for x in telemetry if start<=x['t']<=end],sample_coverage=coverage,
        sampled_board_energy_j=integ,sampled_board_energy_per_realization_j=integ/(i*inputs[0][0].shape[0]) if integ is not None and coverage>=.9 else None)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--methods',default='frozen,corrected,no_cov,euclidean,rkhs_avg,rkhs_lin,ls,lmmse,dft_ls,grid_omp')
    p.add_argument('--batch-sizes',default='1,4');p.add_argument('--rounds',type=int,default=3);p.add_argument('--calls',type=int,default=100)
    p.add_argument('--min-seconds',type=float,default=10);p.add_argument('--cov-batches',type=int,default=128);a=p.parse_args()
    torch.set_num_threads(2);ident=identity()
    meta={'identity':ident,'cpu':platform.processor(),'cpu_model':next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown'),
          'threads':torch.get_num_threads(),'gpu_before':gpu_text(),'profile_scope':'estimator(y,no) only; CUDA event and synchronized wall time; no input acquisition/coding/decoder',
          'methods':a.methods,'batch_sizes':a.batch_sizes,'rounds':a.rounds,'calls':a.calls,'min_seconds':a.min_seconds,'cov_batches':a.cov_batches}
    a.out.mkdir(parents=True,exist_ok=True); path=a.out/f'profile_{digest(meta)[:16]}.json'
    rows=[]
    for batch in map(int,a.batch_sizes.split(',')):
        cfg=dataclasses.replace(umi_3gpp_config,device=a.device,batch_size=batch,ue_speed=60/3.6)
        grid,system=setup(cfg)
        inp=[]
        for k in range(4):
            _,y,_,no=draw(system,cfg,15,840000+k);inp.append((y,no))
        cov,_=covariances(dataclasses.replace(cfg,batch_size=4),a.out,ident,a.cov_batches) if 'lmmse' in a.methods.split(',') else (None,None)
        del system;gc.collect()
        for rd in range(a.rounds):
            order=a.methods.split(',');random.Random(4242+rd).shuffle(order)
            for m in order:
                est=factory(m,grid,a.device,cov)
                row=bench(est,inp,a.device,5,a.calls,a.min_seconds);row.update(method=m,batch_size=batch,round=rd,device=a.device,gpu_after=gpu_text())
                rows.append(row);atomic_json(path,{'metadata':meta,'rows':rows})
                print(m,batch,rd,row['host_ms_p50_p95_p99_max'],row['sampled_board_energy_per_realization_j'],flush=True)
                del est;gc.collect()
                if a.device.startswith('cuda'):torch.cuda.empty_cache()
    print('Saved',path)
if __name__=='__main__':main()
