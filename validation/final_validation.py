"""Sealed follow-up. Every batch is persisted and all methods are paired.
Full mode only on CUDA; smoke can run CPU, never labeled full evidence."""
import argparse,dataclasses,gc,json,math,random,sys,time
from pathlib import Path
import numpy as np
import torch
import paired_benchmark as pb
from reviewer_followup import corruption,calc_cal
from latency_audit import make as latency_make,metric,strict
from profile_estimator import bench,gpu_text
from offgrid_baseline import OffgridSOMP
from guarded_receiver import GuardedReceiver
CONDS=[(v,e) for v in (3,30,60) for e in (5,15)]
RC=[(v,e) for v in (3,60) for e in (5,15)]
KINDS=['clean','impulse1','impulse5','pilot_burst','pilot_phase','pilot_array_mismatch']
# New namespaces; selected RKHS and grid knobs from previous sealed development, not test.
OFF_OPTIONS=[dict(paths=p,doppler_limit=d,steps=s,damping=.01) for p in (12,20,24) for d in (.102,.15) for s in (2,4)]
GUARDS=[{'guard_sigma':z,'guard_fraction':f} for z in (16.,25.,36.) for f in (.005,.01,.025)]
RK_TUNED={'lambda_scale':58.3,'sparse_num_iter':30,'debias_num_iter':20}
GRID_TUNED={'paths':24,'doppler_limit':.15}
ROOT=Path(__file__).resolve().parent
def cfg(dev,b,v):return dataclasses.replace(pb.umi_3gpp_config,device=dev,batch_size=b,ue_speed=v/3.6)
def ident():
    z=pb.identity();z['closure_runner_sha256']=pb.sha(__file__)
    z['validation_sources']={p.name:pb.sha(p) for p in ROOT.glob('*.py')}
    return z
def clear():
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
def make(m,g,dev,off=None,guard=None,cov=None):
    if m=='gc':
        return latency_make('pursuit_graph_conditional' if dev.startswith('cuda') else 'candidate_conditional',g,dev)
    if m=='offgrid':
        kw=dict(off or {});steps=kw.pop('steps',3);dam=kw.pop('damping',.01)
        est=pb.factory('corrected',g,dev,overrides=kw)
        est.core=OffgridSOMP(est.core,steps=steps,damping=dam);est.audit_disable_fallback=True
        # Wrapper calls core; no fallback, but computes original gate for interface.
        return est
    if m=='guarded':
        return GuardedReceiver(g,**pb.SDDE,**(guard or {}),device=dev,precision='single')
    if m=='rkhs_lin_tuned':return pb.factory('rkhs_lin',g,dev,overrides=RK_TUNED)
    if m=='grid_omp_tuned':return pb.factory('grid_omp',g,dev,overrides=GRID_TUNED)
    return pb.factory(m,g,dev,cov)
def root_for(a,stage,extra):
    meta={'identity':ident(),'scope':stage,'smoke':a.smoke,'parameters':extra,'device':a.device}
    fp=pb.digest(meta)
    root=a.out/stage/fp;root.mkdir(parents=True,exist_ok=True);pb.atomic_json(root/'manifest.json',meta)
    return root,fp
def load_npz(p,fp,names):
    with np.load(p,allow_pickle=False) as z:
        assert str(z['fingerprint'])==fp and list(z['methods'])==list(names)
        return {k:z[k].copy() for k in z.files}
def get_seeds(base,ci,batches,groups):
    return [(base+g*10000+ci*1000+i,g) for g in range(groups) for i in range(batches)]
@torch.no_grad()
def tune_off(a):
    choices=OFF_OPTIONS[:2] if a.smoke else OFF_OPTIONS
    conds=RC[:1] if a.smoke else RC;b=1 if a.smoke else 4;nb=1 if a.smoke else 16
    root,fp=root_for(a,'offgrid_development',{'candidates':choices,'conditions':conds,'batch':b,'batches':nb,'seed_base':1600000})
    target=root/'selection.json'
    if target.exists():return json.loads(target.read_text())
    sums=np.zeros((len(choices),2));hashes=[]
    for ci,(sp,eb) in enumerate(conds):
        g,sys=pb.setup(cfg(a.device,b,sp))
        # draw one batch at a time; retain CPU inputs so no method sees different data.
        data=[]
        for q in range(nb):
            inp=tuple(x.cpu().clone() for x in pb.draw(sys,cfg(a.device,b,sp),eb,1600000+ci*1000+q))
            data.append(inp);hashes.append(pb.tensor_hash(*inp))
        del sys;clear()
        for i,choice in enumerate(choices):
            p=root/f'c{ci}_choice{i}.npz'
            if p.exists():
                z=load_npz(p,fp,['offgrid']); assert z['input_hashes'].tolist()==hashes[-nb:]
                sums[i]+=z['sums'];continue
            est=make('offgrid',g,a.device,off=choice);vals=np.zeros(2)
            for inp in data:
                _,y,h,no=(x.to(a.device,copy=True) for x in inp);hh,e=est(y,no)
                vals += [float((hh-h).abs().square().sum()),float(h.abs().square().sum())]
                assert torch.isfinite(hh).all() and torch.isfinite(e).all() and (e>=0).all()
            sums[i]+=vals;pb.atomic_npz(p,fingerprint=fp,methods=np.array(['offgrid']),sums=vals,input_hashes=np.array(hashes[-nb:]))
            del est;clear();print('OFFGRID DEV',sp,eb,i,flush=True)
        del data,g;clear()
    scores=10*np.log10(sums[:,0]/sums[:,1]);winner=int(np.argmin(scores))
    r={'fingerprint':fp,'choices':choices,'scores_db':scores.tolist(),'selected':choices[winner],'winner_index':winner,'development_only':True,'input_hashes':hashes}
    pb.atomic_json(target,r);return r
def native_compare(ref,actual):
    a=metric(ref,actual)
    return [int(a['channel']['bitwise_equal']),int(a['variance']['bitwise_equal']),a['channel']['max_abs'],a['variance']['max_abs']]
@torch.no_grad()
def accuracy(a):
    selection=tune_off(a);off=selection['selected'];names=['corrected','gc','rkhs_lin','rkhs_lin_tuned','grid_omp_tuned','offgrid','ls','lmmse']
    if a.smoke:names=['corrected','gc','offgrid','ls']
    b=1 if a.smoke else 4;ng=1 if a.smoke else 7;nb=1 if a.smoke else 27
    conds=CONDS[:1] if a.smoke else CONDS
    root,fp=root_for(a,'full_coded_link',{'methods':names,'offgrid':selection,'conditions':conds,'batch':b,'groups':ng,'batches_per_group':nb,'seed_base':1700000})
    reports=[];parities=[]
    for ci,(sp,eb) in enumerate(conds):
        c=cfg(a.device,b,sp);g,sys=pb.setup(c)
        cov,_=pb.covariances(c,root,ident(),128) if 'lmmse' in names else (None,None)
        es={m:make(m,g,a.device,off=off,cov=cov) for m in names};rows=[];ps=[];hashes=[];groups=[]
        for seed,grp in get_seeds(1700000,ci,nb,ng):
            p=root/f'{sp}_{eb}_{seed}.npz'
            # The already completed record is immutable and validated on resume.
            if p.exists():
                z=load_npz(p,fp,names);rows.append(z['stats']);ps.append(z['parity']);hashes.append(str(z['input_sha']));groups.append(grp);continue
            bits,y,h,no=pb.draw(sys,c,eb,seed);ih=pb.tensor_hash(bits,y,h,no);vals=[];ref=None;refbh=None;pair=None
            for m,est in es.items():
                hh,v=est(y,no)
                bh=sys._detect_and_decode(y,hh,v,no,b)
                vals.append(pb.score(hh,v,h,bits,bh))
                if m=='corrected':ref=(hh,v);refbh=bh
                elif m=='gc':
                    pair=native_compare(ref,(hh,v))+[int(torch.equal(refbh,bh)),int(bool(getattr(est.core,'_pursuit_graph',None)))]
                    if a.device.startswith('cuda') and not pair[-1]:raise RuntimeError('GC graph was not captured')
                assert pb.tensor_hash(bits,y,h,no)==ih
            stats=np.stack(vals);pair=np.asarray(pair,float)
            pb.atomic_npz(p,stats=stats,parity=pair,fingerprint=fp,methods=np.array(names),input_sha=ih)
            rows.append(stats);ps.append(pair);hashes.append(ih);groups.append(grp)
            if len(rows)%10==0:print('LINK',sp,eb,len(rows),flush=True)
            del bits,y,h,no,ref,refbh
        assert len(set(hashes))==len(hashes)
        arr=np.stack(rows,axis=1);ps=np.stack(ps);gg=np.asarray(groups)
        eta=c.num_bits_per_symbol*c.coderate*int(g.num_data_symbols)/(g.num_ofdm_symbols*g.num_effective_subcarriers)*c.num_ue*c.num_streams_per_tx
        summary=pb.summarize(arr,names,float(eta))
        # Recompute bootstrap over the seven groups, plus exact all-batch parity.
        group_stat=np.stack([arr[:,gg==k].sum((1,3)) for k in range(ng)],axis=1)
        ii=np.random.default_rng(117).integers(0,ng,(5000,ng))
        for i,row in enumerate(summary):
            contrast=10*np.log10(group_stat[i,ii,0].sum(1)/group_stat[0,ii,0].sum(1))
            row['group_ci_db']=np.quantile(contrast,[.025,.975]).tolist()
        parity={'batches':len(ps),'channel_exact':int(ps[:,0].sum()),'variance_exact':int(ps[:,1].sum()),'decoded_exact':int(ps[:,4].sum()),'graph_captured':int(ps[:,5].sum()),'max_h_abs':float(ps[:,2].max()),'max_v_abs':float(ps[:,3].max())}
        reports.append(dict(speed_kmh=sp,ebno_db=eb,realizations=len(rows)*b,methods=summary,parity=parity));parities.append(parity)
        pb.atomic_json(root/'summary.json',{'fingerprint':fp,'smoke':a.smoke,'complete':len(reports)==len(conds),'rows':reports,'strict_parity_all':all(x['batches']==x['channel_exact']==x['variance_exact']==x['decoded_exact']==x['graph_captured'] for x in parities)})
        del es,sys,g;clear()
    return root
@torch.no_grad()
def robust(a):
    # Gate hyperparameters selected on development only, with a locked clean tolerance.
    conds=RC[:1] if a.smoke else RC;kinds=KINDS[:2] if a.smoke else KINDS
    b=1 if a.smoke else 4;nd=1 if a.smoke else 8;nc=1 if a.smoke else 16;nt=1 if a.smoke else 32
    opts=GUARDS[:2] if a.smoke else GUARDS
    root,fp=root_for(a,'robustness',{'conditions':conds,'kinds':kinds,'guard_candidates':opts,'dev_batches':nd,'cal_batches':nc,'test_batches':nt,'batch':b,'seed_ranges':[1800000,1900000,2000000],'clean_guard_tolerance_db':.1})
    selpath=root/'guard_selection.json'
    if selpath.exists():sel=json.loads(selpath.read_text())
    else:
        ds=np.zeros((len(opts)+1,2,2));records=[]
        for ci,(sp,eb) in enumerate(conds):
            c=cfg(a.device,b,sp);g,sys=pb.setup(c)
            es=[make('corrected',g,a.device)]+[make('guarded',g,a.device,guard=k) for k in opts]
            for q in range(nd):
                bits,y,h,no=pb.draw(sys,c,eb,1800000+ci*1000+q)
                for ki,kind in enumerate(kinds):
                    yy=corruption(y,no,c,kind,2100000+ci*1000+q+ki*10000);ih=pb.tensor_hash(yy,no,h);row=[]
                    for est in es:
                        hh,v=est(yy,no);row.append([float((hh-h).abs().square().sum()),float(h.abs().square().sum())])
                    ds[:,int(ki>0),:]+=np.array(row);records.append({'condition':[sp,eb],'kind':kind,'seed':q,'hash':ih,'sums':row})
            del es,sys,g;clear();print('GUARD DEV',sp,eb,flush=True)
        clean=10*np.log10(ds[:,0,0]/ds[:,0,1]);corr=10*np.log10(ds[:,1,0]/ds[:,1,1])
        eligible=[i for i in range(1,len(opts)+1) if clean[i]-clean[0]<=.1]
        winner=min(eligible,key=lambda i:corr[i]) if eligible else None
        sel={'selected':opts[winner-1] if winner else None,'eligible':eligible,'scores_clean_db':clean.tolist(),'scores_corrupt_db':corr.tolist(),'opts':opts,'development_records':records,
             'development_only':True,'status':'candidate selected' if winner else 'NO_ELIGIBLE_GUARD'}
        pb.atomic_json(selpath,sel)
    # Even if no guard is eligible, run the prespecified default as an explicitly exploratory candidate.
    opt=sel['selected'] or {'guard_sigma':25.,'guard_fraction':.01}
    def var_features(est,v,no):
        # Per-stream observed anomaly flag; separate noise conditions fixed by protocol.
        flag=est.last_flag.reshape(v.shape[0],v.shape[1],1,v.shape[3],v.shape[4],1,1).expand_as(v)
        floor=torch.maximum(v,torch.as_tensor(.005,device=v.device)*no).clamp_min(1e-12)
        return floor,flag
    scales_path=root/'variance_calibration.json'
    if scales_path.exists():scales=json.loads(scales_path.read_text())['scales']
    else:
        totals={};records=[]
        for ci,(sp,eb) in enumerate(conds):
            c=cfg(a.device,b,sp);g,sys=pb.setup(c);est=make('guarded',g,a.device,guard=opt)
            for q in range(nc):
                _,y,h,no=pb.draw(sys,c,eb,1900000+ci*1000+q)
                for ki,kind in enumerate(kinds):
                    yy=corruption(y,no,c,kind,2200000+ci*1000+q+ki*10000)
                    hh,v=est(yy,no);vf,flag=var_features(est,v,no);er=(hh-h).abs().square()/vf
                    rr=np.array([[float(er[flag==bool(j)].sum()),int((flag==bool(j)).sum())] for j in (0,1)])
                    noise_key=format(float(no),'.8e')
                    totals.setdefault(noise_key,np.zeros((2,2)))
                    totals[noise_key]+=rr;records.append({'speed':sp,'ebno':eb,'kind':kind,'seed':q,'hash':pb.tensor_hash(yy,no,h),'sums':rr.tolist()})
            del est,sys,g;clear()
        scales={}
        for k,u in totals.items():
            pooled=u[:,0].sum()/max(1,u[:,1].sum())
            scales[k]=[float(np.clip(x/max(1,n) if n>=1000 else pooled,.1,100)) for x,n in u]
        pb.atomic_json(scales_path,{'scales':scales,'statistics':{k:v.tolist() for k,v in totals.items()},'records':records,'fit':'observed noise level (known receiver noise) and anomaly flag; bounded development NLL scales; floor 0.005*N0'})
    names=['corrected','no_fallback','guarded','guarded_calibrated','rkhs_lin_tuned','ls']
    reports=[]
    for ci,(sp,eb) in enumerate(conds):
        c=cfg(a.device,b,sp);g,sys=pb.setup(c);es={m:make(m,g,a.device,guard=opt) for m in names if m!='guarded_calibrated'}
        for ki,kind in enumerate(kinds):
            rs=[];rr=[]
            for q in range(nt):
                seed=2000000+ci*1000+q;p=root/f'{sp}_{eb}_{kind}_{seed}.npz'
                if p.exists():
                    z=load_npz(p,fp,names);rs.append(z['stats']);rr.append(z['cal']);continue
                bits,y,h,no=pb.draw(sys,c,eb,seed);y=corruption(y,no,c,kind,2300000+ci*1000+q+ki*10000);ih=pb.tensor_hash(bits,y,h,no)
                data=[];cal=[]
                for m in names:
                    if m=='guarded_calibrated':
                        # Reuse channel and variance from guarded output, no test labels.
                        hh,v=last
                        floor,flag=var_features(es['guarded'],v,no);s0,s1=scales[format(float(no),'.8e')]
                        v=floor*torch.where(flag,s1,s0)
                    else:
                        hh,v=es[m](y,no)
                        if m=='guarded':last=(hh,v)
                    bh=sys._detect_and_decode(y,hh,v,no,b);data.append(pb.score(hh,v,h,bits,bh));cal.append(calc_cal(hh,v,h))
                    assert pb.tensor_hash(bits,y,h,no)==ih
                arr=np.stack(data);cs=np.asarray(cal);pb.atomic_npz(p,methods=np.array(names),fingerprint=fp,stats=arr,cal=cs,input_sha=ih)
                rs.append(arr);rr.append(cs)
            stats=np.stack(rs,axis=1);cal=np.stack(rr).sum(0);eta=c.num_bits_per_symbol*c.coderate*int(g.num_data_symbols)/(g.num_ofdm_symbols*g.num_effective_subcarriers)*c.num_ue*c.num_streams_per_tx
            rows=pb.summarize(stats,names,float(eta))
            for i,row in enumerate(rows):row['nll']=float(math.log(math.pi)+(cal[i,2]+cal[i,3])/cal[i,4])
            reports.append({'speed_kmh':sp,'ebno_db':eb,'impairment':kind,'methods':rows,'realizations':b*nt})
            pb.atomic_json(root/'summary.json',{'fingerprint':fp,'smoke':a.smoke,'complete':len(reports)==len(conds)*len(kinds),'guard_selection_status':sel['status'],'guard':opt,'scales':scales,'rows':reports})
            print('ROBUST TEST',sp,eb,kind,flush=True)
        del es,sys,g;clear()
@torch.no_grad()
def profile(a):
    # Called once per method/round in an isolated process. GPU setup and graph capture
    # are timed separately from warmed estimator calls, never included in energy.
    m=a.method;b=a.batch;rd=a.round
    root,fp=root_for(a,'profile',{'batch':b,'round':rd,'method':m,'calls':100,'min_seconds':10,'input_seed_base':2400000,'scope':'context initialized; separate construction/cold first call; warm board energy'})
    p=root/'result.json'
    if p.exists():return
    c=cfg(a.device,b,60);g,sys=pb.setup(c);inputs=[]
    for i in range(16):
        _,y,_,no=pb.draw(sys,c,15,2400000+rd*10000+b*100+i);inputs.append((y,no))
    hashes=[pb.tensor_hash(*x) for x in inputs];del sys;clear()
    torch.cuda.synchronize();t=time.perf_counter();est=make(m,g,a.device);torch.cuda.synchronize();construct=(time.perf_counter()-t)*1000
    torch.cuda.reset_peak_memory_stats();t=time.perf_counter();hh,v=est(*inputs[0]);torch.cuda.synchronize();cold=(time.perf_counter()-t)*1000;del hh,v
    cold_mem=torch.cuda.max_memory_allocated()/2**20
    if m=='gc':assert getattr(est.core,'_pursuit_graph',None) is not None
    z=bench(est,inputs,a.device,5,100,10)
    assert hashes==[pb.tensor_hash(*x) for x in inputs]
    z.update(status='complete',method=m,batch=b,round=rd,input_hashes=hashes,construction_ms=construct,cold_first_call_ms=cold,cold_peak_allocated_mib=cold_mem,
             graph_captured=bool(getattr(getattr(est,'core',None),'_pursuit_graph',None)),gpu=gpu_text(),fingerprint=fp)
    pb.atomic_json(p,z);print('PROFILE',m,b,rd,z['host_ms_p50_p95_p99_max'],z['sampled_board_energy_per_realization_j'],flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=['offgrid','accuracy','robust','profile'],required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--smoke',action='store_true');p.add_argument('--method');p.add_argument('--batch',type=int,default=1);p.add_argument('--round',type=int,default=0)
    a=p.parse_args();torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    if not a.smoke and not torch.cuda.is_available():raise RuntimeError('Full validation requires GPU')
    if a.stage=='profile' and not torch.cuda.is_available():raise RuntimeError('GPU profile requires CUDA')
    {'offgrid':tune_off,'accuracy':accuracy,'robust':robust,'profile':profile}[a.stage](a)
if __name__=='__main__':main()
