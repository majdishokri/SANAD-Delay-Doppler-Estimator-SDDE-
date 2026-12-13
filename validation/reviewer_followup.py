"""New, prospective audit resolution protocol. Never overwrite historical experiments.
Development search shares inputs across all candidates. Default/tuned test methods
run in a single paired loop on fresh seeds. All results are new, not archived.
"""
import argparse, collections, dataclasses, gc, json, math, random, time, hashlib
from pathlib import Path
import numpy as np
import torch
import paired_benchmark as pb
from paired_benchmark import (atomic_json,atomic_npz,canonical,digest,sha,tensor_hash,
    setup,draw,factory,condition,covariances,umi_3gpp_config)
from profile_estimator import bench,gpu_text
SD=[
 {}, {'paths':8}, {'paths':12}, {'paths':16}, {'paths':24},
 {'doppler_limit':.075},{'doppler_limit':.15},{'doppler_limit':.125},
 {'paths':12,'doppler_limit':.15},{'paths':24,'doppler_limit':.15},
 {'paths':12,'refine_steps':2},{'paths':20,'refine_steps':4}]
RK=[
 {'lambda_scale':v} for v in [.5,5.,15.,30.,58.3,100.,200.,400.,800.]
]+[
 {'lambda_scale':58.3,'sparse_num_iter':30,'debias_num_iter':20},
 {'lambda_scale':200.,'sparse_num_iter':30,'debias_num_iter':20},
 {'lambda_scale':58.3,'sparse_num_iter':12,'debias_num_iter':10}]
GRID=[
 {}, {'paths':8},{'paths':12},{'paths':16},{'paths':24},
 {'doppler_limit':.075},{'doppler_limit':.125},{'doppler_limit':.15},
 {'oversample':4},{'oversample':16},{'paths':12,'doppler_limit':.15},
 {'paths':24,'doppler_limit':.15}]
CONDS=[(s,e) for s in (3,30,60) for e in (5,15)]
# Independently registered seed namespaces; no prior run seed ranges are reused.
DEV_BASE=880000
TEST_GROUPS=[910000+i*10000 for i in range(7)]
CAL_DEV=1000000
CAL_TEST=1100000
PROFILE_BASE=1200000

def identity():
 x=pb.identity()
 x['reviewer_followup_sha256']=sha(__file__)
 x['paired_runner_sha256']=sha(Path(pb.__file__))
 x['profile_runner_sha256']=sha(Path(__file__).with_name('profile_estimator.py'))
 return x

def clear(device):
 gc.collect()
 if device.startswith('cuda'): torch.cuda.empty_cache()

def cfg_for(device,batch,sp):
 return dataclasses.replace(umi_3gpp_config,device=device,batch_size=batch,ue_speed=sp/3.6)

def tune(a):
 cfg=cfg_for(a.device,a.batch_size,3); ident=identity()
 choices={'corrected':SD,'rkhs_lin':RK,'grid_omp':GRID}
 conds=[(3,5),(3,15),(60,5),(60,15)] if not a.smoke else [(60,15)]
 if a.smoke: choices={k:v[:2] for k,v in choices.items()}
 meta={'source':ident,'batch_size':a.batch_size,'conditions':conds,'candidates':choices,
       'development_seed_base':DEV_BASE,'batches_per_condition':a.dev_batches,'config':dataclasses.asdict(cfg),'smoke':a.smoke}
 key=digest(meta); root=a.out/'tuning'/key
 root.mkdir(parents=True,exist_ok=True); resultpath=root/'selection.json'
 if resultpath.exists():
  r=json.loads(resultpath.read_text());assert digest(r['metadata'])==key
  return key,r
 allrows=[]
 for ci,(sp,eb) in enumerate(conds):
  path=root/f'condition_{sp}_{eb}.npz'
  if path.exists():
   with np.load(path,allow_pickle=False) as z:
    assert str(z['fingerprint'])==key
    vals=z['statistics']; hashes=z['input_hashes'].tolist()
   assert vals.shape==(sum(map(len,choices.values())),a.dev_batches,2)
   assert np.isfinite(vals).all() and (vals>=0).all()
  else:
   c=cfg_for(a.device,a.batch_size,sp); grid,system=setup(c)
   # CPU materialization keeps the exact shared dev tensors without 24 simultaneous GPU models.
   inputs=[];hashes=[]
   for q in range(a.dev_batches):
    b,y,h,no=draw(system,c,eb,DEV_BASE+ci*1000+q)
    inp=tuple(t.detach().cpu().clone() for t in (b,y,h,no))
    hashes.append(tensor_hash(*inp));inputs.append(inp)
    del b,y,h,no
   del system;clear(a.device)
   vals=[]
   for method,params in choices.items():
    for kw in params:
     est=factory(method,grid,a.device,overrides=kw); row=[]
     for inp,ih in zip(inputs,hashes):
      b,y,h,no=(t.to(a.device,copy=True) for t in inp)
      assert tensor_hash(b,y,h,no)==ih
      with torch.no_grad(): hh,_=est(y,no)
      e=(hh-h).abs().square().sum().item(); d=h.abs().square().sum().item()
      assert math.isfinite(e) and math.isfinite(d) and d>0
      assert tensor_hash(b,y,h,no)==ih
      row.append([e,d]);del b,y,h,no,hh
     vals.append(row);del est;clear(a.device)
    print('DEV',sp,eb,method,flush=True)
   vals=np.array(vals,dtype=float)
   atomic_npz(path,statistics=vals,input_hashes=np.array(hashes),fingerprint=key)
   del inputs,grid;clear(a.device)
  allrows.append(vals)
 sums=np.stack(allrows).sum((0,2)); scores=10*np.log10(sums[:,0]/sums[:,1])
 selected={}; offset=0
 for name,opts in choices.items():
  ss=scores[offset:offset+len(opts)]; index=int(np.argmin(ss)); kw=opts[index]
  selected[name]={'selected':kw,'candidates':opts,'scores_db':ss.tolist(),
                  'search_boundary':bool(name=='rkhs_lin' and kw.get('lambda_scale')==max(x['lambda_scale'] for x in opts)),
                  'candidate_count':len(opts)}
  offset+=len(opts)
 r={'metadata':meta,'result':selected,'test_data_used':False,'scope':'global pooled development NMSE, not exhaustive tuning'}
 atomic_json(resultpath,r);return key,r

def cluster_report(folder,names,seeds,groups):
 # Exactly paired bootstrap over independently registered seed groups; report raw
 # group gains too. Seven groups are still modest, so treat these as sensitivity.
 rows=[]
 for seed in seeds:
  with np.load(folder/f'{seed}.npz',allow_pickle=False) as z:
   assert z['methods'].tolist()==names
   rows.append(z['stats'])
 x=np.stack(rows,axis=1).sum(-1) # M, batch records, statistics
 aa=np.stack([x[:,groups==g,:].sum(1) for g in np.unique(groups)],axis=1)
 ref=names.index('corrected'); rng=np.random.default_rng(723)
 ix=rng.integers(0,aa.shape[1],(5000,aa.shape[1]))
 out={}
 for i,m in enumerate(names):
  gain=10*np.log10(aa[i,ix,0].sum(1)/aa[ref,ix,0].sum(1))
  out[m]={'gain_seed_group_ci95_db':np.quantile(gain,[.025,.975]).tolist(),
          'individual_seed_group_gains_db':(10*np.log10(aa[i,:,0]/aa[ref,:,0])).tolist()}
 # Direct tuned vs default paired comparisons, relative to each estimator's own default.
 for d,t in [('corrected','corrected_tuned'),('rkhs_lin','rkhs_lin_tuned'),('grid_omp','grid_omp_tuned')]:
  if d not in names:continue
  i,k=names.index(d),names.index(t)
  g=10*np.log10(x[i,:,0].sum()/x[k,:,0].sum())
  draw=np.random.default_rng(924).integers(0,len(seeds),(5000,len(seeds)))
  v=10*np.log10(x[i,draw,0].sum(1)/x[k,draw,0].sum(1))
  out[t]['paired_gain_over_own_default_db']=float(g)
  out[t]['paired_gain_over_own_default_ci95_db']=np.quantile(v,[.025,.975]).tolist()
 return out

def accuracy(a):
 key,sel=tune(a);t=sel['result'];ident=identity()
 ident['tuning_fingerprint']=key
 names=['frozen','corrected','corrected_tuned','rkhs_avg','rkhs_lin','rkhs_lin_tuned','ls','lmmse','dft_ls','grid_omp','grid_omp_tuned','no_cov','euclidean']
 if a.smoke:names=['corrected','corrected_tuned','rkhs_lin','rkhs_lin_tuned','ls','no_cov','grid_omp','grid_omp_tuned']
 overrides={'corrected_tuned':t['corrected']['selected'],'rkhs_lin_tuned':t['rkhs_lin']['selected'],'grid_omp_tuned':t['grid_omp']['selected']}
 conds=[(60,15)] if a.smoke else CONDS
 ng=2 if a.smoke else 7
 root=a.out/'paired_fresh'; root.mkdir(parents=True,exist_ok=True)
 allrows=[];cluster=[]
 for ci,(sp,eb) in enumerate(conds):
  seeds=[g+ci*1000+i for g in TEST_GROUPS[:ng] for i in range(a.test_batches)]
  groups=np.repeat(np.arange(ng),a.test_batches)
  c=cfg_for(a.device,a.batch_size,sp)
  r=condition(c,sp,eb,names,seeds,root,ident,a.cov_batches,overrides,False)
  # Every record contains all names and exactly one shared input hash.
  folder=root/'checkpoints'/r[0]['fingerprint']
  hashes=[]
  for seed in seeds:
   with np.load(folder/f'{seed}.npz',allow_pickle=False) as z:
    assert z['methods'].tolist()==names
    hashes.append(str(z['input_sha256']))
  assert len(set(hashes))==len(seeds)
  allrows.extend(r)
  cluster.append({'speed_kmh':sp,'ebno_db':eb,'seed_groups':TEST_GROUPS[:ng],
                  'batches_per_group':a.test_batches,'fingerprint':r[0]['fingerprint'],'results':cluster_report(folder,names,seeds,groups)})
  atomic_json(root/'complete_summary.json',{'source':ident,'methods':names,'tuned':overrides,
    'scope':'shared input, independent new seeds; exploratory multiplicity; no prior result replacement',
    'rows':allrows,'seed_group_sensitivity':cluster,'smoke':a.smoke,'complete':len(cluster)==len(conds)})
 return key

def corruption(y,no,c,kind,seed):
 # Controlled diagonal received-grid impairments, not physically sampled CFO/ICI.
 gen=torch.Generator(device=c.device).manual_seed(seed)
 y=y.clone(); ps=list(c.pilot_ofdm_symbol_indices); r=y[...,ps,:].clone()
 if kind=='clean':return y
 if kind in ('impulse1','impulse5'):
  rate,amp=(.01,5.) if kind=='impulse1' else (.05,10.)
  mask=torch.rand(r.shape,device=c.device,generator=gen)<rate
  r=r+mask*amp*torch.sqrt(no)*torch.randn(r.shape,device=c.device,generator=gen,dtype=r.dtype)
 elif kind=='pilot_burst':
  n=r.shape[-1]; start=int(torch.randint(0,n-n//8+1,(1,),generator=gen,device=c.device).item())
  sl=r[...,start:start+n//8]
  r[...,start:start+n//8]=sl+10*torch.sqrt(no)*torch.randn(sl.shape,device=c.device,generator=gen,dtype=r.dtype)
 elif kind=='pilot_phase':
  # One independently selected phase disturbance per Rx antenna and epoch, ~10 degrees RMS.
  shape=tuple(r.shape[:-1])+(1,)
  phase=torch.randn(shape,device=c.device,generator=gen)*math.radians(10)
  r=r*torch.exp(1j*phase)
 elif kind=='pilot_array_mismatch':
  # Receiver pilot/data mismatch: independent per-element 0.5 dB and 5° perturbations,
  # same across both pilot symbols; data and original truth remain unmodified.
  shape=tuple(r.shape[:-2])+(1,1)
  amp=10**(torch.randn(shape,device=c.device,generator=gen)*.5/20)
  phase=torch.randn(shape,device=c.device,generator=gen)*math.radians(5)
  r=r*amp*torch.exp(1j*phase)
 else:raise ValueError(kind)
 y[...,ps,:]=r
 return y

def calc_cal(hh,v,h):
 e=(hh-h).abs().square();v=torch.broadcast_to(v,e.shape).clamp_min(1e-12)
 # sufficient statistics: moment ratio, NLL optimizer, log variance, counts
 return [float(e.sum()),float(v.sum()),float((e/v).sum()),float(v.log().sum()),e.numel()]
def reliability(hh,v,h):
 e=(hh-h).abs().square().reshape(-1);v=torch.broadcast_to(v,hh.shape).clamp_min(1e-12).reshape(-1)
 ix=torch.bucketize(torch.log10(v),torch.tensor([-8.,-7.,-6.,-5.,-4.,-3.,-2.,-1.,0.,1.,2.],device=v.device))
 ret=[]
 for k in range(12):
  mask=ix==k
  ret.append([int(mask.sum()),float(v[mask].sum()),float(e[mask].sum())])
 return ret
def calibration(a):
 ident=identity();root=a.out/'reliability';root.mkdir(parents=True,exist_ok=True)
 names=['corrected','no_variance','no_fallback','huber1','no_cov','euclidean','no_upa','fixed_damping','ls','rkhs_lin','rkhs_avg','dft_ls','grid_omp','lmmse']
 if a.smoke:names=['corrected','no_cov','ls','rkhs_lin']
 conds=[(60,15)] if a.smoke else [(3,5),(3,15),(60,5),(60,15)]
 kinds=['clean','impulse1'] if a.smoke else ['clean','impulse1','impulse5','pilot_burst','pilot_phase','pilot_array_mismatch']
 cfg0=cfg_for(a.device,a.batch_size,3)
 meta={'source':ident,'methods':names,'conditions':conds,'kinds':kinds,'dev_seed_base':CAL_DEV,'test_seed_base':CAL_TEST,
 'dev_batches':a.cal_batches,'test_batches':a.cal_batches,'config':dataclasses.asdict(cfg0),'cov_batches':a.cov_batches,
 'fixed_scale_rule':'global clean-development optimum complex Gaussian NLL multiplicative scale, clipped [0.1,100]; no test fitting',
 'smoke':a.smoke}
 fp=digest(meta);root=root/fp;root.mkdir(parents=True,exist_ok=True)
 scalep=root/'development_scales.json'
 if scalep.exists():
  scales=json.loads(scalep.read_text())['scales']
 else:
  sums={m:np.zeros(5) for m in names};dev_hashes=[]
  for i,(sp,eb) in enumerate(conds):
   c=cfg_for(a.device,a.batch_size,sp);g,sys=setup(c)
   cov,_=covariances(c,root,ident,a.cov_batches) if 'lmmse' in names else (None,None)
   ests={m:factory(m,g,a.device,cov) for m in names}
   for q in range(a.cal_batches):
    b,y,h,no=draw(sys,c,eb,CAL_DEV+i*1000+q);ih=tensor_hash(b,y,h,no);dev_hashes.append({'speed_kmh':sp,'ebno_db':eb,'seed':CAL_DEV+i*1000+q,'sha256':ih})
    for m,est in ests.items():
     with torch.no_grad():hh,v=est(y,no)
     sums[m]+=np.array(calc_cal(hh,v,h));del hh,v
    assert tensor_hash(b,y,h,no)==ih
   del ests,sys,g;clear(a.device)
  scales={m:float(np.clip(v[2]/v[4],.1,100)) for m,v in sums.items()}
  atomic_json(scalep,{'metadata':meta,'scales':scales,'development_input_hashes':dev_hashes,'development_sufficient_statistics':{k:v.tolist() for k,v in sums.items()}})
 reports=[]
 for i,(sp,eb) in enumerate(conds):
  c=cfg_for(a.device,a.batch_size,sp);g,sys=setup(c);cov,_=covariances(c,root,ident,a.cov_batches) if 'lmmse' in names else (None,None)
  ests={m:factory(m,g,a.device,cov) for m in names}
  # Materialize clean inputs once per condition. Any restart with changed input
  # hashes writes a new fingerprinted subfolder rather than mixing old results.
  clean_inputs=[];base_hashes=[]
  for q in range(a.cal_batches):
   draw0=draw(sys,c,eb,CAL_TEST+i*1000+q)
   inp=tuple(t.detach().cpu().clone() for t in draw0)
   clean_inputs.append(inp);base_hashes.append(tensor_hash(*inp))
   del draw0
  case_root=root/f'{sp}_{eb}_{digest(base_hashes)[:20]}';case_root.mkdir(exist_ok=True)
  for k,kind in enumerate(kinds):
   path=case_root/f'{kind}.json'
   if path.exists():
    prior=json.loads(path.read_text());assert prior['fingerprint']==fp and prior['scales']==scales and prior['base_hashes']==base_hashes
    reports.append(prior);continue
   records=[]; rel={m:np.zeros((2,12,3)) for m in names}
   for q in range(a.cal_batches):
    # Same clean scene seed for all methods, fixed corruption seed per condition and kind.
    seed=CAL_TEST+i*1000+q
    b,y,h,no=(t.to(a.device,copy=True) for t in clean_inputs[q]);assert tensor_hash(b,y,h,no)==base_hashes[q]
    y=corruption(y,no,c,kind,1300000+i*1000+q+k*10000)
    ih=tensor_hash(b,y,h,no); ms={}
    for m,est in ests.items():
     with torch.no_grad():
      if m not in ('ls','lmmse','rkhs_lin','rkhs_avg','dft_ls','grid_omp'):pb.corrected.AUDIT_TRACE={}
      try:
       hh,v=est(y,no); trace=pb.corrected.AUDIT_TRACE or {}
      finally:pb.corrected.AUDIT_TRACE=None
      v=v.clamp_min(1e-12);vs=v*scales[m]
      # Same channel estimates and same noisy grids, changed variance only.
      bh=sys._detect_and_decode(y,hh,v,no,c.batch_size)
      bs=sys._detect_and_decode(y,hh,vs,no,c.batch_size)
      raw=pb.score(hh,v,h,b,bh); scaled=pb.score(hh,vs,h,b,bs)
      c0=calc_cal(hh,v,h);c1=calc_cal(hh,vs,h)
      rel[m][0]+=np.array(reliability(hh,v,h));rel[m][1]+=np.array(reliability(hh,vs,h))
      ms[m]={'raw_stats':raw.tolist(),'scaled_stats':scaled.tolist(),'raw_cal':c0,'scaled_cal':c1,'trace':trace}
     assert tensor_hash(b,y,h,no)==ih
     del hh,v,vs,bh,bs
    records.append({'seed':seed,'base_input_sha256':base_hashes[q],'input_sha256':ih,'methods':ms})
   summary=[]
   for m in names:
    for vtype in ('raw','scaled'):
     vals=np.array([r['methods'][m][vtype+'_stats'] for r in records]); cstats=np.array([r['methods'][m][vtype+'_cal'] for r in records]).sum(0)
     flat=vals.sum((0,2))
     idx=0 if vtype=='raw' else 1
     summary.append({'method':m,'variant':vtype,'nmse_db':float(10*np.log10(flat[0]/flat[1])),'bler':float(flat[2]/flat[5]),'ber':float(flat[3]/flat[4]),
        'variance_over_mse':float(cstats[1]/cstats[0]),'complex_gaussian_nll':float(math.log(math.pi)+(cstats[2]+cstats[3])/cstats[4]),
        'reliability_bins_sums':rel[m][idx].tolist(),'blocks':int(flat[5])})
   paired={}
   for m in names:
    raw=np.array([r['methods'][m]['raw_stats'] for r in records]).sum(-1)
    scaled=np.array([r['methods'][m]['scaled_stats'] for r in records]).sum(-1)
    assert np.array_equal(raw[:,0],scaled[:,0])
    ixs=np.random.default_rng(617).integers(0,len(raw),(5000,len(raw)))
    a0=raw[ixs].sum(1);a1=scaled[ixs].sum(1)
    paired[m]={'scaled_minus_raw_bler_ci95':np.quantile(a1[:,2]/a1[:,5]-a0[:,2]/a0[:,5],[.025,.975]).tolist(),
              'scaled_minus_raw_ber_ci95':np.quantile(a1[:,3]/a1[:,4]-a0[:,3]/a0[:,4],[.025,.975]).tolist()}
   r={'paired_variance_decoding_deltas':paired,'fingerprint':fp,'speed_kmh':sp,'ebno_db':eb,'impairment':kind,'scales':scales,'base_hashes':base_hashes,'records':records,'summary':summary}
   atomic_json(path,r);reports.append(r);print('CAL',sp,eb,kind,flush=True)
  del ests,sys,g,clean_inputs;clear(a.device)
 atomic_json(root/'summary.json',{'metadata':meta,'scales':scales,'conditions':[{k:v for k,v in r.items() if k!='records'} for r in reports],'complete':True})

def profile(a):
 key,t=tune(a);ident=identity();root=a.out/'profile';root.mkdir(parents=True,exist_ok=True)
 params={'corrected_tuned':t['result']['corrected']['selected'],'rkhs_lin_tuned':t['result']['rkhs_lin']['selected'],'grid_omp_tuned':t['result']['grid_omp']['selected']}
 names=['corrected','corrected_tuned','rkhs_lin','rkhs_lin_tuned','no_cov','euclidean','ls','dft_ls','grid_omp','grid_omp_tuned','lmmse','rkhs_avg','frozen']
 batches=[1,2,4,8] if not a.smoke else [1]
 if a.smoke:names=['corrected','corrected_tuned','rkhs_lin','rkhs_lin_tuned','ls','grid_omp_tuned']
 meta={'source':ident,'tuning_fingerprint':key,'methods':names,'overrides':params,'batch_sizes':batches,'rounds':a.rounds,
       'distinct_input_grids_per_batch_size':a.profile_grids,'calls':a.calls,'min_seconds':a.min_seconds,'kernel_trace':a.kernel_trace,'scope':'isolated estimator only; sampled board energy; no coding, acquisition, or decoder'}
 fp=digest(meta);root=root/fp;root.mkdir(parents=True,exist_ok=True)
 rows=[]
 for batch in batches:
  c=cfg_for(a.device,batch,60);g,sys=setup(c);inputs=[];hashes=[]
  for q in range(a.profile_grids):
   _,y,_,no=draw(sys,c,15,PROFILE_BASE+batch*1000+q);inputs.append((y,no));hashes.append(tensor_hash(y,no))
  del sys;clear(a.device)
  cov,_=covariances(dataclasses.replace(c,batch_size=4),root,ident,a.cov_batches) if 'lmmse' in names else (None,None)
  for rd in range(a.rounds):
   order=names.copy();random.Random(4242+rd).shuffle(order)
   for m in order:
    p=root/f'{batch}_{rd}_{m}.json'
    if p.exists():
     r=json.loads(p.read_text())
     if r.get('input_hashes')==hashes:rows.append(r);continue
     # Actual hashes differ: do not combine timings on changed inputs. Rerun this record.
    est=None
    r={'batch_size':batch,'round':rd,'method':m,'input_hashes':hashes,'gpu_before':gpu_text()}
    try:
     est=factory(m,g,a.device,cov,params.get(m));r.update(bench(est,inputs,a.device,5,a.calls,a.min_seconds));r['status']='complete'
     assert all(tensor_hash(*inp)==h for inp,h in zip(inputs,hashes))
    except torch.OutOfMemoryError as ex:r.update(status='OOM',error=str(ex))
    finally:
     del est;clear(a.device)
    r['gpu_after']=gpu_text();atomic_json(p,r);rows.append(r);print('PROFILE',batch,rd,m,r['status'],flush=True)
  if a.kernel_trace and a.device.startswith('cuda') and batch in (1,4):
   for name in ('corrected','rkhs_lin','corrected_tuned','rkhs_lin_tuned'):
    trace_path=root/f'kernel_B{batch}_{name}.json'
    if not trace_path.exists():
     est=None
     try:
      est=factory(name,g,a.device,cov,params.get(name))
      with torch.no_grad():
       est(*inputs[0]);torch.cuda.synchronize()
       with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as pr:
        est(*inputs[0]);torch.cuda.synchronize()
       pr.export_chrome_trace(str(trace_path))
       (root/f'kernel_B{batch}_{name}.txt').write_text(pr.key_averages().table(sort_by='self_cuda_time_total',row_limit=50))
     except Exception as e:
      atomic_json(root/f'kernel_B{batch}_{name}_error.json',{'error':repr(e),'note':'Optional diagnostic; timed results unchanged'})
     finally:del est;clear(a.device)
  del inputs,g;clear(a.device)
 atomic_json(root/'summary.json',{'metadata':meta,'rows':rows,'complete':True,
   'note':'OOM rows are explicitly recorded and excluded from quantitative speed comparisons; no speed extrapolation.'})

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda:0')
 p.add_argument('--stage',choices=['tune','accuracy','calibration','profile','all'],required=True)
 p.add_argument('--batch-size',type=int,default=4);p.add_argument('--dev-batches',type=int,default=16)
 p.add_argument('--test-batches',type=int,default=27);p.add_argument('--cov-batches',type=int,default=128)
 p.add_argument('--cal-batches',type=int,default=32);p.add_argument('--profile-grids',type=int,default=16)
 p.add_argument('--rounds',type=int,default=3);p.add_argument('--calls',type=int,default=100);p.add_argument('--min-seconds',type=float,default=10)
 p.add_argument('--kernel-trace',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 if a.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('Select CUDA GPU')
 torch.set_num_threads(2);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
 if a.smoke:
  a.batch_size=a.dev_batches=a.test_batches=a.cov_batches=a.cal_batches=a.profile_grids=a.rounds=a.calls=1;a.min_seconds=0
 if not a.smoke and (a.batch_size!=4 or a.test_batches!=27):print('Noncanonical sample size:',7*a.test_batches*a.batch_size)
 assert min(a.batch_size,a.dev_batches,a.test_batches,a.cov_batches,a.cal_batches,a.profile_grids,a.rounds,a.calls)>0
 if a.stage in ('tune','all'): tune(a)
 if a.stage in ('accuracy','all'): accuracy(a)
 if a.stage in ('calibration','all'): calibration(a)
 if a.stage in ('profile','all'): profile(a)
if __name__=='__main__':main()
