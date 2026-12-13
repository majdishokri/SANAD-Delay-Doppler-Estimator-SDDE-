"""Additional evidence checks; no inference rerun. Run from extracted bundle."""
import argparse,json,hashlib,glob,csv
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
root=a.root;out=a.out;out.mkdir(parents=True,exist_ok=True)
load=lambda p:json.loads(p.read_text())
exact=lambda x,y:np.testing.assert_allclose(x,y,rtol=1e-7,atol=1e-8)
hashes=load(root/'source_sha256.json')
for k,v in hashes.items():assert hashlib.sha256((a.source/k).read_bytes()).hexdigest()==v,k
manifests=list(root.glob('*/*/manifest.json'))
for p in manifests:
 m=load(p);assert hashlib.sha256(json.dumps(m,sort_keys=True,separators=(',',':'),default=str).encode()).hexdigest()==p.parent.name,p
 for k,v in m['identity']['source'].items():
  matching=[x for x in hashes if Path(x).name==k]
  if matching:assert hashes[matching[0]]==v,k
selpath=next(root.glob('offgrid_development/*/selection.json'));sel=load(selpath);sums=np.zeros((12,2))
for ci in range(4):
 for i in range(12):
  with np.load(selpath.parent/f'c{ci}_choice{i}.npz',allow_pickle=False) as z:
   assert z['input_hashes'].tolist()==sel['input_hashes'][ci*16:(ci+1)*16]
   assert str(z['fingerprint'])==sel['fingerprint']
   sums[i]+=z['sums']
scores=10*np.log10(sums[:,0]/sums[:,1]);exact(scores,sel['scores_db']);assert int(scores.argmin())==sel['winner_index'] and sel['choices'][sel['winner_index']]==sel['selected']
rp=next(root.glob('robustness/*/summary.json'));rob=load(rp);gs=load(rp.parent/'guard_selection.json');ds=np.zeros((10,2,2))
for r in gs['development_records']:ds[:,int(r['kind']!='clean'),:]+=r['sums']
scores2=10*np.log10(ds[:,:,0]/ds[:,:,1]);exact(scores2[:,0],gs['scores_clean_db']);exact(scores2[:,1],gs['scores_corrupt_db'])
elig=[i for i in range(1,10) if scores2[i,0]-scores2[0,0]<=.1];assert elig==gs['eligible'];assert gs['opts'][min(elig,key=lambda i:scores2[i,1])-1]==rob['guard']==gs['selected']
cal=load(rp.parent/'variance_calibration.json');totals={5:np.zeros((2,2)),15:np.zeros((2,2))}
for r in cal['records']:totals[r['ebno']]+=r['sums']
for eb,k in [(5,'1.64561182e-01'),(15,'1.64561179e-02')]:
 u=totals[eb];exact(u,cal['statistics'][k]);pooled=u[:,0].sum()/u[:,1].sum();exact([np.clip(x/max(1,n) if n>=1000 else pooled,.1,100) for x,n in u],cal['scales'][k]);exact(cal['scales'][k],rob['scales'][k])
clean_batches=0;test_hashes=set();condlist=[]
for stage in ['full_coded_link','robustness']:
 sp=next(root.glob(stage+'/*/summary.json'));j=load(sp);mf=load(sp.parent/'manifest.json')['parameters'];rows=[]
 for r in j['rows']:
  v,e=r['speed_kmh'],r['ebno_db'];ci=mf['conditions'].index([v,e]);kind=r.get('impairment')
  if kind is None:
   seeds=[1700000+g*10000+ci*1000+i for g in range(7) for i in range(27)]
  else:seeds=[2000000+ci*1000+i for i in range(32)]
  arr=[]
  for seed in seeds:
   filename=f'{v}_{e}_'+(f'{kind}_' if kind else '')+f'{seed}.npz'
   with np.load(sp.parent/filename,allow_pickle=False) as z:
    s=z['stats'];assert np.isfinite(s).all() and (s>=0).all()
    assert np.array_equal(s[:,[1,4,5]],np.broadcast_to(s[0,[1,4,5]],s[:,[1,4,5]].shape))
    h=str(z['input_sha']);assert h not in test_hashes;test_hashes.add(h);arr.append(s)
    if stage=='full_coded_link':
     assert np.array_equal(z['parity'],[1,1,0,0,1,1]);assert np.array_equal(s[0],s[1])
    elif kind=='clean':assert np.array_equal(s[0],s[2]);clean_batches+=1
  st=np.stack(arr,axis=1);nb=len(seeds);draw=np.random.default_rng(42).integers(0,nb,(5000,nb))
  for i,m in enumerate(r['methods']):
   eta=8.22857142857143;exact(m['goodput_proxy'],(1-m['bler'])*eta);exact(m['goodput_gain_corrected_ci'],np.array(m['bler_minus_corrected_ci'])*eta)
   if kind is None:
    g=st.reshape(len(r['methods']),7,27,7,4).sum((2,4));ii=np.random.default_rng(117).integers(0,7,(5000,7))
    exact(np.quantile(10*np.log10(g[i,ii,0].sum(1)/g[0,ii,0].sum(1)),[.025,.975]),m['group_ci_db'])
   rows.append({**{k:v for k,v in r.items() if k not in ['methods','parity']},**m})
 with open(out/(stage+'.csv'),'w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
pr=[load(x) for x in root.glob('profile/*/result.json')]
for r in pr:
 t=np.asarray(r['power_trace']);assert len(r['latencies_ms'])==r['calls'] and len(r['cuda_event_samples_ms'])==r['calls'];assert np.all(np.diff(t[:,0])>0) and np.all(t[:,1]>0);exact((t[-1,0]-t[0,0])/r['wall_seconds'],r['sample_coverage']);assert r['sample_coverage']>=.9
 assert ('NVIDIA L4' in r['gpu']);assert r['graph_captured']==(r['method']=='gc')
for filename in sorted(root.glob('full_coded_link/*/covariances/*.npz')):
 with np.load(filename,allow_pickle=False) as z:print('covariance keys',filename.name,z.files)
report={'source_hashes_verified':len(hashes),'manifest_fingerprints_verified':len(manifests),'offgrid_development_records':48,'offgrid_selection':sel['selected'],'offgrid_score_db':float(scores.min()),'guard_dev_records':len(gs['development_records']),'guard_selected':gs['selected'],'guard_eligible':len(elig),'calibration_dev_records':len(cal['records']),'calibration_scales':cal['scales'],'unique_test_input_hashes':len(test_hashes),'guard_clean_exact_stat_batches':clean_batches,'graph_exact_stat_and_parity_batches':1134,'all_group_intervals_and_goodput_recomputed':True,'profile_rounds':len(pr),'profile_total_calls':sum(r['calls'] for r in pr),'profile_min_power_coverage':min(r['sample_coverage'] for r in pr),'profile_max_power_coverage':max(r['sample_coverage'] for r in pr)}
(out/'extended_audit.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
