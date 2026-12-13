"""Cross-check every displayed result table against its designated cohort.
Historical records are separate; figures are built from the same data.
No GPU execution. Requires pandas/numpy/matplotlib.
"""
import csv,json,math,re,ast
from pathlib import Path
import pandas as pd
B=Path(__file__).resolve().parent; S=B/'supplement'; M=B/'manuscript'; H=S/'display_sources'
read=lambda n:pd.read_csv(S/n)
load=lambda p:json.loads(p.read_text())
a=read('full_coded_link.csv');p=read('final_profile.csv');r=read('robustness.csv')
old=pd.read_csv(H/'paired_accuracy_all_78.csv');op=pd.read_csv(H/'profile_all_52.csv');orr=pd.read_csv(H/'reliability_all_672.csv')
j=load(H/'paired_summary.json');lat=pd.read_csv(H/'eligible_summary.csv');path=load(H/'path_truth_cpu.json');abl=pd.DataFrame(load(H/'ablation.json'));wave=pd.DataFrame(load(H/'waveform_ici.json')['rows']);field=load(H/'exp9_real_results.json')['tests'];past=load(H/'past_only_starlink.json')['pilot_prediction_error_db']
cond=[(v,e) for v in (3,30,60) for e in (5,15)];short=[(v,e) for v in (3,60) for e in (5,15)]
src='\n'.join((M/x).read_text() for x in ['results_body.tex','final_confirmation.tex'])
stats={}; errors=[]; actual=[]
def rows(label):
 q=src.split(r'\label{tab:'+label+'}',1)[1].split(r'\bottomrule',1)[0].split(r'\midrule',1)[1]
 return [[x.strip() for x in y.strip().removesuffix('\\\\').split('&')] for y in q.splitlines() if '&' in y]
def vals(s):return [float(x) for x in re.findall(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?',s)]
def lookup(df,**k):
 z=df
 for c,v in k.items():z=z[z[c]==v]
 assert len(z)==1,(k,len(z));return z.iloc[0]
def m(df,v,e,method,**kw):return lookup(df,speed_kmh=v,ebno_db=e,method=method,**kw)
def ck(label,row,col,s,expected):
 x=vals(s); y=list(expected) if isinstance(expected,(tuple,list)) else [expected]
 if len(x)!=len(y):errors.append((label,row,col,s,y));return
 tokens=re.findall(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?',s)
 for token,num,w in zip(tokens,x,y):
  digits=len(token.split('.')[1]) if '.' in token else 0
  if abs(num-w)>0.5*10**(-digits)+1e-9:errors.append((label,row,col,s,y))
  stats[label]=stats.get(label,0)+1
def compare(label,expected,skip=0):
 rr=rows(label);assert len(rr)==len(expected),(label,len(rr),len(expected))
 for i,(cells,ex) in enumerate(zip(rr,expected)):
  assert len(cells)-skip==len(ex),(label,cells,ex)
  for k,(cell,val) in enumerate(zip(cells[skip:],ex),skip):
   if val is not None:ck(label,i,k,cell,val)
names=['corrected','frozen','corrected_tuned','rkhs_avg','rkhs_lin','rkhs_lin_tuned','ls','lmmse','dft_ls','grid_omp','grid_omp_tuned','no_cov','euclidean']
compare('fresh',[[m(old,v,e,x).nmse_db for v,e in cond] for x in names],1)
compare('paired',[[v,e,m(old,v,e,'rkhs_lin_tuned').gain_corrected_db,ast.literal_eval(m(old,v,e,'rkhs_lin_tuned').gain_ci),j['seed_group_sensitivity'][i]['results']['rkhs_lin_tuned']['gain_seed_group_ci95_db']] for i,(v,e) in enumerate(cond)])
compare('link',[[100*m(old,60,15,x).bler,100*m(old,60,15,x).ber,m(old,60,15,x).goodput_proxy] for x in ['corrected','corrected_tuned','rkhs_avg','rkhs_lin','rkhs_lin_tuned','ls','lmmse','dft_ls','grid_omp_tuned']],1)
pp=pd.DataFrame(path['rows']);compare('pathtruth',[[s,e]+[lookup(pp,separation=s,snr_db=e,method=x).nmse_db for x in ['sdde','grid','offgrid']]+[100*lookup(pp,separation=s,snr_db=e,method=x).recall for x in ['sdde','grid','offgrid']] for s in [.2,1.,4.] for e in [5,15,30]])
expected=[]
for c,l in [('corrected','rkhs_lin'),('corrected_tuned','rkhs_lin_tuned')]:
 for b in [1,2,4,8]:
  q,z=[lookup(op,method=k,batch=b) for k in [c,l]]
  expected.append([b,q.p50_ms,z.p50_ms,q.peak_allocated_mib,z.peak_allocated_mib,q.sampled_board_energy_per_realization_j,z.sampled_board_energy_per_realization_j,z.p50_ms/q.p50_ms])
compare('timing',expected,1)
compare('gc',[[b,None,*[lookup(lat,batch=b,method=k)[c] for c in ['p50_ms','p95_ms','p99_ms','peak_allocated_mib']]] for b in [1,4] for k in ['corrected','rkhs_lin','candidate_eager','candidate_conditional','pursuit_graph','pursuit_graph_conditional']])
compare('finalnmse',[[v,e]+[m(a,v,e,k).nmse_db for k in ['corrected','rkhs_lin','rkhs_lin_tuned','grid_omp_tuned','offgrid','ls','lmmse']] for v,e in cond])
compare('finalci',[[v,e,*[[m(a,v,e,k).gain_corrected_db,*ast.literal_eval(m(a,v,e,k).gain_ci)] for k in ['rkhs_lin_tuned','offgrid']],*[100*m(a,v,e,k).bler for k in ['corrected','rkhs_lin_tuned','offgrid']]] for v,e in cond])
compare('finalprofile',[[b,None,*[lookup(p,batch=b,method=k)[c] for c in ['p50_ms','p95_ms','p99_ms','construction_ms','cold_first_call_ms','peak_allocated_mib','board_j_per_realization']]] for b in [1,4] for k in ['corrected','gc','rkhs_lin','rkhs_lin_tuned']])
expected=[]
for v,e in short:
 for n in ['impulse5','pilot_burst']:
  g=m(r,v,e,'guarded',impairment=n)
  expected.append([v,e,None,[-g.gain_corrected_db,*[-x for x in ast.literal_eval(g.gain_ci)[::-1]]],*[100*m(r,v,e,k,impairment=n).bler for k in ['corrected','no_fallback','guarded','guarded_calibrated']]])
compare('finalrob',expected)
compare('ablate',[[m(abl,v,e,k).gain_corrected_db for v,e in short] for k in ['no_refine','no_cov','euclidean','no_upa','fixed_damping','no_adaptive_damping','huber1','no_fallback','no_variance','no_pool']],1)
compare('robust',[[[100*m(orr,v,e,k,impairment=n,variant='raw').bler for k in ['corrected','no_fallback']] for v,e in short] for n in ['clean','impulse1','impulse5','pilot_burst','pilot_phase','pilot_array_mismatch']],1)
compare('var',[[v,e,*[m(orr,v,e,'corrected',impairment='clean',variant=var).variance_over_mse for var in ['raw','scaled']],*[100*m(orr,v,e,'corrected',impairment='clean',variant=var).bler for var in ['raw','scaled']]] for v,e in short])
expected=[]
for v in [0,60,120,500,1234.8,6174]:
 q=wave[(wave.speed_kmh==v)&(wave.common_residual_cfo_hz==0)&(wave.within_symbol_variation==True)]
 c=lookup(q,method='corrected')
 expected.append([None,*[lookup(q,method=k).nmse_db for k in ['frozen','corrected','rkhs_lin','dft_ls','grid_omp']],None if v==0 else c.ici_over_diagonal_db,100*c.uncoded_ber])
compare('ici',expected)
keys=['raw_sss_frequency_holdout','raw_edge_midpoint_holdout','processed_sss_residual_holdout','processed_edge_residual_holdout']
ks=[['SDDE_core']*4,['RKHS_avg']*4,['RKHS_lin']*4,[None,'RKHS_lin_lambda1_sensitivity','RKHS_lin_dev_tuned','RKHS_lin_dev_tuned'],['LS_linear']*4,['LS_flat']*4,['LMMSE_fixed_DFT']*4,[None,None,'LMMSE_empirical_affine','LMMSE_empirical_affine'],[None,None,'public_receiver_identity','public_receiver_identity']]
# remove TeX footnote superscripts (no digits in labels a,b)
compare('field',[[field[n]['heldout_prediction_error_db'][k] if k else None for n,k in zip(keys,kk)] for kk in ks],1)
compare('past',[[past[k]] for k in ['SDDE_F','RKHS_default','RKHS_dev_tuned','LS_hold','LS_linear_extrapolation','LS_flat_hold','empirical_affine']],1)
print(json.dumps({'tables':len(stats),'table_numeric_values_by_label':stats,'numeric_values_checked':sum(stats.values()),'mismatches':errors},indent=2))
if errors:raise SystemExit(1)
