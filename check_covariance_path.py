"""Recheck covariance PSD tolerance and path-truth replay from extracted evidence."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--local',type=Path,default=Path('cpu_evidence/local_path_truth_cpu.json'));a=a.parse_args()
out=[]
for p in sorted(a.root.glob('full_coded_link/*/covariances/*.npz')):
 with np.load(p,allow_pickle=False) as z:
  m=json.loads(str(z['metadata']));assert hashlib.sha256(str(z['metadata']).encode()).hexdigest()==str(z['fingerprint']);assert m['seed_range']==[810000,810127]
  d=dict(speed_mps=m['cfg'].get('ue_speed'),seed_range=m['seed_range'])
  for k in ['time','frequency','space']:
   R=z[k].astype('complex128');err=float(np.max(abs(R-R.conj().T)));ev=np.linalg.eigvalsh((R+R.conj().T)/2);assert err<1e-6 and ev[0]>-1e-6*max(1,ev[-1]);d[k]={'shape':R.shape,'max_hermitian_error':err,'min_eigenvalue':float(ev[0]),'max_eigenvalue':float(ev[-1])}
  out.append(d)
assert len(out)==3
p=json.loads(a.local.read_text());q=json.loads((a.root/'path_truth_cpu.json').read_text());assert len(p['rows'])==len(q['rows'])
r=dict(max_nmse_difference_db=max(abs(x['nmse_db']-y['nmse_db']) for x,y in zip(p['rows'],q['rows'])),max_recall_difference=max(abs(x['recall']-y['recall']) for x,y in zip(p['rows'],q['rows'])),rows=len(q['rows']))
assert r['max_nmse_difference_db']<0.000051 and r['max_recall_difference']==0
print(json.dumps({'covariances':out,'path_truth_replay':r},indent=2))
