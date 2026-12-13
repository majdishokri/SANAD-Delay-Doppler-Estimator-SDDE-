"""Independent reduction of full per-batch records. Fails closed on missing evidence."""
from pathlib import Path
import argparse,json,math
import numpy as np
def exact(x,y):assert np.allclose(x,y,atol=1e-8,rtol=1e-7),(x,y)
def one(root,stage):
    paths=[p for p in (root/stage).glob('*/summary.json') if json.loads(p.read_text()).get('complete') and not json.loads(p.read_text()).get('smoke')]
    assert len(paths)==1,f'{stage}: expected one complete non-smoke summary, got {len(paths)}'
    return paths[0]
def check_row(x,stat,base,nb):
    p=stat.sum((0,2));q=base.sum((0,2))
    exact(x['nmse_db'],10*np.log10(p[0]/p[1]));exact(x['bler'],p[2]/p[5]);exact(x['ber'],p[3]/p[4])
    exact(x['variance_over_mse'],p[6]/p[0]);exact(x['gain_corrected_db'],10*np.log10(p[0]/q[0]))
    assert x['blocks']==int(p[5])
    draw=np.random.default_rng(42).integers(0,nb,size=(5000,nb))
    n=stat[:,0,:].sum(-1);d=base[:,0,:].sum(-1)
    exact(x['gain_ci'],np.percentile(10*np.log10(n[draw].sum(1)/d[draw].sum(1)),[2.5,97.5]))
    a=stat.sum(-1)[draw].sum(1);b=base.sum(-1)[draw].sum(1)
    exact(x['bler_minus_corrected_ci'],np.percentile(a[:,2]/a[:,5]-b[:,2]/b[:,5],[2.5,97.5]))
    exact(x['ber_minus_corrected_ci'],np.percentile(a[:,3]/a[:,4]-b[:,3]/b[:,4],[2.5,97.5]))
def run(root,out):
    root=Path(root);result={'scope':'complete fresh registered GPU validation only; no satellite independence or real-time guarantee'}
    p=one(root,'full_coded_link');j=json.loads(p.read_text());fp=j['fingerprint'];assert len(j['rows'])==6
    parity=[];nchecked=0
    for row in j['rows']:
        v,e=row['speed_kmh'],row['ebno_db'];files=sorted(p.parent.glob(f'{v}_{e}_*.npz'));assert len(files)==189 and row['realizations']==756
        a=[];pairs=[];names=[];hashes=[]
        for f in files:
            with np.load(f,allow_pickle=False) as z:
                assert str(z['fingerprint'])==fp
                m=z['methods'].tolist();assert not names or m==names;names=m
                a.append(z['stats']);pairs.append(z['parity']);hashes.append(str(z['input_sha']))
        assert len(set(hashes))==189 and names==[x['method'] for x in row['methods']]
        arr=np.stack(a,axis=1);assert arr.shape==(len(names),189,7,4)
        for i,m in enumerate(row['methods']):check_row(m,arr[i],arr[0],189)
        ps=np.array(pairs);parity.append(bool((ps[:,[0,1,4,5]]==1).all()));nchecked+=len(files)
    result['accuracy']={'verified_batches':nchecked,'conditions':6,'full_gc_strict_parity':all(parity),'all_48_rows_recomputed':True}
    p=one(root,'robustness');j=json.loads(p.read_text());assert len(j['rows'])==24
    clean=[];corrupt=[];nll=[];nchecked=0
    for row in j['rows']:
        v,e,k=row['speed_kmh'],row['ebno_db'],row['impairment'];files=sorted(p.parent.glob(f'{v}_{e}_{k}_*.npz'));assert len(files)==32
        a=[];c=[]
        for f in files:
            with np.load(f,allow_pickle=False) as z:
                assert str(z['fingerprint'])==j['fingerprint']
                assert z['methods'].tolist()==[x['method'] for x in row['methods']]
                a.append(z['stats']);c.append(z['cal'])
        arr=np.stack(a,axis=1);cs=np.stack(c).sum(0)
        for i,m in enumerate(row['methods']):
            check_row(m,arr[i],arr[0],32)
            exact(m['nll'],math.log(math.pi)+(cs[i,2]+cs[i,3])/cs[i,4])
        m={x['method']:x for x in row['methods']};g=m['guarded'];cal=m['guarded_calibrated'];ref=m['corrected']
        exact(g['nmse_db'],cal['nmse_db'])
        if k=='clean':clean.append({'condition':[v,e],'gain_ci':cal['gain_ci'],'bler_difference_ci':cal['bler_minus_corrected_ci']})
        else:corrupt.append({'condition':[v,e,k],'gain_db':cal['gain_corrected_db'],'bler_delta':cal['bler']-ref['bler']})
        nll.append(cal['nll']<g['nll']);nchecked+=len(files)
    result['robustness']={'verified_batches':nchecked,'clean_noninferiority_nominal_0p1_db_all':all(x['gain_ci'][1]<=.1 for x in clean),'calibrated_nll_improved_count':sum(nll),'clean':clean,'corrupt':corrupt,'guard_selection_status':j['guard_selection_status']}
    profiles=[]
    for f in (root/'profile').glob('*/result.json'):
        r=json.loads(f.read_text())
        assert r['status']=='complete' and r['calls']>=100 and r['wall_seconds']>=10
        exact(np.percentile(r['latencies_ms'],[50,95,99,100]),r['host_ms_p50_p95_p99_max'])
        t=np.array(r['power_trace'])
        if r['sample_coverage']>=.9:
            e=float(np.trapezoid(t[:,1],t[:,0]));exact(r['sampled_board_energy_per_realization_j'],e/(r['calls']*r['batch']))
        profiles.append(r)
    methods=['corrected','gc','rkhs_lin','rkhs_lin_tuned']
    assert len(profiles)==2*3*len(methods),'missing or duplicate profile'
    rows=[]
    for b in (1,4):
        for rnd in range(3):
            p=[x for x in profiles if x['batch']==b and x['round']==rnd]
            assert sorted(x['method'] for x in p)==sorted(methods) and len({tuple(x['input_hashes']) for x in p})==1
        for m in methods:
            p=[x for x in profiles if x['batch']==b and x['method']==m]
            med=lambda k:float(np.median([x[k] for x in p]))
            rows.append({'batch':b,'method':m,'p50_ms':float(np.median([x['host_ms_p50_p95_p99_max'][0] for x in p])),'p95_ms':float(np.median([x['host_ms_p50_p95_p99_max'][1] for x in p])),
                'p99_ms':float(np.median([x['host_ms_p50_p95_p99_max'][2] for x in p])),'cold_first_call_ms':med('cold_first_call_ms'),'construction_ms':med('construction_ms'),
                'peak_allocated_mib':med('peak_allocated_mib'),'board_j_per_realization':med('sampled_board_energy_per_realization_j') if all(x['sampled_board_energy_per_realization_j'] is not None for x in p) else None})
    result['profile']={'verified_rounds':len(profiles),'rows':rows}
    result['complete_evidence']=True
    Path(out).write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args();run(a.root,a.out)
