"""Past-pilot prediction conditional on archived offline waveform preprocessing.
Not an independent pass, not causal acquisition, not channel ground truth."""
import argparse,json,hashlib,sys
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'candidate'))
from sdde_frozen import DelayDopplerCore
from sionna.phy.ofdm import ResourceGrid,PilotPattern
from sionna.bench.mimo_ofdm_chest.papers.delfeld2025.estimator import RKHSChannelEstimator
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
@torch.inference_mode()
def run(src,out,device):
    torch.set_num_threads(2)
    with np.load(src,allow_pickle=False) as x:
        H=x['epH']; ids=x['ids']; noise=x['noise']
    assert H.shape==(7,300,16) and ids.tolist()==list(range(250,257))
    w=H.reshape(7,100,3,2,8).transpose(0,3,1,2,4).reshape(7,200,3,8)
    nv=np.repeat(noise[:,None],200,1)
    bins=np.arange(0,8,2); n=8
    # Past pilot observations at times -.5,+.5; target next symbol +1.5.
    core=DelayDopplerCore(n,bins[None],1,[-.5,.5,1.5],paths=3,margin=1,doppler_limit=.102,num_rows=1,num_cols=1,device=device)
    mask=np.zeros((1,1,3,8),np.int32);mask[0,0,:2,bins]=1
    pp=PilotPattern(mask,np.ones((1,1,8),np.complex64),precision='single',device=device)
    grid=ResourceGrid(3,8,234375.,num_tx=1,num_streams_per_tx=1,cyclic_prefix_length=1,pilot_pattern=pp,precision='single',device=device)
    def rkmodel(lam):return RKHSChannelEstimator(grid,num_rows=1,num_cols=1,rank=4,sparse_num_iter=19,debias_num_iter=15,step_size=1.57,lambda_scale=lam,debias_scale=.00115,err_var_scale=.00102,time_avg=False,precision='single',device=device)
    def inputs(w):
        z=w[:,:2,:][:,:,bins];norm=np.sqrt((abs(z)**2).mean((1,2))).clip(1e-12);return z,norm
    def rk(m,w,nv):
        z,norm=inputs(w); Z=torch.tensor(z/norm[:,None,None],dtype=torch.complex64,device=device);V=torch.tensor(nv/norm**2,dtype=torch.float32,device=device)
        yy=torch.zeros((len(w),1,1,3,8),dtype=Z.dtype,device=device);yy[:,0,0,:2,bins]=Z
        h,_=m(yy,V);return h[:,0,0,0,0,2,:].cpu().numpy()*norm[:,None]
    dev=w[:2].reshape(-1,3,8); devnv=nv[:2].ravel()
    lam_options=(.5,1.,5.,15.,58.3)
    scores={str(l):float((abs(rk(rkmodel(l),dev,devnv)-dev[:,2])**2).sum()) for l in lam_options}
    sel=float(min(scores,key=scores.get));m=rkmodel(sel)
    # Affine covariance predictor fitted only using dev examples.
    z,norm=inputs(dev);P=(z/norm[:,None,None]).reshape(len(dev),-1);target=dev[:,2]/norm[:,None]
    mp=P.mean(0);mt=target.mean(0);p=P-mp;t=target-mt
    cov=p.T@p.conj()/len(p);cross=t.T@p.conj()/len(p);ridge=.01*max(float(np.trace(cov).real/len(cov)),1e-8)
    W=np.linalg.solve(cov+ridge*np.eye(len(cov)),cross.conj().T).conj().T
    records=[]
    for i in range(2,7):
        a=w[i];v=nv[i];z,norm=inputs(a);Z=torch.tensor(z/norm[:,None,None],dtype=torch.complex64,device=device);V=torch.tensor(v/norm**2,dtype=torch.float32,device=device)
        hv,_=core(Z[:,None,None,:,None,:],V[:,None,None,None,None,None].expand(len(a),1,1,2,1,4).contiguous())
        h=hv[:,0,0,2,0,:].cpu().numpy()*norm[:,None]
        def interp(zz):return np.stack([np.interp(np.arange(8),bins,r.real)+1j*np.interp(np.arange(8),bins,r.imag) for r in zz])
        x0,x1=interp(z[:,0]),interp(z[:,1])
        flat=np.broadcast_to(z[:,1].mean(1)[:,None],x1.shape)
        affine=(((z/norm[:,None,None]).reshape(len(z),-1)-mp)@W.T+mt)*norm[:,None]
        pred={'SDDE_F':h,'RKHS_default':rk(rkmodel(58.3),a,v),'RKHS_dev_tuned':rk(m,a,v),'LS_hold':x1,'LS_linear_extrapolation':2*x1-x0,'LS_flat_hold':flat,'empirical_affine':affine}
        truth=a[:,2]
        records.append({'frame':int(ids[i]),'windows':len(a),'den':float((abs(truth)**2).sum()),'num':{k:float((abs(t-truth)**2).sum()) for k,t in pred.items()}})
    values={k:10*np.log10(sum(a['num'][k] for a in records)/sum(a['den'] for a in records)) for k in records[0]['num']}
    result={'scope':'Same UT Austin raw capture. Past-two-pilot-only prediction, conditional on existing offline CFO/timing/phase/noise preprocessing. Not causal acquisition, independent field validation, or ground-truth NMSE.','source_preproc_sha256':sha(src),'development_frames':ids[:2].tolist(),'test_frames':ids[2:].tolist(),'test_windows':1000,'heldout_values':8000,'rkhs_selected_lambda':sel,'development_error':scores,'pilot_prediction_error_db':values,'records':records}
    Path(out).write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(values,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='cpu');a=p.parse_args();run(a.input,a.out,a.device)
