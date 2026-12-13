"""Numerical sanity checks of analytical propositions; not proof by experiment."""
import argparse, json
from pathlib import Path
import numpy as np

def run():
    rng=np.random.default_rng(66021); M=156; P=20; A=16; alpha=2*M*1e-6
    m=np.arange(M); epoch=np.array([-.5,.5])
    def atoms(tau,nu):
        f=np.exp(-2j*np.pi*m[:,None]*tau[None,:]/M)
        t=np.exp(2j*np.pi*epoch[:,None]*nu[None,:])
        return (t[:,None,:]*f[None,:,:]).reshape(2*M,-1)
    tau=np.arange(P)*2.17+.31; nu=rng.uniform(-.102,.102,P)
    D=atoms(tau,nu)
    delay_alias=float(np.max(np.abs(D-atoms(tau+M,nu))))
    doppler_alias=float(np.max(np.abs(D+atoms(tau,nu+1))))
    assert delay_alias<1e-10 and doppler_alias<1e-12
    # 2P Vandermonde design for the usual noiseless identifiability argument;
    # for arbitrary close nodes it may be numerically ill-conditioned.
    distinct=np.r_[tau,tau+.55]
    V=np.exp(-2j*np.pi*m[:,None]*distinct/M)
    assert np.linalg.matrix_rank(V)==2*P
    c=rng.normal(size=(P,A))+1j*rng.normal(size=(P,A))
    y=(D@c).reshape(2,M,A)
    f=np.exp(-2j*np.pi*m[:,None]*tau/M)
    c0=np.linalg.lstsq(f,y[0],rcond=None)[0]
    c1=np.linalg.lstsq(f,y[1],rcond=None)[0]
    nu_hat=np.angle(np.sum(c1*c0.conj(),axis=1))/(2*np.pi)
    assert np.max(np.abs(nu-nu_hat))<1e-12
    # General stability checks, including coincident atoms (rank deficient).
    worst_ridge=0.; max_condition=0.; min_eig=np.inf
    for k in range(40):
        tt=np.sort(rng.uniform(-2,50,P)); nn=rng.uniform(-.102,.102,P)
        if k%3==0:tt[1]=tt[0];nn[1]=nn[0]
        d=atoms(tt,nn)
        C=rng.normal(size=(P,A))+1j*rng.normal(size=(P,A))
        E=.02*(rng.normal(size=(2*M,A))+1j*rng.normal(size=(2*M,A)))
        L=np.linalg.solve(d.conj().T@d+alpha*np.eye(P),d.conj().T)
        C_hat=L@(d@C+E)
        bound=np.linalg.norm(np.eye(P)-L@d,2)*np.linalg.norm(C)+np.linalg.norm(L,2)*np.linalg.norm(E)
        assert np.linalg.norm(C_hat-C)<=bound+1e-10
        limit=1/(2*np.sqrt(alpha))
        ratio=float(np.linalg.norm(L,2)/limit);worst_ridge=max(worst_ridge,ratio)
        assert ratio<=1+1e-10
        pf=(-2j*np.pi/M)*np.tile(m,2)[:,None];pt=(2j*np.pi)*np.repeat(epoch,M)[:,None]
        deriv=np.concatenate([pf*d,pt*d],axis=1)
        J=deriv-d@(L@deriv)
        c_hat=np.concatenate([C_hat,C_hat],axis=0)
        H=((J.conj().T@J)*(c_hat.conj()@c_hat.T)).real
        scale=np.sqrt(np.maximum(np.diag(H),np.finfo(float).eps))
        Hs=H/scale[:,None]/scale[None,:]
        viscosity=rng.uniform(0,.25,2*P)
        Hreg=Hs+np.diag(.001+viscosity)
        eig=np.linalg.eigvalsh(Hreg)
        assert eig[0]>=.001-1e-12 and eig[-1]<=2*P+.251+1e-12
        min_eig=min(min_eig,float(eig[0]));max_condition=max(max_condition,float(eig[-1]/eig[0]))
    # Exact differential of ridge-profiled residual, validated by central differences.
    D=atoms(tau,nu); Y=D@c+.02*(rng.normal(size=(2*M,A))+1j*rng.normal(size=(2*M,A)))
    fit=lambda d: np.linalg.solve(d.conj().T@d+alpha*np.eye(P),d.conj().T@Y)
    C=fit(D); R=Y-D@C
    ridge_system=D.conj().T@D+alpha*np.eye(P)
    max_derivative_rel=0.
    for k in range(20):
        dt=rng.normal(size=P);dn=rng.normal(size=P)
        X=D*((-2j*np.pi/M)*np.tile(m,2)[:,None]*dt+(2j*np.pi)*np.repeat(epoch,M)[:,None]*dn)
        dc=np.linalg.solve(ridge_system,X.conj().T@R-D.conj().T@X@C)
        exact=-(X@C+D@dc)
        eps_fd=1e-6
        dp=atoms(tau+eps_fd*dt,nu+eps_fd*dn)
        dm=atoms(tau-eps_fd*dt,nu-eps_fd*dn)
        fd=((Y-dp@fit(dp))-(Y-dm@fit(dm)))/(2*eps_fd)
        err=float(np.linalg.norm(fd-exact)/max(np.linalg.norm(exact),1e-15))
        max_derivative_rel=max(max_derivative_rel,err)
        assert err<1e-5
    close=[]
    for delta in (2,1,.1,.01,.001,0):
        v=np.exp(-2j*np.pi*m[:,None]*np.array([10,10+delta])[None,:]/M)
        sig=np.linalg.svd(v,compute_uv=False)
        close.append({'delay_separation_samples':delta,'sigma_min':float(sig[-1]),'sigma_max':float(sig[0])})
    return {'status':'PASS','alias_checks':2,'delay_alias_max_error':delay_alias,
        'doppler_alias_max_error':doppler_alias,'vandermonde_rank':int(np.linalg.matrix_rank(V)),
        'two_epoch_doppler_max_error':float(np.max(np.abs(nu-nu_hat))),
        'ridge_and_damping_trials':40,'exact_residual_derivative_trials':20,'max_derivative_relative_error':max_derivative_rel,'max_ridge_operator_over_bound':worst_ridge,
        'smallest_damped_eigenvalue':min_eig,'largest_observed_condition':max_condition,
        'separation_sweep':close,'note':'synthetic numerical sanity checks; see analytic propositions for scope'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    j=run();a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(j,indent=2));print(json.dumps(j,indent=2))
