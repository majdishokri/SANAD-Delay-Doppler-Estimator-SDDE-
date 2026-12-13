"""Independent coarse-grid SOMP + exact ridge-profiled variable-projection GN.
No SDDE pursuit, phase estimator, spatial projection, residual filter, or fallback.
Only shared experimental geometry and ridge/filter-interface conventions.
"""
import math
import torch
from torch import nn

class OffgridSOMP(nn.Module):
    def __init__(self,ref,steps=3,damping=.01):
        super().__init__()
        self.n,self.m,self.paths=ref.n,ref.m,ref.paths
        self.lo,self.hi,self.nu,self.stop,self.ridge=ref.lo,ref.hi,ref.nu_limit,ref.stop,ref.ridge*2*ref.m
        self.steps,self.damping=steps,damping
        for k in ('pilot','epoch','target','time'):
            self.register_buffer(k,getattr(ref,k).clone())
        tau=torch.arange(ref.lo*ref.os,ref.hi*ref.os+1,device=self.pilot.device,dtype=self.pilot.dtype)/ref.os
        nu=torch.linspace(-self.nu,self.nu,5,device=tau.device,dtype=tau.dtype)
        t,d=torch.meshgrid(tau,nu,indexing='ij')
        self.register_buffer('grid_tau',t.flatten()); self.register_buffer('grid_nu',d.flatten())
        self.register_buffer('dictionary',self.atoms(t.flatten(),d.flatten()))
    def atoms(self,t,d):
        return (torch.exp(2j*math.pi*self.epoch[:,None]*d[...,None,:])[..., :,None,:]
                *torch.exp(-2j*math.pi/self.n*self.pilot[:,None]*t[...,None,:])[...,None,:,:]).flatten(-3,-2)
    def fit(self,D,y):
        eye=torch.eye(D.shape[-1],device=D.device,dtype=D.dtype)
        B=D.mH@D+self.ridge*eye
        chol=torch.linalg.cholesky(B)
        Ki=torch.cholesky_inverse(chol)
        L=torch.cholesky_solve(D.mH,chol)
        c=L@y; r=y-D@c
        energy=r.abs().square().sum((-2,-1))+self.ridge*c.abs().square().sum((-2,-1))
        return Ki,L,c,r,energy
    def estimate(self,z,v):
        B,R,G,K,A,M=z.shape; P=self.paths
        y=z.permute(0,1,2,3,5,4).reshape(-1,2*M,A)
        L=y.shape[0]; nv=v.mean((3,5)).reshape(L,A)
        used=torch.zeros((L,self.dictionary.size(1)),device=y.device,dtype=torch.bool)
        ix=torch.zeros((L,P),device=y.device,dtype=torch.long)
        mask=torch.zeros((L,P),device=y.device,dtype=torch.bool)
        res=y; init=None
        for k in range(P):
            power=(self.dictionary.mH@res).abs().square().mean(-1)/(2*M)**2
            peak,idx=power.masked_fill(used,-1).max(-1)
            if init is None:init=peak.clamp_min(0)
            active=(peak>torch.maximum(self.stop*nv.mean(-1)/(2*M),1e-7*init))
            if k:active=active&mask[:,k-1]
            ix[:,k]=idx;mask[:,k]=active;used.scatter_(1,idx[:,None],True)
            D=self.dictionary[:,ix[:,:k+1]].permute(1,0,2)*mask[:,None,:k+1]
            _,_,_,res,_=self.fit(D,y)
        t=self.grid_tau[ix];d=self.grid_nu[ix];t0=t.clone();d0=d.clone()
        D=self.atoms(t,d)*mask[:,None,:]
        Kinv,Lmat,c,res,F=self.fit(D,y); trajectory=[F.detach().clone()]
        pidx=torch.arange(P,device=y.device).repeat(2)
        pf=-2j*math.pi/self.n*self.pilot.repeat(2)[:,None]
        pt=2j*math.pi*self.epoch.repeat_interleave(M)[:,None]
        for _ in range(self.steps):
            X=torch.cat((pf*D,pt*D),-1)
            cp=c[:,pidx,:]
            # dC=B^-1(X^H R - D^H X C), parameter-wise.
            dc=Kinv[:,:,pidx,None]*(X.mH@res)[:,None,:,:]-(Lmat@X)[:,:,:,None]*cp[:,None,:,:]
            dr=-X[:,:,:,None]*cp[:,None,:,:]-torch.einsum('lnp,lpqa->lnqa',D,dc)
            J=torch.cat((dr.permute(0,1,3,2).reshape(L,-1,2*P),
                         math.sqrt(self.ridge)*dc.permute(0,1,3,2).reshape(L,-1,2*P)),1)
            residual=torch.cat((res.flatten(1),math.sqrt(self.ridge)*c.flatten(1)),1)
            H=(J.mH@J).real; rhs=-(J.mH@residual[...,None]).real.squeeze(-1)
            scale=H.diagonal(dim1=-2,dim2=-1).clamp_min(1e-7).sqrt()
            hs=H/scale[:,:,None]/scale[:,None,:]
            eye=torch.eye(2*P,device=y.device,dtype=H.dtype)
            step=torch.linalg.solve(hs+self.damping*eye,(rhs/scale)[...,None]).squeeze(-1)/scale
            st=step[:,:P].clamp(-.35,.35)*mask; sd=step[:,P:].clamp(-.04,.04)*mask
            # Same bounded region; objective is exact ridge-profiled cost.
            bestt,bestd,bestF=t,d,F
            for a in (1.,.5,.25):
                tt=(t+a*st).clamp(self.lo,self.hi);dd=(d+a*sd).clamp(-self.nu,self.nu)
                _,_,_,_,ff=self.fit(self.atoms(tt,dd)*mask[:,None,:],y)
                take=ff<bestF
                bestt=torch.where(take[:,None],tt,bestt);bestd=torch.where(take[:,None],dd,bestd);bestF=torch.where(take,ff,bestF)
            t,d=bestt,bestd
            D=self.atoms(t,d)*mask[:,None,:]
            Kinv,Lmat,c,res,F=self.fit(D,y);trajectory.append(F.detach().clone())
        self.diagnostics={'tau':t.detach(),'nu':d.detach(),'mask':mask.detach(),'initial_tau':t0.detach(),'initial_nu':d0.detach(),'objective':torch.stack(trajectory).detach()}
        t=t.reshape(B,R,G,P);d=d.reshape(B,R,G,P);mask=mask.reshape(B,R,G,P)
        f=torch.exp(-2j*math.pi/self.n*self.target[None,None,:,:,None]*t[...,None,:])
        tt=torch.exp(2j*math.pi*self.time[:,None]*d[...,None,:])
        full=tt[..., :,None,:]*f[...,None,:,:]*mask[...,None,None,:]
        c=c.reshape(B,R,G,P,A);Lmat=Lmat.reshape(B,R,G,P,2*M)
        h=full@c.unsqueeze(-3)
        vv=(full@Lmat.unsqueeze(-3)).abs().square().sum(-1)[...,None]*nv.reshape(B,R,G,1,1,A)
        return h.transpose(-1,-2),vv.transpose(-1,-2)
    def forward(self,z,v):return self.estimate(z,v)
