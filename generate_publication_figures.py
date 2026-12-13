"""Generate every in-manuscript result figure from archived numeric inputs."""
from pathlib import Path
import json,ast
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
B=Path(__file__).resolve().parent; S=B/'supplement'; H=S/'display_sources'; F=B/'manuscript/figures'
F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'axes.labelsize':9,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.titlesize':9,'savefig.facecolor':'white'})
blue='#0D5278';orange='#A55320';gray='#606973';green='#287461';purple='#75528C'
a=pd.read_csv(S/'full_coded_link.csv');p=pd.read_csv(S/'final_profile.csv')
conds=[(v,e) for v in (3,30,60) for e in (5,15)]
def link(k,v,e):return a[(a.method==k)&(a.speed_kmh==v)&(a.ebno_db==e)].iloc[0]
# Fig. 1: final paired NMSE difference. Each point and CI is taken directly from final cohort.
fig,ax=plt.subplots(figsize=(3.45,2.7),layout='constrained')
for k,lab,col,marker,shift in [('rkhs_lin_tuned','Tuned RKHS-L',blue,'o',-.13),('offgrid','Off-grid SOMP',orange,'s',.13)]:
 for i,(v,e) in enumerate(conds):
  x=link(k,v,e);lo,hi=ast.literal_eval(x.gain_ci);g=x.gain_corrected_db
  ax.errorbar(g,i+shift,xerr=[[g-lo],[hi-g]],fmt=marker,ms=3.8,color=col,elinewidth=1,capsize=2.4,label=lab if i==0 else None)
ax.axvline(0,color='0.5',lw=.85,ls='--');ax.set_yticks(range(6),[f'{v} km/h, {e} dB' for v,e in conds]);ax.invert_yaxis();ax.set_xlabel('C/GC NMSE gain (dB)');ax.grid(axis='x',alpha=.2);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.17),ncol=2,frameon=False,fontsize=7.6);fig.savefig(F/'final_paired_gains.pdf');plt.close(fig)
# Fig. 2: final profiling, exactly two measured batch sizes, points and lines only as guide.
fig,axs=plt.subplots(1,3,figsize=(7.05,2.65),layout='constrained')
meth=[('corrected','SDDE-C',gray,'o','--'),('gc','SDDE-GC',blue,'o','-'),('rkhs_lin','RKHS-L',orange,'s','-'),('rkhs_lin_tuned','RKHS-L tuned',purple,'D','--')]
for ax,metric,y in zip(axs,['p50_ms','peak_allocated_mib','board_j_per_realization'],['Warm batch p50 (ms)','Peak allocated (MiB)','Board energy (J/realization)']):
 for k,lab,col,mark,ls in meth:
  q=p[p.method==k].sort_values('batch');ax.plot([1,4],q[metric],marker=mark,color=col,linestyle=ls,lw=1.3,ms=4,label=lab)
 ax.set_xticks([1,4]);ax.set_xlim(.8,4.2);ax.set_xlabel('Batch size');ax.set_ylabel(y);ax.set_yscale('log');ax.grid(axis='y',which='major',alpha=.25)
axs[0].legend(loc='upper left',fontsize=7,frameon=False);fig.savefig(F/'final_profile.pdf');plt.close(fig)
# Fig. 3: all reported processed pilot comparators, same 800-frame records (not a new field cohort).
j=json.loads((H/'exp9_real_results.json').read_text())['tests']
fig,axs=plt.subplots(1,2,figsize=(7.1,3.1),layout='constrained',sharey=True)
ks=['SDDE_core','RKHS_avg','RKHS_lin','RKHS_lin_dev_tuned','LS_linear','LS_flat','LMMSE_fixed_DFT','LMMSE_empirical_affine','public_receiver_identity']
labs=['SDDE core','RKHS-A','RKHS-L','RKHS-L tuned','LS linear','LS flat','LMMSE DFT','LMMSE empirical','Receiver identity']
for ax,n,title in zip(axs,['processed_sss_residual_holdout','processed_edge_residual_holdout'],['Wideband SSS','Narrowband edge']):
 d=j[n]['heldout_prediction_error_db']; y=np.arange(len(ks));vv=[d[k] for k in ks]
 for i,(k,v) in enumerate(zip(ks,vv)):
  col=blue if k=='SDDE_core' else gray
  ax.plot(v,i,'o',color=col,ms=4.7 if i==0 else 3.6)
  ax.text(v-.18 if v>-.5 else v+.22,i,f'{v:.2f}',va='center',ha='right' if v>-.5 else 'left',fontsize=7.1,color=col)
 ax.set_yticks(y,labs);ax.set(xlim=(-16,1),xlabel='Pilot prediction error (dB)',title=title);ax.grid(axis='x',alpha=.2)
axs[0].invert_yaxis();fig.savefig(F/'measured_processed.pdf');plt.close(fig)
# Fig. 4: archived measured IQ replay; no claim of actual relativistic motion.
rows=json.loads((H/'exp10_hybrid_relativistic_results.json').read_text())['rows']
rows=sorted((x for x in rows if x['beta']==.9999),key=lambda x:x['residual_cfo_hz'])
fig,ax=plt.subplots(figsize=(3.45,2.5),layout='constrained')
for k,lab,col,mark in [('SDDE_core','SDDE',blue,'o'),('RKHS_lin_dev_tuned','RKHS-L tuned',orange,'s'),('LMMSE_empirical_affine','LMMSE empirical',green,'^'),('LS_flat','LS flat',gray,'D')]:
 ax.plot([x['residual_cfo_hz']/1000 for x in rows],[x[k] for x in rows],marker=mark,label=lab,color=col,lw=1.15,ms=3.6)
ax.axhline(0,color='.5',lw=.7);ax.set_xscale('symlog',linthresh=1);ax.set_xticks([0,2,20,200,2000],['0','2','20','200','2000']);ax.set(xlabel='Residual CFO (kHz, symlog)',ylabel='Pilot prediction error (dB)');ax.grid(alpha=.2);ax.legend(frameon=False,loc='upper left',fontsize=7);fig.savefig(F/'relativistic_replay.pdf');plt.close(fig)
print('Generated four figures directly from final or distinct archived measured records.')
