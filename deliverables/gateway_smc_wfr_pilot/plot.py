import argparse, pathlib
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
parser=argparse.ArgumentParser();parser.add_argument('indir');parser.add_argument('outbase');parser.add_argument('--dt',default='1e-4');parser.add_argument('--expected',type=int,required=True);args=parser.parse_args()
files=sorted(pathlib.Path(args.indir).glob('seed_*.csv'));assert len(files)==args.expected
D=pd.concat([pd.read_csv(f) for f in files],ignore_index=True);assert len(D)==args.expected*3*401 and np.isfinite(D.select_dtypes('number')).all().all();assert (D.groupby(['seed','method']).size()==401).all();assert (D.groupby(['seed','method']).t.max()==40).all();assert not D.duplicated(['seed','method','t']).any()
labels=['ABF','ABF + FR (birth–death)','ABF + SMC-WFR']; colors=['#2474AB','#D55E00','#009E73']; names=['eF','eMean','eMarg']; titles=['(a) Free energy','(b) Mean force','(c) Marginal of $\\xi$'];ylabs=[r'$e_F(t)$',r"$e_{F'}(t)$",r'$e_\xi(t)$'];
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.75,'axes.labelsize':11,'axes.titlesize':12,'legend.fontsize':10,'pdf.fonttype':42,'figure.facecolor':'white','savefig.facecolor':'white'})
fig,axs=plt.subplots(1,3,figsize=(12.1,4.1));fig.subplots_adjust(left=.075,right=.988,top=.75,bottom=.19,wspace=.34);
for ax,metric,title,ylab in zip(axs,names,titles,ylabs):
 for i,(label,col) in enumerate(zip(labels,colors)):
  q=D[D.method==i].pivot(index='t',columns='seed',values=metric);a=q.to_numpy();lo,med,hi=np.quantile(a,[.25,.5,.75],axis=1);t=q.index.to_numpy();ax.plot(t,med,color=col,label=label,lw=1.9);ax.fill_between(t,lo,hi,color=col,alpha=.14,linewidth=0)
 ax.set(title=title,xlabel='Time $t$',ylabel=ylab,yscale='log',xlim=(0,40));ax.set_xticks([0,10,20,30,40]);ax.grid(axis='y',which='major',color='#d9dfe3',lw=.6,alpha=.75);ax.yaxis.set_minor_formatter(NullFormatter());
# common histogram IID noise reference (root expected squared RMS, not expected RMS)
axs[2].axhline(np.sqrt(44/512)/3.6,color='#555555',linestyle='--',lw=1,alpha=.7,label='IID uniform RMS floor')
fig.legend(handles=axs[0].lines,labels=labels,loc='upper center',bbox_to_anchor=(.5,.90),ncol=3,frameon=False)
fig.suptitle('Entropic gateway | histogram ABF and marginal Fisher–Rao',fontsize=13,fontweight='bold',y=.98);fig.supxlabel(f'{args.expected} matched seeds  •  K = 512  •  Δt = {args.dt}  •  median and interquartile range',fontsize=9,color='#4c5661',y=.035)
base=pathlib.Path(args.outbase);fig.savefig(str(base)+'.png',dpi=240,bbox_inches='tight');fig.savefig(str(base)+'.pdf',bbox_inches='tight');plt.close(fig)
D['method']=D.method.map(dict(enumerate(labels)));D.to_csv(str(base)+'_data.csv',index=False)
s=[]
for (seed,method),g in D.groupby(['seed','method'],sort=False):
 g=g.sort_values('t');d=g.iloc[-1];s.append(dict(seed=seed,method=method,integrated_eF=np.trapezoid(g.eF,g.t),final_eF=d.eF,final_eMean=d.eMean,final_eMarg=d.eMarg,final_ancestor_ess_fraction=d.ancestor_ess_fraction,replacements=d.replacements))
S=pd.DataFrame(s);S.to_csv(str(base)+'_summary.csv',index=False);print(S.groupby('method',sort=False).median(numeric_only=True).to_string());p=S.pivot(index='seed',columns='method',values='integrated_eF');print('Paired median reduction vs ABF:', (1-p.div(p['ABF'],axis=0)).median().to_string());print('Paired SMC vs BD:',(1-p[labels[2]]/p[labels[1]]).median(),'wins',(p[labels[2]]<p[labels[1]]).sum());print('Paired wins vs ABF:',p.lt(p['ABF'],axis=0).sum().to_string())
