import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#555','axes.labelcolor':'#222','xtick.color':'#444','ytick.color':'#444','axes.grid':True,'grid.color':'#e5e5e5','grid.linewidth':0.5})
S=json.load(open('sim_search.json'))
col={'GA':'#257de0','CSA':'#f47230','ACO':'#00b894','RS':'#f2a600'}
ls={'GA':'-','CSA':'--','ACO':'-.','RS':':'}
mk={'GA':'o','CSA':'s','ACO':'^','RS':'D'}
lab={'GA':'GA','CSA':'CSA','ACO':'ACO','RS':'Random search'}
G=32
def series(runs,idx):
    M=np.full((len(runs),G),np.nan)
    for i,r in enumerate(runs):
        h=r['riwayat']
        for g,b,u in h: M[i,g-1]=[b,u][idx]
        last=h[-1][idx+1]
        M[i,h[-1][0]:]=last
    return M
for fname,idx,ylab,scale,ref in [('fig15_search_convergence.pdf',0,'Best validation F1-score',1,0.8121),('fig16_search_efficiency.pdf',1,'Share of space trained (%)',100/3375,None)]:
    fig,ax=plt.subplots(figsize=(3.4,2.4))
    for m in ['GA','CSA','ACO','RS']:
        M=series(S[m],idx)*scale; x=np.arange(1,G+1)
        for row in M: ax.plot(x,row,color=col[m],lw=0.5,alpha=0.25)
        mean=np.nanmean(M,0); ax.plot(x,mean,color=col[m],lw=2,ls=ls[m],marker=mk[m],markevery=6,ms=4,label=lab[m])
    if ref: ax.axhline(ref,color='#333',lw=0.8,ls=(0,(4,3))); ax.text(G,ref+0.0008,'best observed 0.8121',ha='right',va='bottom',fontsize=7,color='#333')
    ax.set_xlabel('Generation'); ax.set_ylabel(ylab); ax.set_xlim(1,G)
    if idx==0: ax.set_ylim(0.77,0.818)
    ax.legend(frameon=False,fontsize=7,loc='lower right' if idx==0 else 'upper left',ncol=2)
    fig.tight_layout(); fig.savefig('figures/'+fname); plt.close(fig)
# calibration
T=json.load(open('tambahan.json')); y=np.array(T['cal']['y'])
fig,ax=plt.subplots(figsize=(3.4,2.6))
ax.plot([0,1],[0,1],color='#999',lw=0.8,ls=(0,(4,3)))
for nm,key,c,l,m in [('Uncalibrated','raw','#257de0','-','o'),('Platt-recalibrated','platt','#f47230','--','s')]:
    p=np.array(T['cal']['GRID'][key]); q=np.quantile(p,np.linspace(0,1,11)); b=np.clip(np.digitize(p,q[1:-1]),0,9)
    xs=[p[b==i].mean() for i in range(10)]; ys=[y[b==i].mean() for i in range(10)]
    ax.plot(xs,ys,color=c,lw=2,ls=l,marker=m,ms=4,label=nm)
ax.set_xlabel('Mean predicted risk (decile)'); ax.set_ylabel('Observed proportion stunted')
ax.set_xlim(0,1); ax.set_ylim(0,1); ax.legend(frameon=False,fontsize=7,loc='upper left')
fig.tight_layout(); fig.savefig('figures/fig_calibration.pdf'); plt.close(fig)
print('ok')
