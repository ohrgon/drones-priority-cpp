"""Publication-exportable exploratory figures from already computed old scores."""
from pathlib import Path
import collections
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

FAMILIES=('BCD','WLG','Zigzag','Strict','Relaxed')
PALETTE=('#0072B2','#E69F00','#56B4E9','#009E73','#CC79A7')

def plot_existing(out,primary='C6'):
    out=Path(out)
    with open(out/'selected_routes.csv',encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['split']=='test' and r['source']=='synthetic' and float(r['lambda_'])==.5]
    if not rows:return
    count=collections.defaultdict(collections.Counter)
    scores=collections.defaultdict(dict)
    for r in rows:
        if r['condition']==primary:count[(r['pattern'],r['tier'])][r['family']]+=1
        if r['condition'] in ('B',primary):scores[(r['pattern'],r['tier'],r['map_id'])][(r['condition'],r['seed'])]=float(r['Jdagger'])
    patterns=sorted({p for p,t in count});tiers=sorted({t for p,t in count})
    if len(patterns)!=18 or len(tiers)!=5:return
    values=np.zeros((5,18));labels={};table=[]
    for j,p in enumerate(patterns):
        for i,t in enumerate(tiers):
            c=count[(p,t)];total=sum(c.values())
            top=min(c,key=lambda k:(-c[k],FAMILIES.index(k) if k in FAMILIES else 99))
            values[i,j]=FAMILIES.index(top);share=100*c[top]/total
            labels[(i,j)]=(top,share)
            table.append(dict(pattern=p,tier=t,total_selections=total,**{f:c[f] for f in FAMILIES},top_family=top,top_share_pct=share))
    with open(out/'type_selection_synthetic_C6_lambda05.csv','w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42})
    fig,ax=plt.subplots(figsize=(18,6.8))
    ax.imshow(values,cmap=ListedColormap(PALETTE),norm=BoundaryNorm(np.arange(-.5,5.5),5),aspect='auto')
    for (i,j),(top,share) in labels.items():
        ax.text(j,i,f'{top}\n{share:.1f}%',ha='center',va='center',fontsize=8.5,color='white' if top in ('BCD','Strict') else '#111111')
    ax.set_xticks(range(18),[p.replace('_',' ') for p in patterns],rotation=42,ha='right')
    ax.set_yticks(range(5),[t.replace('_',' ').capitalize() for t in tiers]);ax.set_ylabel('Density tier')
    ax.set_xticks(np.arange(-.5,18,1),minor=True);ax.set_yticks(np.arange(-.5,5,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=1.3);ax.tick_params(which='minor',bottom=False,left=False)
    ax.set_title('Existing Synthetic Test: most frequently selected method family',loc='left',fontweight='bold',pad=34)
    ax.text(0,1.035,f'Exploratory {primary} selection; λ = 0.5; 8 maps × 3 policy seeds = 24 selections per type. Percentages are selection shares.',transform=ax.transAxes,fontsize=10)
    fig.legend(handles=[Patch(color=c,label=f) for f,c in zip(FAMILIES,PALETTE)],loc='upper right',bbox_to_anchor=(.99,.99),ncol=5,frameon=False)
    fig.subplots_adjust(left=.06,right=.99,top=.79,bottom=.25)
    for ext in ('png','pdf','svg'):fig.savefig(out/f'existing720_type_selection_5x18.{ext}',dpi=220)
    plt.close(fig)
    # Marginal learned-candidate benefit is shown separately, not inferred
    # from how often a learned family wins a type.
    group=collections.defaultdict(list)
    for (p,t,m),v in scores.items():
        b=v.get(('B','deterministic'))
        cc=[value for (cond,seed),value in v.items() if cond==primary]
        if b is not None and len(cc)==3:group[(p,t)].append((np.mean(cc)-b,b))
    gain=np.zeros((5,18))
    for j,p in enumerate(patterns):
        for i,t in enumerate(tiers):
            vv=group[(p,t)];gain[i,j]=100*np.mean([x[0] for x in vv])/np.mean([x[1] for x in vv])
    fig,ax=plt.subplots(figsize=(18,6.8))
    im=ax.imshow(gain,cmap='Blues_r',vmin=min(float(gain.min()),-1e-8),vmax=0,aspect='auto')
    for i in range(5):
        for j in range(18):ax.text(j,i,f'{gain[i,j]:.2f}%',ha='center',va='center',fontsize=8.5,color='white' if gain[i,j]<float(gain.min())*.55 else '#111111')
    ax.set_xticks(range(18),[p.replace('_',' ') for p in patterns],rotation=42,ha='right')
    ax.set_yticks(range(5),[t.replace('_',' ').capitalize() for t in tiers]);ax.set_ylabel('Density tier')
    fig.suptitle('Existing Synthetic Test: score difference from adding learned candidates',x=.075,y=.965,ha='left',fontweight='bold',fontsize=14)
    fig.text(.075,.90,f'Exploratory ({primary} − B) / B mean J at λ = 0.5. Negative values favor {primary}.',fontsize=11)
    fig.text(.075,.857,'Eight maps per type; three policy seeds averaged within map. No new900 results used.',fontsize=10)
    fig.subplots_adjust(left=.075,right=.91,top=.81,bottom=.27)
    cax=fig.add_axes([.927,.32,.012,.44])
    fig.colorbar(im,cax=cax,label='Mean J difference (%)')
    for ext in ('png','pdf','svg'):fig.savefig(out/f'existing720_marginal_gain_5x18.{ext}',dpi=220)
    plt.close(fig)

if __name__=='__main__':
    import sys
    plot_existing(sys.argv[1])
