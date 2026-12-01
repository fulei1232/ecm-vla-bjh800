import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

run=Path(__file__).resolve().parent
root=run.parent.parent
stem='harvestmem_v3_N10_L2_coverage_20261118'
m=json.loads((root/'reports'/(stem+'_metrics.json')).read_text())
sets=[('train_gate','Original anchors · seeds 7, 37'),('train_expanded','Original anchors · seeds 101, 211'),('fresh_holdout','Fresh layouts · seeds 7, 37')]
fig,axes=plt.subplots(1,3,figsize=(13.5,4.6),sharey=True,layout='constrained')
for ax,(split,title) in zip(axes,sets):
    labels=[];values=[];texts=[];colors=[]
    for arm,color in [('control','#5c7188'),('coverage','#148b80')]:
        e=m['evaluations'].get(f'{arm}_400_{split}')
        if e:
            for s in e['per_seed']:
                labels.append(('Control' if arm=='control' else 'Coverage')+f"\nseed {s['seed']}")
                values.append(s['strict_pairs']/s['pairs']);texts.append(f"{s['strict_pairs']}/{s['pairs']}");colors.append(color)
    if values:
        bars=ax.bar(np.arange(len(values)),values,color=colors,width=.65)
        ax.set_xticks(np.arange(len(values)),labels,fontsize=9)
        for b,t in zip(bars,texts): ax.text(b.get_x()+b.get_width()/2,b.get_height()+.025,t,ha='center',fontsize=11)
    else:
        ax.text(.5,.5,'Not evaluated\nOriginal gate not passed',ha='center',va='center',transform=ax.transAxes)
        ax.set_xticks([])
    ax.set_title(title,fontsize=11);ax.set_ylim(0,1.15);ax.spines[['top','right']].set_visible(False)
    ax.set_yticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%']);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
axes[0].set_ylabel('Strict paired success')
fig.suptitle('N=10 L2 coverage comparison · 400 updates per arm',fontsize=16)
fig.supxlabel('Native 40-step stop + paired continue; physical-k10 continue is semantic-only. Only gate-qualified arms advance.',fontsize=9)
path=root/'reports'/(stem+'.png');fig.savefig(path,dpi=180);print(path)
