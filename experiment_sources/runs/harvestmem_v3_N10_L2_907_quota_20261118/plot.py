import json,os
from pathlib import Path
p=Path(__file__).resolve().parent;os.environ['MPLCONFIGDIR']=str(p/'mplcache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=json.loads((p/'curves.json').read_text());metrics=json.loads((p/'result.json').read_text())
fig,axes=plt.subplots(2,3,figsize=(11,6.5),layout='constrained')
for row,seed in enumerate((7,37)):
    for col,event in enumerate((907,917,918)):
        ax=axes[row,col];status=[]
        for arm,color,label,style in [('initial','#909090','Starting edge checkpoint','--'),('control','#b36a3e','Original quota','-'),('rebalanced','#147482','907 rebalanced','-')]:
            h=d[f'{arm}_{event}_{seed}']['hold'];ax.plot(range(1,len(h)+1),h,color=color,label=label,ls=style)
            case=next(c for c in metrics['evals'][arm]['train']['cases'] if (c['event'],c['seed'])==(event,seed))
            status.append(('Start' if arm=='initial' else 'Ctrl' if arm=='control' else 'New')+(': pass' if case['pair'] else ': fail'))
        ax.set_title(f'Anchor {event} / seed {seed}');ax.set_ylim(-1,46);ax.axhline(40,ls=':',c='.4');ax.set_xlim(0,160)
        ax.set_xlabel('Execution steps (first160)');ax.grid(alpha=.18);ax.text(.02,.96,' | '.join(status),transform=ax.transAxes,ha='left',va='top',fontsize=8)
        if col==0:ax.set_ylabel('Native consecutive hold steps')
axes[0,0].legend(fontsize=7,loc='lower right')
fig.suptitle('N=10 L2: same starting checkpoint, 400 updates per arm\nStrict pair labels include first-window decision and k9 execution')
fig.savefig(p/'harvestmem_v3_N10_L2_907_quota_20261118.png',dpi=160)
