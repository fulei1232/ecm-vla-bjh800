from pathlib import Path
import json,os
out=Path(__file__).resolve().parent;os.environ['MPLCONFIGDIR']=str(out/'mplcache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=json.loads((out/'traces.json').read_text())
fig,axes=plt.subplots(2,4,figsize=(19,8),layout='constrained')
colors={'control':'#b96534','rebalanced':'#087b8f'}
for row,seed in enumerate((7,37)):
    for arm,label in [('control','Original quota'),('rebalanced','907 rebalanced')]:
        steps=d[f'{arm}_{seed}']['steps'][:112];t=[s['t'] for s in steps]
        for col,(key,j) in enumerate([('velocity',0),('error',3),('error',5),('hold',None)]):
            values=[s[key] if j is None else s[key][j] for s in steps]
            axes[row,col].plot(t,values,color=colors[arm],label=label,lw=1.8)
            if col in (1,2):axes[row,col].plot(t,[s['target_error'][j] for s in steps],color=colors[arm],ls=':',alpha=.6,lw=1)
    for col,title in enumerate(['J1 velocity (rad/s)','J4 rest error (rad)','J6 rest error (rad)','Native consecutive hold']):
        ax=axes[row,col];ax.set_title(f'Seed {seed}: {title}');ax.grid(alpha=.2);ax.set_xlabel('Execution steps');ax.set_xlim(0,112)
        if col==0:ax.axhline(.05,color='gray',ls='--');ax.axhline(-.05,color='gray',ls='--')
        if col==1:ax.axhline(.05,color='gray',ls='--')
        if col==2:ax.axhline(-.05,color='gray',ls='--')
        if col==3:ax.axhline(40,color='gray',ls='--');ax.set_ylim(-1,43)
axes[0,3].legend(loc='upper left')
fig.suptitle('Frozen N=10 L2 checkpoints: held-out anchor 1239\nDotted joint curves are commanded targets; dashed lines are unchanged native thresholds',fontsize=16)
fig.savefig(out/'harvestmem_v3_N10_L2_1239_diagnosis_20261118.png',dpi=160)
