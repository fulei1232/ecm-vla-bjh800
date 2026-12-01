from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

run=Path(__file__).resolve().parent;root=run.parent.parent;stem='harvestmem_v3_M2_scale_20261118'
m=json.loads((root/'reports'/(stem+'_metrics.json')).read_text())
fig,axes=plt.subplots(1,2,figsize=(15,5.2),layout='constrained')
old={ (p['stop_result']['event_id'],p['stop_result']['noise_seed']):p for p in m['evaluations']['baseline_fresh']['pairs'] }
new={ (p['stop_result']['event_id'],p['stop_result']['noise_seed']):p for p in m['evaluations']['scale_fresh']['pairs'] }
data=[]
for label,pool,color in [('Initial',old,'#687b8f'),('Scale 6000',new,'#128b7b')]:
    values=[]
    for n in range(2,11):
        ks=[k for k in old if k in new and old[k]['stop_result']['N']==n];values.append((sum(pool[k]['strict_success'] for k in ks),len(ks)))
    data.append((label,values,color))
full=[]
for source,label,color in [('oracle','Oracle count','#687b8f'),('memory','Autonomous count','#377bc2')]:
    values=[]
    for n in range(2,11):
        s=next(v for v in m['full_by_N'] if v['source']==source and v['N']==n);values.append((s['success'],s['episodes']))
    full.append((label,values,color))
for ax,groups,title,ylabel in zip(axes,[data,full],['Matched fresh anchor pairs\nSame layouts, physical N−1 anchors, seed 7','Full native tasks from reset\nOne fresh layout per N, seeds 7 and 37'],['Strict paired success','Native task success']):
    x=np.arange(9)
    for j,(label,values,color) in enumerate(groups):
        y=[a/b if b else 0 for a,b in values];bars=ax.bar(x+(j-.5)*.36,y,.34,label=label,color=color)
        for bar,(a,b) in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+.025,f'{a}/{b}' if b else 'N/A',ha='center',fontsize=8)
    ax.set_xticks(x,[str(n) for n in range(2,11)]);ax.set_xlabel('Target N');ax.set_ylabel(ylabel)
    ax.set_ylim(0,1.25);ax.set_yticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%'])
    ax.set_title(title,fontsize=12);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    ax.legend(loc='upper right',frameon=False,fontsize=9)
fig.suptitle('Mixed-N coverage training and autonomous count memory',fontsize=16)
fig.supxlabel('Native acceptance criteria unchanged; fixed 6000 updates; no retries to force 100%. Geometry-assisted planner retained.',fontsize=9)
dest=root/'reports'/(stem+'.png');fig.savefig(dest,dpi=180);print(dest)
