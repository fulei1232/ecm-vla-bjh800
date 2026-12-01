import json,os,sys
from pathlib import Path
p=Path(__file__).resolve().parent;os.environ['MPLCONFIGDIR']=str(p/'mplcache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
raw=p/'raw' if (p/'raw').exists() else p;protocol=json.loads((raw/'protocol.json').read_text());rest=np.array(protocol['rest'])
def read(name):return json.loads((raw/name/'branches.json').read_text())
def curve(ax,rows,joint,label,color,ls='-'):
    ax.plot([s['t'] for s in rows],[s['post']['q'][joint]-rest[joint] for s in rows],label=label,c=color,ls=ls)
fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
b=read('edge_907_7_0')['branches'];ax=axes[0,0]
for name,label,color in [('exact_edge','Edge (archived)','#b3473a'),('exact_control','Control (archived)','#3876a8'),('exact_edge_joint_control','Edge + control J1','#168777')]:
    curve(ax,b[name]['steps'],0,label,color)
ax.axhline(.05,c='.25',ls=':',label='Native position limit');ax.set_title('907 / seed7: first-window J1');ax.set_xlabel('Execution step');ax.set_ylabel('J1 error from rest (rad)');ax.legend(fontsize=8)
b=read('edge_907_37_32')['branches'];a=json.loads((raw/'edge_907_37_32/capture.json').read_text())['archived']['steps'];ax=axes[0,1]
curve(ax,a,4,'Edge (archived)','#b3473a')
curve(ax,b['control']['steps'],4,'Control (recomputed)','#3876a8')
curve(ax,b['archived_joint_gentle']['steps'],4,'Archived edge + gentle J5','#168777')
ax.plot([s['t'] for s in a],[s['raw'][4]-rest[4] for s in a],ls='--',c='#b3473a',alpha=.6,label='Archived edge target')
ax.axhline(.05,c='.25',ls=':');ax.set_title('Same edge state at step32: J5');ax.set_xlabel('Execution step');ax.set_ylabel('J5 error from rest (rad)');ax.legend(fontsize=8)
b=read('edge_907_37_37')['branches'];a=json.loads((raw/'edge_907_37_37/capture.json').read_text());ax=axes[1,0]
for rows,label,color in [(a['archived']['steps'],'Archived edge','#b3473a'),(b['gentle']['steps'],'Gentle expert (all joints)','#168777'),(b['expert']['steps'],'Original return expert','#8b6bb1'),(b['hold']['steps'],'Hold expert (all joints)','#d28b36')]:
    ax.plot([37]+[s['t'] for s in rows],[16]+[s['post']['finish_streak'] for s in rows],label=label,c=color,ls='--' if label.startswith('Hold') else '-')
ax.axhline(40,c='.25',ls=':');ax.set_ylim(-1,42);ax.set_title('Same state at step37: native hold counter');ax.set_xlabel('Execution step');ax.set_ylabel('Consecutive eligible steps');ax.legend(fontsize=8)
d=json.loads((raw/'coverage.json').read_text());ax=axes[1,1]
for source,label,color,marker in [('original_expert','Original return','#3876a8','o'),('actual_deviation','Old recovery (removed)','#8b6bb1','s'),('edge_hold','New hold','#168777','^'),('edge_gentle','New gentle','#d28b36','v')]:
    rows=[s for s in d['arms']['edge']['rows'] if s['record']['event']==907 and s['record'].get('source','original_expert')==source]
    ax.scatter([s['error'][4] for s in rows],[s['error'][1] for s in rows],label=label,c=color,marker=marker,s=40,alpha=.8)
for name,mark in [('edge_907_37_32','step32'),('edge_907_37_37','step37')]:
    q=np.array(read(name)['fork']['facts']['q'][:7])-rest
    ax.scatter(q[4],q[1],marker='x',c='#b3473a',s=90);ax.annotate(mark,(q[4],q[1]),xytext=(-15,8) if mark=='step37' else (-9,-13),textcoords='offset points',fontsize=8)
ax.set_title('907 query-state coverage (two joint projections)');ax.set_xlabel('J5 error from rest (rad)');ax.set_ylabel('J2 error from rest (rad)');ax.legend(fontsize=7,loc='center right')
for ax in axes.flat:ax.grid(alpha=.15)
fig.suptitle('Frozen L2 diagnosis: archived failure, same-state interventions, training coverage',fontsize=12)
fig.savefig(sys.argv[1] if len(sys.argv)>1 else 'outputs/harvestmem_v3_N10_L2_907_diagnosis_20261118.png',dpi=160)
