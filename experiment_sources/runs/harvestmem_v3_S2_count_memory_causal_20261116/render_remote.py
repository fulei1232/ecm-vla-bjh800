from pathlib import Path
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, fontManager
R=Path(__file__).resolve().parent;OUT=R
font=FontProperties(fname=str(R/'NotoSansCJK-Regular.ttc'))
fontManager.addfont(font.get_file())
plt.rcParams.update({'font.family':font.get_name(),'font.size':11,'axes.unicode_minus':False})
summary=json.loads((R/'summary.json').read_text());matched=json.loads((R/'matched_probe_corrected.json').read_text())
clock=json.loads((R/'clock_metrics.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(15,5.1),gridspec_kw={'width_ratios':[1.1,1,1]})
fig.patch.set_facecolor('#f7f9fc')
colors=['#2166ac','#d95f02'];modes=['full','clear','replace_zero','tile_current'];labels=['完整历史','清空过去帧','起始画面\n替换历史','当前画面\n重复填满']
counts=[sum(r['mode']==m and r['outcome']=='success' for r in summary['rows']) for m in modes]
ax=axes[0];bars=ax.bar(np.arange(4),counts,color=['#2166ac','#87929f','#d95f02','#329580'],width=.65)
ax.set_xticks(np.arange(4),labels);ax.set_ylim(0,6.8);ax.set_yticks(range(7));ax.set_ylabel('成功次数（同一组 6 个种子）');ax.set_title('闭环：原生结束规则')
for b,n in zip(bars,counts):ax.text(b.get_x()+b.get_width()/2,n+.15,f'{n}/6',ha='center',fontweight='bold')
for idx,kind in ((1,'visual'),(2,'clock')):
 ax=axes[idx]
 for j,condition in enumerate(['swap_one','swap_two'] if kind=='visual' else [164,297]):
  vals=[];allv=[]
  for phase,t in [('continue',164),('stop_correct',297)]:
   if kind=='visual':v=[r['first16_max_target_rest_error'] for r in matched if r['phase']==phase and r['mode']==condition]
   else:v=next(r['rest_error_max_over_first16_per_seed'] for r in clock if r['visual']=='full' and r['current_step']==t and r['history_clock_endpoint']==condition)
   vals.append(np.mean(v));allv.append(v)
  x=np.arange(2)+(j-.5)*.32
  label=(['一颗果历史','两颗果历史'][j] if kind=='visual' else ['时间编码→164','时间编码→297'][j])
  ax.bar(x,vals,width=.28,color=colors[j],label=label,alpha=.87)
  for xx,v in zip(x,allv):ax.scatter(xx+np.linspace(-.055,.055,len(v)),v,color='#263238',s=15,zorder=3)
 ax.axhline(.05,color='#6b7280',ls='--',lw=1)
 ax.set_xticks([0,1],['当前已入篮 1 颗\n第164步','当前已入篮 2 颗\n第297步'])
 ax.set_ylim(0,.75);ax.set_ylabel('前16步预测目标的最大 rest 偏差 / rad')
 ax.set_title('换历史画面，保持时间' if kind=='visual' else '换时间编码，保持画面')
 ax.legend(loc='upper right',frameon=False,fontsize=9)
for ax in axes:
 ax.set_facecolor('white');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('Count 单布局：历史消融与时间编码对照',fontsize=17,fontweight='bold',y=.98)
fig.text(.5,.02,'同一检查点；4步反馈、平滑0.5、每回合固定噪声。右两图为同观测动作预测，每条件3种子；16步预测并非16步闭环执行。',ha='center',fontsize=10,color='#525f70')
fig.tight_layout(rect=[0,.08,1,.92]);fig.savefig(OUT/'Count计数记忆对照_20261116.png',dpi=170);plt.close(fig)
