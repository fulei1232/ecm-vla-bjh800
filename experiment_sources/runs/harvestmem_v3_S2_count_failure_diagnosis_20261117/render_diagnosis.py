import json,os
from pathlib import Path
R=Path(__file__).resolve().parent;OLD=R.parent/'harvestmem_v3_S2_count_semantic_20261116'
os.environ['MPLCONFIGDIR']=str(R/'mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
import numpy as np
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if not Path(font.get_file()).exists():font=FontProperties(fname=str(R.parent/'harvestmem_v3_S2_count_memory_causal_20261116/NotoSansCJK-Regular.ttc'))
fontManager.addfont(font.get_file());plt.rcParams.update({'font.family':font.get_name(),'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
d=json.loads((R/'diagnosis_results.json').read_text());fig,axs=plt.subplots(2,2,figsize=(13,8.5))
for arm,label,c in [('frozen','原模型成功轨迹','#47779e'),('count_aux','计数模型失败轨迹','#dc8649')]:
    p=OLD/f'closed_loop/{arm}/normal/seed87/filter_trace.jsonl';rows=list(map(json.loads,p.read_text().splitlines()))
    rows=[x for x in rows if 78<=x['memory_audit']['current_step']<=118]
    times=[x['memory_audit']['current_step'] for x in rows]
    close=[next((i+1 for i,a in enumerate(x['predicted_actions']) if a[7]<0),21) for x in rows]
    axs[0,0].plot(times,close,label=label,color=c,lw=2)
axs[0,0].axhspan(0,4,color='#76a987',alpha=.15);axs[0,0].axhline(4,c='#668574',ls='--',lw=1)
axs[0,0].set(title='闭夹一直排在本轮执行范围之外',xlabel='环境步数（seed87）',ylabel='首次预测闭夹在第几个动作',ylim=(0,21),yticks=[1,4,8,12,16,20])
axs[0,0].text(.98,.06,'每轮只执行前4步',transform=axs[0,0].transAxes,ha='right',color='#4f725d');axs[0,0].legend(frameon=False,loc='upper right')
conditions=[('order',0,'顺序\n普通'),('absolute',0,'绝对时间\n普通'),('order',11,'顺序\n重复静止'),('absolute',11,'绝对时间\n重复静止')]
rows=d['factor_probes']['count_aux']['rows'];values=[next(x['first16_rest_error'] for x in rows if x['case']=='early37' and x['t']==194 and x['temporal']==t and x['variant']==v) for t,v,_ in conditions]
bars=axs[0,1].bar(range(4),values,color=['#dc8649','#47779e','#47779e','#dc8649'])
for bar,val in zip(bars,values):axs[0,1].text(bar.get_x()+bar.get_width()/2,max(val+.008,.065),f'{val:.3f}',ha='center')
axs[0,1].axhline(.05,color='#777777',ls='--',lw=1);axs[0,1].set(title='同一早停现场，计数均为1，动作却会翻转',ylabel='前16步目标偏离休息位最大值（rad）',xticks=range(4),xticklabels=[x[2] for x in conditions],ylim=(0,.55))
axs[0,1].text(.98,.92,'seed37，第194步\n虚线以下判为停止',transform=axs[0,1].transAxes,ha='right',va='top',fontsize=9)
g=d['gradient_decomposition']['rows'];points=[30,78,94,164,297];xx=np.arange(5)
for j,(variant,label,color) in enumerate([(0,'普通历史','#47779e'),(11,'重复静止观察','#dc8649')]):
    values=[next(x['weighted_count_to_action_norm_ratio'] for x in g if x['t']==t and x['variant']==variant) for t in points]
    bars=axs[1,0].bar(xx+(j-.5)*.36,values,.36,color=color,label=label)
    for b,v in zip(bars,values):axs[1,0].text(b.get_x()+b.get_width()/2,v+4,f'{v:.0f}',ha='center',fontsize=9)
axs[1,0].set(title='共享记忆编码器承受的局部梯度',ylabel='0.05×计数梯度范数 / 动作梯度范数',xticks=xx,xticklabels=['起步30','接近78','接近94','继续164','停止297'],ylim=(0,370));axs[1,0].legend(frameon=False,loc='upper right',fontsize=9)
models=['frozen','control','count_aux'];cells=[]
for m in models:
    a=d['factor_probes'][m]['rows'];line=[]
    for temporal,variant,_ in conditions:
        row=next(x for x in a if x['case']=='approach87' and x['t']==94 and x['temporal']==temporal and x['variant']==variant)
        line.append(next((i+1 for i,z in enumerate(row['first16_actions']) if z[7]<0),17))
    cells.append(line)
axs[1,1].imshow(cells,cmap='YlOrRd',vmin=1,vmax=17,aspect='auto',alpha=.8)
for i,line in enumerate(cells):
    for j,v in enumerate(line):axs[1,1].text(j,i,'>16' if v==17 else str(v),ha='center',va='center',color='white' if v>12 else '#333333',fontsize=13)
axs[1,1].set(title='同一接近状态（seed87，94步）：首次闭夹序号',xticks=range(4),xticklabels=[x[2] for x in conditions],yticks=range(3),yticklabels=['原模型','动作对照','计数模型'])
axs[1,1].tick_params(axis='both',length=0)
for ax in [axs[0,0],axs[0,1],axs[1,0]]:ax.set_axisbelow(True);ax.grid(axis='y',alpha=.15)
fig.suptitle('Count失败诊断：输入干预与梯度分解（没有训练）',fontsize=17,fontweight='bold',y=.98)
fig.text(.5,.035,'4段原记录精确复现；432次固定权重输入对照；36处原始动作逐值复现。\n输入干预不等于训练消融，反事实动作未执行；梯度为检查点399的10个局部样本，不能换算为训练责任比例。',ha='center',fontsize=10,color='#526070')
fig.tight_layout(rect=[0,.10,1,.94]);fig.savefig(R/'diagnosis_figure.png',dpi=180);plt.close(fig)
