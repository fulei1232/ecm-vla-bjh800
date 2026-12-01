import os,json
from pathlib import Path
D=Path(__file__).resolve().parent;os.environ['MPLCONFIGDIR']=str(D/'mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
import numpy as np
fontpaths=[D.parent/'harvestmem_v3_S2_count_memory_causal_20261116/NotoSansCJK-Regular.ttc',Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')];font=FontProperties(fname=str(next(p for p in fontpaths if p.exists())));fontManager.addfont(font.get_file())
plt.rcParams.update({'font.family':font.get_name(),'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
x=json.loads((D/'diagnosis.json').read_text());fig,axs=plt.subplots(2,2,figsize=(13,8.5));colors=['#a84747','#397797','#c19c45','#6d9676']
for r,c in zip(x['hold_interventions'],colors):
 p=np.asarray(r['probabilities']);label={'native':'原视觉＋原关节','freeze_visual':'冻结视觉，关节继续变化','freeze_state':'视觉继续变化，冻结关节','freeze_both':'视觉和关节均冻结'}[r['mode']]
 axs[0,0].plot(np.arange(411,411+len(p)),p[:,2],label=label,c=c,ls='--' if 'state' in r['mode'] or 'both' in r['mode'] else '-',lw=2)
axs[0,0].set(title='同一正确历史状态：后续视觉使“2”消失',xlabel='原记录帧号（仅用于对齐）',ylabel='读出2的概率',ylim=(-.03,1.08));axs[0,0].legend(frameon=False,fontsize=9,loc='center right')
for mode,c,style in [('repeat232_boundary','#a84747','-'),('repeat221_boundary','#397797','--')]:
 r=next(r for r in x['hidden_grafts'] if r['injected_count']==2 and r['mode']==mode);p=np.asarray(r['probabilities']);axs[0,1].step(np.arange(1,len(p)+1),p.argmax(-1),where='post',label='看新布局232静止画面' if '232' in mode else '看原布局221静止画面',c=c,ls=style,lw=2)
axs[0,1].set(title='注入能读出2的隐藏状态，再输入静止观察',xlabel='接入后的观察次数',ylabel='计数读数',yticks=[0,1,2],ylim=(-.2,2.4));axs[0,1].legend(frameon=False,loc='center right',fontsize=9)
train=[r for r in x['coverage'] if r['split']=='train'];total=sum(r['per_count']['2']['frames'] for r in train);moving=sum(r['per_count']['2']['rest_error_above_0_2'] for r in train)
bars=axs[1,0].bar(['计数2：休息位附近','计数2：明显离开休息位'],[total-moving,moving],color=['#397797','#a84747']);axs[1,0].set(title='训练数据缺口：计到2后从未明显再运动',ylabel='帧数',ylim=(0,410))
for b,v in zip(bars,[total-moving,moving]):axs[1,0].text(b.get_x()+b.get_width()/2,v+8,str(v),ha='center')
axs[1,0].text(.98,.82,'明显离开：任一关节偏离休息位 >0.2 rad\n“2”全部训练帧的最大偏差仅约0.081 rad',ha='right',transform=axs[1,0].transAxes,fontsize=9)
avail=json.loads((D/'available_failure_coverage.json').read_text());sources=['control/density/seed7','control/density/seed37','frozen/density/seed207','control/density/seed1007'];values=[next(r['count2_moving_frames'] for r in avail if r['source'].endswith(s)) for s in sources];bars=axs[1,1].bar(['训练候选7','训练候选37','验证候选207','测试候选1007'],values,color=['#397797','#397797','#c19c45','#6d9676']);axs[1,1].set(title='已有旧失败记录可补缺口：不需要新采集',ylabel='计数2且明显离开休息位的帧数',ylim=(0,2700))
for b,v in zip(bars,values):axs[1,1].text(b.get_x()+b.get_width()/2,v+40,str(v),ha='center')
for ax in axs.flat:ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('独立计数失败诊断：当前视觉覆盖读数，训练缺少“2后运动”',fontsize=17,y=.98)
fig.text(.5,.025,'全部为固定权重CPU诊断；未训练、未改变场景或原VLA。隐藏状态移植与输入冻结是敏感性探针，不是自然闭环成功率。\n建议：事件识别与持久计数分开，只在新事件时写入；保持机制不能代替正确事件识别。',ha='center',fontsize=10,color='#555')
fig.tight_layout(rect=[0,.09,1,.94]);fig.savefig(D/'diagnosis_figure.png',dpi=180);plt.close(fig)
