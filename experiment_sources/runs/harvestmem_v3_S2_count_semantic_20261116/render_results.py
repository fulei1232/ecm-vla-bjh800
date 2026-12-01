import json,os
from pathlib import Path
R=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(R/'mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
import numpy as np
fontpaths=[R.parent/'harvestmem_v3_S2_count_memory_causal_20261116/NotoSansCJK-Regular.ttc',Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]
font=FontProperties(fname=str(next(p for p in fontpaths if p.exists())));fontManager.addfont(font.get_file())
plt.rcParams.update({'font.family':font.get_name(),'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
d=json.loads((R/'experiment_results.json').read_text());gate=d['offline_gate'];curves=d['training_curves']
fig,axs=plt.subplots(2,2,figsize=(13,8.5));blue='#47779e';orange='#dc8649'
for arm,label,c in [('control','动作训练对照',blue),('count_aux','计数实验组',orange)]:
 a=curves[arm];axs[0,0].plot([x['logged_step_index']+1 for x in a],[x['flow_loss'] for x in a],label=label,color=c,lw=2)
axs[0,0].set(title='动作拟合损失',xlabel='优化更新次数',ylabel='Flow matching loss',yscale='log');axs[0,0].legend(frameon=False)
a=curves['count_aux'];axs[0,1].plot([x['logged_step_index']+1 for x in a],[x['count_accuracy']*100 for x in a],color=orange,lw=2)
axs[0,1].set(title='训练批次的计数读出准确率',xlabel='优化更新次数',ylabel='准确率（%）',ylim=(0,105));axs[0,1].text(.97,.08,'训练准确率不等于闭环成功率',transform=axs[0,1].transAxes,ha='right',fontsize=10,color='#555555')
models=['frozen','control','count_aux'];labels=['原模型','动作对照','计数实验'];x=np.arange(3);width=.34
for j,(key,label,c) in enumerate([('native_pair_action_accuracy','正常历史',blue),('time_variant_pair_action_accuracy','静止观察重复',orange)]):
 values=[gate['test_models'][m][key]*100 for m in models]
 bars=axs[1,0].bar(x+(j-.5)*width,values,width,label=label,color=c)
 for bar,v in zip(bars,values):axs[1,0].text(bar.get_x()+bar.get_width()/2,v+2,f'{v:.0f}%',ha='center',fontsize=10)
axs[1,0].set(title='测试布局：两种历史均触发正确动作',ylabel='成对案例成功率（%）',ylim=(0,117),xticks=x,xticklabels=labels)
axs[1,0].axhline(90,color='#6b7280',lw=1,ls='--');axs[1,0].legend(frameon=False,loc='upper left',fontsize=9)
closed=d['closed_loop_results']['summary']
for j,(mode,label,c) in enumerate([('normal','正常历史',blue),('density','静止观察重复',orange)]):
 values=[closed[m][mode]['successes'] for m in models];bars=axs[1,1].bar(x+(j-.5)*width,values,width,label=label,color=c)
 for bar,v in zip(bars,values):axs[1,1].text(bar.get_x()+bar.get_width()/2,v+.12,f'{v}/6',ha='center',fontsize=10)
axs[1,1].set(title='主布局：原生结束规则下的闭环',ylabel='成功回合数',ylim=(0,7.1),xticks=x,xticklabels=labels,yticks=range(7));axs[1,1].legend(frameon=False,loc='upper right',fontsize=9)
for ax in axs.flat:ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
fig.suptitle('Count：计数辅助监督与记忆决策验证（两组各400步）',fontsize=17,fontweight='bold',y=.98)
fig.text(.5,.035,'实验组同时采用顺序编码、历史增强、成对训练和计数辅助监督；这不是辅助损失的单项消融。\n离线测试2个布局，其中1个通过严格成对匹配；闭环为固定主布局、每条件6个策略种子。任务均为两颗果。',ha='center',fontsize=10,color='#525f70')
fig.tight_layout(rect=[0,.10,1,.94]);fig.savefig(R/'result_figure.png',dpi=180);plt.close(fig)
