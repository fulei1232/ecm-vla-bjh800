import os,json
from pathlib import Path
R=Path(__file__).resolve().parent;os.environ['MPLCONFIGDIR']=str(R/'mpl_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
import numpy as np
fontpaths=[R.parent/'harvestmem_v3_S2_count_memory_causal_20261116/NotoSansCJK-Regular.ttc',Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')]
font=FontProperties(fname=str(next(p for p in fontpaths if p.exists())));fontManager.addfont(font.get_file())
plt.rcParams.update({'font.family':font.get_name(),'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
d=json.loads((R/'experiment_results.json').read_text());fig,ax=plt.subplots(2,3,figsize=(15,8.5));blue='#397494';red='#bb514b';orange='#d8963c'
curve=d['count_training_curves'];ax[0,0].plot([x['step'] for x in curve],[x['loss'] for x in curve],color=blue,lw=2);ax[0,0].set(title='只训练独立计数分支：800步',xlabel='优化更新',ylabel='计数 CE',yscale='log');ax[0,0].text(.95,.92,'4×A100\n原执行模型更新数：0',ha='right',va='top',transform=ax[0,0].transAxes)
rows=[x for x in d['count_offline_gate']['test']['rows'] if x['variant']==0];names=['布局221','布局232','未抓到1197','早停1007','超采1197','原成功87'];vals=[100*x['query_accuracy'] for x in rows]
bars=ax[0,1].bar(np.arange(6),vals,color=[blue if v>=95 else red for v in vals]);ax[0,1].set(title='留出轨迹：正常历史计数正确率',ylabel='查询准确率（%）',ylim=(0,113),xticks=np.arange(6),xticklabels=names);ax[0,1].tick_params(axis='x',labelrotation=30);ax[0,1].axhline(95,c='#888',ls='--',lw=1)
for b,v in zip(bars,vals):ax[0,1].text(b.get_x()+b.get_width()/2,v+2,f'{v:.1f}',ha='center',fontsize=9)
closed=d['closed_loop_results'];v=[6,closed['successes']];bars=ax[0,2].bar(['原稳定模型','冻结原模型＋计数旁路'],v,color=[blue,'#6c9983']);ax[0,2].set(title='原场景、原结束规则：闭环回归',ylabel='成功回合',ylim=(0,7.5),yticks=range(7))
for b,n in zip(bars,v):ax[0,2].text(b.get_x()+b.get_width()/2,n+.1,f'{n}/6',ha='center')
maxerr=max(x['first4_joint_max_difference_from_original'] for x in closed['rows']);ax[0,2].text(.5,.14,f'实际前4步最大关节差：{maxerr:g} rad\n计数旁路不改动作',ha='center',transform=ax[0,2].transAxes)
controls=d['count_failure_diagnosis']['memory_controls'];x=np.arange(2);w=.34
for j,(mode,label,c) in enumerate([('full','原长度',blue),('same_length_initial_padding','补齐到相同长度',orange)]):
 vals=[100*np.mean([r['prediction']==r['count'] for r in controls if r['name']==name and r['mode']==mode]) for name in ['expert_214','expert_232']]
 bars=ax[1,0].bar(x+(j-.5)*w,vals,w,label=label,color=c)
 for b,v in zip(bars,vals):ax[1,0].text(b.get_x()+b.get_width()/2,v+2,f'{v:.0f}%',ha='center',fontsize=9)
ax[1,0].set(title='相同当前观察，替换1颗／2颗历史',ylabel='读数正确率',ylim=(0,120),xticks=x,xticklabels=['验证布局214','测试布局232']);ax[1,0].legend(frameon=False,loc='upper right',fontsize=8)
p=json.loads((R/'count_predictions/test_overpick1197_v0.json').read_text());ax[1,1].step(range(len(p['true_counts'])),p['true_counts'],where='post',label='物理入篮数',color=blue,lw=2);ax[1,1].step(range(len(p['predictions'])),p['predictions'],where='post',label='独立分支读数',color=red,lw=1.5,ls='--');ax[1,1].set(title='超采记录：正确读出2后又退回1',xlabel='仿真帧（仅绘图，不输入分支）',ylabel='计数',yticks=[0,1,2],ylim=(-.15,2.4));ax[1,1].legend(frameon=False,fontsize=9,loc='upper left')
cr=sorted(closed['rows'],key=lambda x:x['policy_seed']);xx=np.arange(6)
for j,(key,label,c) in enumerate([('count_readout_accuracy_all_queries','全部查询',blue),('count_readout_accuracy_ready_queries','休息位决策窗口',orange)]):ax[1,2].bar(xx+(j-.5)*w,[100*r[key] for r in cr],w,label=label,color=c)
ax[1,2].set(title='旁路计数在实际闭环中的读数',xlabel='策略随机种子',ylabel='准确率（%）',ylim=(0,115),xticks=xx,xticklabels=[r['policy_seed'] for r in cr]);ax[1,2].legend(frameon=False,fontsize=8,loc='lower right')
for a in ax.flat:a.grid(axis='y',alpha=.15);a.set_axisbelow(True)
fig.suptitle('Count最小修复：执行路径保住了，计数泛化尚未通过',fontsize=17,fontweight='bold',y=.98)
fig.text(.5,.025,'复用3个训练布局及已有失败记录；不改场景和连续40帧结束规则。\n计数分支独立接收冻结视觉特征和关节／夹爪历史；尚未训练或连接决策适配器。6次闭环只代表单布局工程回归。',ha='center',fontsize=10,color='#555')
fig.tight_layout(rect=[0,.085,1,.94]);fig.savefig(R/'result_figure.png',dpi=180);plt.close(fig)
