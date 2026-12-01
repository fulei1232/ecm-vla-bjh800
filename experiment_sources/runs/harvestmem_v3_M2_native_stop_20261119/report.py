"""Report registered rates, without checkpoint selection or success gates."""
import json,tarfile
from pathlib import Path
from collections import Counter

ROOT=Path('/media/fulei/fuleivla/ecm_vla')
RUN=ROOT/'runs/harvestmem_v3_M2_native_stop_20261119'
def read(path):return json.loads(path.read_text())
diagnosis=read(RUN/'diagnosis.json');spec=read(RUN/'protocol.json')
output=dict(diagnosis=diagnosis,protocol=spec,teachers=read(RUN/'teacher_summary.json'),samples=read(RUN/'samples/summary.json'),arms={})
lines=['HarvestMem M2：专家锚点与完整执行差距诊断、实际停止状态同预算对照','',
    '固定同一起点 scale_6000，各2000次更新；8继续/8停止；继续样本、N和计数输入逐更新相同。',
    '保持原生40步、0.05rad、0.05rad/s门槛；无逐点修复和100%成功关卡。',
    '既有留出仅用于诊断/回归，新补样仅来自训练布局；主要完整任务评估采用预登记未触碰布局。','',
    '初始状态差距：'+json.dumps(diagnosis['summary'],ensure_ascii=False),'',
    '补样覆盖：'+json.dumps(output['teachers'],ensure_ascii=False),json.dumps(output['samples'],ensure_ascii=False),'']
for arm in ('control','coverage'):
    paired=read(RUN/'evals'/f'{arm}_paired/summary.json')['pairs']
    full=read(RUN/'evals'/f'{arm}_full/summary.json')['episodes']
    results={}
    for source in ('oracle','memory'):
        episodes=[r for r in full if r['count_source']==source]
        writes=[w for r in episodes for w in r['memory_audit']]
        queries=[q for r in episodes for q in r['queries'] if q['decision_active']]
        results[source]=dict(success=sum(r['success'] for r in episodes),episodes=len(episodes),endings=dict(Counter(r['end'] for r in episodes)),
            per_N={n:dict(success=sum(r['success'] for r in episodes if r['N']==n),episodes=sum(r['N']==n for r in episodes)) for n in range(2,11)},
            observed_releases=len(writes),correct_release_counts=sum(w['count_error']==0 for w in writes),
            decision_queries=len(queries),correct_input_counts=sum(q['count_k']==q['true_count'] for q in queries))
        lines.append(f"{arm} / {source}：完整任务 {results[source]['success']}/{len(episodes)}；结局 {results[source]['endings']}")
    regressions={}
    for split in ('old_regression','prior_fresh_regression'):
        rows=[r for r in paired if r['continue_result']['split']==split]
        actual=[r['continue_result'] for r in rows if r['continue_result']['physical_k']==r['continue_result']['N']-1]
        regressions[split]=dict(pairs=len(rows),strict=sum(r['strict_success'] for r in rows),next_basket=sum(r['behavior_success'] for r in actual),next_basket_total=len(actual))
        lines.append(f'{arm} / {split}：{regressions[split]}')
    matched=[(a,b) for a in full if a['count_source']=='oracle' for b in full if b['count_source']=='memory' and (a['layout_seed'],a['noise_seed'])==(b['layout_seed'],b['noise_seed'])]
    output['arms'][arm]=dict(full_metrics=results,regression=regressions,oracle_memory_outcome_matches=sum((a['end'],a['success'])==(b['end'],b['success']) for a,b in matched),full_episodes=full,paired=paired)
    lines.append('')
lines.extend(['计数审计仅限本次实际观察事件；本轮未修改事件关键帧、网络架构、记忆写入器或规划器。',
              '状态分布差异及同预算补样结果支持覆盖诊断；没有单独做图像历史/噪声/关节状态的因果拆分。'])
dest=ROOT/'reports';prefix='harvestmem_v3_M2_native_stop_20261119'
(dest/f'{prefix}_report.txt').write_text('\n'.join(lines)+'\n')
(dest/f'{prefix}_metrics.json').write_text(json.dumps(output,ensure_ascii=False,indent=2))
with tarfile.open(dest/f'{prefix}_evidence.tar.gz','w:gz') as archive:
    for name in ('protocol.json','diagnosis.json','teacher_summary.json','samples/summary.json','script_manifest.json','scripts'):
        archive.add(RUN/name,arcname=name)
    for arm in ('control','coverage'):
        for kind in ('paired','full'):
            folder=RUN/'evals'/f'{arm}_{kind}'
            for file in ('protocol.json','summary.json','server_integrity.json'):
                archive.add(folder/file,arcname=f'evals/{arm}_{kind}/{file}')
(RUN/'reports_complete.json').write_text(json.dumps(dict(complete=True,report=str(dest/f'{prefix}_report.txt'))))
print('\n'.join(lines),flush=True)
