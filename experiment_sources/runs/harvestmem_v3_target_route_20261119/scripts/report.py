"""Fixed denominators and a route decision; no post-hoc checkpoint selection."""
from common import *
import numpy as np


def check_one(mode):
    spec = json.loads((RUN/'protocol.json').read_text())
    results = [json.loads((RUN/'evals'/mode/'probe'/f"case_{r['id']:05d}.json").read_text()) for r in spec['probe']]
    groups, per_target = [], []
    for layout,n in enumerate(spec['slots']):
        for repetition in range(5):
            models = sorted([r for r in results if r['row']['layout']==layout and r['row']['repetition']==repetition],key=lambda r:r['row']['number'])
            teachers = [json.loads((RUN/'probes'/f"case_{r['row']['id']:05d}.json").read_text()) for r in models]
            assert len(models)==n and len({r['initial_sha256'] for r in models+teachers})==1
            complete_teacher = all(len(r['first16_tcp'])==16 for r in teachers)
            if not complete_teacher:
                groups.append(dict(layout=layout,repetition=repetition,informative=False,reason='teacher_short_window'))
                continue
            refs = np.asarray([r['first16_tcp'] for r in teachers])
            separation = np.sqrt(np.mean(np.sum((refs[:,None]-refs[None,:])**2,axis=-1),axis=-1))
            pairs = separation[np.triu_indices(n,1)]
            separated = float(np.mean(pairs>=spec['check1']['min_teacher_pair_rms_m']))
            informative = separated>=spec['check1']['min_separated_pair_fraction']
            group = dict(layout=layout,repetition=repetition,informative=informative,
                teacher_pair_rms_m=separation.tolist(),separated_pair_fraction=separated)
            groups.append(group)
            for i,r in enumerate(models):
                complete = len(r['first16_tcp'])==16
                if complete:
                    predicted = np.asarray(r['first16_tcp'])
                    distances = np.sqrt(np.mean(np.sum((refs-predicted[None])**2,axis=-1),axis=-1))
                    chosen = int(np.argmin(distances))
                    # A tie or a path that is equally close to every target cannot establish grounding.
                    sorted_dist = np.sort(distances)
                    unique = sorted_dist[1]-sorted_dist[0] > .0001
                else:
                    distances, chosen, unique = np.full(n,np.inf), -1, False
                per_target.append(dict(layout=layout,repetition=repetition,number=i+1,
                    informative=informative,correct=bool(complete and unique and chosen==i),
                    nearest_teacher_number=chosen+1,teacher_rms_m=[float(x) if np.isfinite(x) else None for x in distances]))
    informative_all = bool(groups) and all(g['informative'] for g in groups)
    correct = sum(r['correct'] for r in per_target)
    denominator = len(spec['probe'])
    rate = correct/denominator
    passed = informative_all and rate>=spec['check1']['pass_fraction']
    verdict = 'pass' if passed else 'fail' if informative_all else 'inconclusive'
    result = dict(mode=mode,verdict=verdict,passed=passed,correct=correct,total=denominator,rate=rate,
        threshold=spec['check1'],groups=groups,per_target=per_target)
    write_json(RUN/'evals'/mode/'check1.json',result)
    return result


def check_two(mode):
    spec = json.loads((RUN/'protocol.json').read_text())
    cases = [json.loads((RUN/'evals'/mode/'closed'/f"case_{r['id']:05d}.json").read_text()) for r in spec['evaluation']]
    rows = []
    for layout,n in enumerate(spec['slots']):
        for number in range(1,n+1):
            group = [r for r in cases if r['row']['layout']==layout and r['row']['number']==number]
            assert len(group)==20 and all(r['planner_calls']==0 for r in group)
            picked = sum(r['correct_picked'] for r in group)
            basket = sum(r['specified_in_basket'] for r in group)
            assert basket<=picked
            failures = {reason:sum(r['failure_reason']==reason for r in group) for reason in sorted({r['failure_reason'] for r in group})}
            rows.append(dict(layout=layout,number=number,attempts=20,correct_pick=picked,basket=basket,
                correct_pick_rate=picked/20,basket_rate=basket/20,passed=picked>=19 and basket>=18,failures=failures))
    result = dict(mode=mode,passed=all(r['passed'] for r in rows),per_slot=rows,total=len(cases),
        correct_pick=sum(r['correct_pick'] for r in rows),basket=sum(r['basket'] for r in rows),denominator='all attempts')
    write_json(RUN/'evals'/mode/'check2.json',result)
    return result


def final_report(mode, first, second=None):
    if first['verdict']=='inconclusive':
        route = 'undetermined_teacher_first16_not_informative'
    elif not first['passed']:
        route = 'planner_pregrasp_fallback_target_interface_unresolved'
    elif second['passed']:
        route = 'full_vla'
    else:
        route = 'planner_pregrasp_fallback'
    result = dict(route=route,mode=mode,check1=first,check2=second,
        limitation='Three fixed layouts with fresh offsets; this does not establish unseen-layout, native multi-fruit or real-robot success.')
    write_json(RUN/'decision.json',result)
    lines = ['# 指定果路线判定实验', '',f"路线：`{route}`；最终输入方式：`{mode}`。",'',
        f"检查一：{first['correct']}/{first['total']}，结论 {first['verdict']}。",'']
    if second:
        lines += [f"检查二：摘对 {second['correct_pick']}/{second['total']}；指定果入篮 {second['basket']}/{second['total']}。",'',
            '| 布局 | 果编号 | 摘对 / 20 | 入篮 / 20 | 达标 |','|---|---|---|---|---|']
        lines += [f"| {r['layout']} | {r['number']} | {r['correct_pick']} | {r['basket']} | {r['passed']} |" for r in second['per_slot']]
    lines += ['', '每个果位分别要求摘对 ≥19/20、入篮 ≥18/20；全部尝试进入分母。没有放宽篮筐几何与连续两步释放入篮判定。',
        '', '范围：固定布局、独立扰动的单果目标执行诊断；不等同于原完整 Count 任务成绩。图上标记若启用，来自可见分割真值，尚不代表实际感知能力。']
    (RUN/'report.md').write_text('\n'.join(lines)+'\n')
    return result
