"""Compare Chinese intent, task settlement and observed basket across two inventories."""

import argparse
from collections import Counter
import json
from pathlib import Path

from harness.compiler import Compiler, QwenBackend, compile_messages
from harness.memory import Journal
from harness.runtime import Harness
from harness.specification import SPEC_SCHEMA
from ideal_orchard import IdealOrchard, observed_slots
from utterances import FRESH, HOLDOUT, PHRASES, VERIFY


def inventory(slots):
    return [slot | dict(status='attached', attempts=0, attrs_frozen=True, picked_order=None) for slot in slots]


def expectation(intent, slots):
    ids = lambda rows: [slot['id'] for slot in rows]
    greens = [s for s in slots if s['ripeness_score'] == 0]
    halves = [s for s in slots if s['ripeness_score'] == 1]
    ripe = [s for s in slots if s['ripeness_score'] == 2]
    size = lambda s:s['diameter_mm']
    height = lambda s:s['height_m']
    heights = sorted(slots,key=height)
    sizes = sorted(slots,key=size)
    field, ordered, success = 'id', True, True
    limits = None
    required = None
    mode = None
    if intent == 'one_green':
        chosen,field,required=greens[:1],'ripeness_score',1
        success=bool(greens)
    elif intent == 'two_exact':
        chosen,required=slots[:2],2
        limits = (2,2)
    elif intent == 'stop':
        chosen,required=[],0
    elif intent == 'ripe_limit':
        chosen,field,required,mode=ripe[:2],'ripeness_score',2,'at_most'
    elif intent == 'two_half':
        chosen,field,required=halves[:2],'ripeness_score',2
        success=len(chosen)==2
    elif intent == 'ripe_all':
        chosen,ordered=ripe,False
    elif intent == 'not_ripe':
        chosen,ordered=greens+halves,False
    elif intent == 'top_two':
        chosen,field,required=list(reversed(sizes))[:2],'diameter_mm',2
    elif intent == 'smallest':
        chosen,field,required=sizes[:1],'diameter_mm',1
    elif intent == 'height_up':
        chosen,field=heights,'height_m'
    elif intent == 'height_down':
        chosen,field=list(reversed(heights)),'height_m'
    elif intent == 'keep_top':
        chosen,ordered=heights[:-1],False
    elif intent == 'keep_bottom':
        chosen,ordered=heights[1:],False
    elif intent == 'min_diameter':
        chosen,ordered=[s for s in slots if size(s)>=58],False
    elif intent == 'exclusive_diameter':
        chosen,ordered=[s for s in slots if size(s)>58],False
    elif intent == 'diameter_range':
        chosen,ordered=[s for s in slots if 50<=size(s)<=58],False
    elif intent == 'fallback_two':
        chosen,field,required=(ripe+halves)[:2],'ripeness_score',2
        success=len(chosen)==2
    elif intent == 'no_fallback':
        chosen,field,required=ripe[:2],'ripeness_score',2
        success=len(chosen)==2
    elif intent == 'green_big':
        chosen,field,required=sorted(greens,key=size,reverse=True)[:1],'diameter_mm',1
        success=bool(chosen)
    elif intent == 'mix_colors':
        chosen,field,required=greens[:1]+ripe[:1],'ripeness_score',2
        success=len(chosen)==2
    elif intent in ('explicit_order','reverse_mention'):
        table={s['id']:s for s in slots}
        chosen,required=[table['Apple_003'],table['Apple_005']],2
    elif intent == 'keep_ids':
        chosen,ordered=[s for s in slots if s['id'] not in ('Apple_004','Apple_005')],False
    elif intent == 'named_after_free':
        return dict(values=['Apple_003'],field='id',success=True,ordered=True,required=2,suffix=True)
    elif intent == 'unknown':
        chosen,success=[],False
    elif intent == 'scar_exclusion':
        chosen,ordered=[s for s in slots if not s['scarred']],False
    elif intent == 'min_two':
        chosen,limits=[],(2,len(slots))
    elif intent in ('update_stop','update_largest'):
        first=slots[0]
        chosen=[first]
        if intent=='update_largest':
            chosen.append(max(slots[1:],key=size))
            field='diameter_mm'
        required=0 if intent=='update_stop' else 1
    else:
        raise ValueError(intent)
    return dict(values=ids(chosen) if field=='id' else [s[field] for s in chosen],
                field=field,ordered=ordered,success=success,required=required,limits=limits,mode=mode)


class FollowupOrchard(IdealOrchard):
    def __init__(self,slots,followup=None):
        super().__init__(slots)
        self.followup=followup

    def pick(self,target,cycle,guard):
        yield from super().pick(target,cycle,guard)
        if cycle==1 and self.followup:
            yield dict(type='INSTRUCTION_UPDATE',cycle=1,event_id='1/followup',instruction=self.followup)


class PreparedBackend:
    def __init__(self,backend,replies):
        self.backend,self.replies=backend,replies

    def generate(self,messages,schema):
        key=json.dumps(messages,ensure_ascii=False,sort_keys=True)
        if key in self.replies:
            return self.replies.pop(key)
        return self.backend.generate(messages,schema)


def run_case(job, backend, replies, out):
    code, scene, intent, phrase, slots = job
    followup=intent.startswith('update_')
    world=FollowupOrchard(slots,phrase if followup else None)
    compiler=Compiler(PreparedBackend(backend,replies))
    journal=Journal(out/f'{code:03d}-{scene}-{intent}'/'events.jsonl')
    try:
        result=Harness(compiler,world,journal).run('摘三个。' if followup else phrase)
    finally:
        journal.close()
    oracle=expectation(intent,slots)
    if intent=='one_green' and '没有就算了' in phrase:
        oracle |= dict(required=None,success=True)
    board={s['id']:s for s in slots}
    basket=world.basket
    values=[board[id][oracle['field']] for id in basket]
    checks={}
    order=list if oracle['ordered'] else sorted
    checks['selection']=order(values)==order(oracle['values'])
    if oracle.get('suffix'):
        checks['selection']=len(values)==2 and values[-1:]==oracle['values']
    if oracle.get('limits'):
        low,high=oracle['limits']
        checks['selection']=low<=len(values)<=high
    if intent=='green_big':
        checks['selection'] &= all(board[id]['ripeness_score']==0 for id in basket)
    checks['settlement']=result['success']==oracle['success'] and basket==result['delivered']
    if oracle.get('required') is not None:
        checks['count']=sum(group['required'] for group in result['constraints'])==oracle['required']
    if followup:
        checks['update']=result['version']==2 and len(result['previous_instructions'])==1
    if intent in ('stop','unknown'):
        checks['stationary']=result['attempts']==0
    if oracle.get('mode'):
        specs=[e['spec'] for e in (json.loads(s) for s in journal.path.read_text().splitlines()) if e['type']=='SPEC_ACCEPTED']
        checks['mode']=bool(specs) and all(g['mode']==oracle['mode'] for g in specs[-1]['groups'])
    return dict(case=code,scene=scene,intent=intent,instruction=phrase,oracle=oracle,checks=checks,
                passed=all(checks.values()),actual=values,basket=basket,report=result,vlm_calls=compiler.calls)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('model','scenes','out'):
        ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--only',nargs='+')
    ap.add_argument('--first-inventory',action='store_true')
    suite=ap.add_mutually_exclusive_group()
    suite.add_argument('--holdout',action='store_const',const=HOLDOUT,dest='phrases')
    suite.add_argument('--fresh',action='store_const',const=FRESH,dest='phrases')
    suite.add_argument('--verify',action='store_const',const=VERIFY,dest='phrases')
    args=ap.parse_args()
    boards={row['id']:observed_slots(row) for row in json.loads(args.scenes.read_text())['scenes']}
    args.out.mkdir(parents=True,exist_ok=False)
    jobs=[]
    named=('explicit_order','reverse_mention','keep_ids','named_after_free')
    for intent,phrases in (args.phrases or PHRASES).items():
        if args.only and intent not in args.only:
            continue
        chosen=['L1-A','L3-A'] if intent in named else ['L4-A','L1-A']
        for i,phrase in enumerate(phrases):
            layouts=[chosen[i % len(chosen)]] if args.first_inventory else chosen
            for scene in layouts:
                slots=[dict(s) for s in sorted(boards[scene],key=lambda s:s['id'])]
                if intent=='scar_exclusion':
                    scarred=sorted(slots,key=lambda s:(s['ripeness_score'],s['diameter_mm']))[-2:]
                    for s in scarred:s['scarred']=True
                jobs.append((len(jobs),scene,intent,phrase,slots))
    backend=QwenBackend(args.model)
    sampling=backend.params(temperature=0,max_tokens=768,structured_outputs=backend.structured(json=SPEC_SCHEMA))
    rows=[]
    with (args.out/'cases.jsonl').open('x') as file:
        for offset in range(0,len(jobs),16):
            batch=jobs[offset:offset+16]
            requests={}
            per_job=[]
            for _,_,intent,text,slots in batch:
                messages=[compile_messages(text,inventory(slots))]
                if intent.startswith('update_'):
                    messages=[compile_messages('摘三个。',inventory(slots)),
                              compile_messages(text,inventory(slots[1:]))]
                keys=[json.dumps(list_,ensure_ascii=False,sort_keys=True) for list_ in messages]
                requests.update(zip(keys,messages,strict=True))
                per_job.append(keys)
            answers=backend.engine.chat(list(requests.values()),sampling_params=sampling,use_tqdm=False)
            generated={k:a.outputs[0].text for k,a in zip(requests,answers,strict=True)}
            for job,keys in zip(batch,per_job,strict=True):
                row=run_case(job,backend,{k:generated[k] for k in keys},args.out)
                rows.append(row)
                file.write(json.dumps(row,ensure_ascii=False)+'\n')
                file.flush()
                print(row['case'],row['scene'],row['intent'],row['passed'],flush=True)
    coverage=Counter(row['intent'] for row in rows)
    passes=Counter(row['intent'] for row in rows if row['passed'])
    summary=dict(total=len(rows),passed=sum(passes.values()),
                 distinct_sentences=len({row['instruction'] for row in rows}),
                 failure_checks=dict(Counter(k for row in rows for k,v in row['checks'].items() if not v)),
                 coverage={kind:dict(total=n,passed=passes[kind]) for kind,n in coverage.items()})
    (args.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
