from simulation import *

assert not (RUN/'protocol.json').exists(), 'Do not overwrite a registered experiment'
for sub in ('scripts', 'logs', 'teachers', 'probes', 'samples', 'checkpoints', 'evals'):
    (RUN/sub).mkdir(parents=True, exist_ok=True)
slots = [len(sample_layout('count', s).fruits) for s in BASE_SEEDS]
rows = {}
for split, repetitions, seed_base in [('train',50,6100000), ('probe',5,7100000), ('eval',20,8100000)]:
    cases = []
    for layout, n in enumerate(slots):
        for repetition in range(repetitions):
            # All target choices see precisely the same geometry within a repetition.
            seed = seed_base + layout*10000 + repetition
            geometry(layout, seed)
            order = np.random.default_rng(seed+991).permutation(n) + 1
            for number in order:
                cases.append(dict(id=len(cases), split=split, layout=layout, number=int(number),
                    repetition=repetition, geometry_seed=seed, noise_seed=7 if repetition%2==0 else 37))
    rows[split] = cases
spec = dict(version=1, base_checkpoint=str(CHECKPOINT), layout_seeds=BASE_SEEDS, slots=slots,
    jitter_per_axis_m=[-.025,.025], geometry_filter='spacing >=9cm, twig clearance, initial image order unchanged; no outcome filtering',
    training=rows['train'], probe=rows['probe'], evaluation=rows['eval'],
    updates=2000, batch_size=16, peak_lr=5e-5, warmup_steps=100, train_seed=42,
    trainable='entire action expert branch 1 plus action/time projections; vision, language branch 0 and history encoder frozen',
    per_slot_teacher_attempts=50, per_slot_evaluation_attempts=20, evaluation_budget=1300,
    check1=dict(steps=16, matching='nearest teacher 16-step TCP trajectory on identical state and noise',
        min_teacher_pair_rms_m=.002, pass_fraction=.90, min_separated_pair_fraction=.80,
        interpretation='predeclared operational check, not the user closed-loop thresholds; ambiguous teacher paths => inconclusive'),
    check2=dict(correct_pick_rate=.95, specified_fruit_basket_rate=.90, denominator='all 20 attempts per fruit per layout',
        receipt_steps=2, wrong_fruit_invalidates_both=True),
    execution='30 identical observation steps, then VLA only; no planner calls in model evaluation',
    scope='single specified fruit to native bounded basket; wind and replenishment disabled; not a multi-fruit Count completion claim',
    marker='only if number check1 fails: visible target segmentation centroid ring; oracle annotation interface diagnostic, not SAM3',
    branch_budget='both modes start K0/11999, same trajectories, sample order, optimizer and 2000 updates',
    route='check1 pass and check2 pass => full VLA; number check1 fail => marker; check1 pass and check2 fail => planner pregrasp fallback',
    no_new_holdout_tuning=True)
write_json(RUN/'protocol.json', spec)
print('REGISTERED', slots, {k:len(v) for k,v in rows.items()}, flush=True)
