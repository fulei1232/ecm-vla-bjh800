import argparse
import traceback
from simulation import *
from fruit_picking.solver import FruitPickSolver, PlanningFailure
from fruit_picking.canonical_solver import configure

class Finished(Exception):
    pass


def teacher(trial, row, probe=False):
    trial.reset(row)
    reason = None
    def emit(action, labels):
        step = trial.step(action, labels['phase'], guard=False)
        if (probe and len(trial.trace) == 46) or (not probe and trial.delivered):
            raise Finished()
        if step['terminated'] or step['truncated']:
            raise PlanningFailure(f"native termination: {step['reason']}")
    solver = FruitPickSolver(trial.env, emit, ik_mode='canonical_v31', ik_seed=0, ik_candidates=64)
    configure(solver, {'settle_steps':2})
    try:
        solver.pick(trial.target, 0, 1)
        solver.hold(12, {'phase':'settle', 'target':trial.target, 'subgoal':'wait for basket receipt'})
    except Finished:
        pass
    except PlanningFailure as exc:
        reason = str(exc)
    result = trial.result()
    result.update(row=row, teacher_failure=reason, usable=bool(trial.delivered), planner_calls=len(solver.trajectory_audit))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    spec = json.loads((RUN/'protocol.json').read_text())
    rows = spec['probe' if args.probe else 'training']
    if args.limit is not None:
        rows = rows[:args.limit]
    trial = Trial()
    try:
        for row in rows[args.worker::args.workers]:
            dest = RUN/('probes' if args.probe else 'teachers')/f"case_{row['id']:05d}"
            if dest.with_suffix('.json').exists():
                continue
            result = teacher(trial, row, args.probe)
            if not args.probe and result['usable']:
                trial.save_frames(dest.with_suffix('.npz'))
                result['frames_sha256'] = sha(dest.with_suffix('.npz'))
            write_json(dest.with_suffix('.json'), result)
            print('TEACHER', row['id'], row['layout'], row['number'], result['usable'], result['steps'], result['teacher_failure'], flush=True)
    finally:
        trial.close()
