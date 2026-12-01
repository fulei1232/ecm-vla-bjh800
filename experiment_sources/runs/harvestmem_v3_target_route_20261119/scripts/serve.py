import argparse
import traceback
from multiprocessing.connection import Listener
from model_io import *

parser = argparse.ArgumentParser()
parser.add_argument('--mode', choices=['number','marker'], required=True)
parser.add_argument('--checkpoint')
parser.add_argument('--dest', required=True)
args = parser.parse_args()
dest = RUN/'evals'/args.dest
model, policy, output = build_policy()
checkpoint = RUN/'checkpoints'/f'{args.checkpoint or args.mode}.npz'
if args.checkpoint != 'base':
    load_weights(model,checkpoint)
    digest = sha(checkpoint)
else:
    digest = 'unadapted_K0'
model.eval()
sessions = {}
queries = 0
sock = socket_path(args.mode)
assert not sock.exists(), f'Existing server socket: {sock}'
listener = Listener(str(sock),family='AF_UNIX',authkey=b'target-route-local')
write_json(dest/'server_ready.json',dict(pid=os.getpid(),mode=args.mode,checkpoint=str(checkpoint),sha256=digest))
print('READY',args.mode,digest,flush=True)
try:
    while True:
        conn = listener.accept()
        try:
            req = conn.recv()
            op = req['op']
            if op == 'reset':
                p = session(policy,req['noise_seed'])
                add_frames(p,req['images'],req['states'])
                assert p.step_idx == 30
                sessions[req['worker']] = dict(policy=p,q=0,noise_seed=req['noise_seed'])
                result = dict(step=30)
            elif op == 'infer':
                session_data = sessions[req['worker']]
                p = session_data['policy']
                add_frames(p,req['images'],req['states'])
                assert p.step_idx == req['t']
                key = jax.random.key(session_data['noise_seed'])
                if session_data['q']:
                    key = jax.random.fold_in(key,session_data['q'])
                p._sample_kwargs = dict(noise=jax.random.normal(key,(1,20,32)),num_steps=10)
                out = p.infer(req['obs'])
                actions = np.asarray(out['actions'])
                assert actions.shape == (20,8) and np.isfinite(actions).all()
                result = dict(actions=actions,query=session_data['q'],history_last_t=p.step_idx)
                session_data['q'] += 1
                queries += 1
            elif op == 'finish':
                assert args.checkpoint=='base' or sha(checkpoint)==digest
                result = dict(queries=queries,checkpoint_sha256=digest,no_optimizer=True)
                write_json(dest/'server_integrity.json',result)
            else:
                raise ValueError(op)
            conn.send(dict(ok=True,result=result))
            if op == 'finish':
                break
        except BaseException:
            error = traceback.format_exc()
            print(error,flush=True)
            conn.send(dict(ok=False,error=error))
        finally:
            conn.close()
finally:
    listener.close()
    sock.unlink(missing_ok=True)
