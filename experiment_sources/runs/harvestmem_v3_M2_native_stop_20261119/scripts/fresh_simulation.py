from simulation import *
from simulation import replay as archived_replay
def replay(env,row):
    if not row.get('fresh'):return archived_replay(env,row)
    assert row['split']=='fresh_holdout'
    folder=Path(row['fresh_dir']);meta=json.loads((folder/'capture.json').read_text());frames=np.load(folder/'prefix.npz');env.reset(seed=row['seed']);u=env.unwrapped
    original=u.get_obs;u.get_obs=lambda *a,**kw:{};rest_tcp=np.array(facts(u)['tcp']);rest_q=np.array(u.agent.keyframes['rest'].qpos)
    try:
        for command in frames['commands'][:row['t']]:
            _,_,done,trunc,_=env.step(command);assert not bool(done) and not bool(trunc)
        anchor=facts(u);assert anchor==meta['anchors'][str(row['k'])]
        assert anchor['k']==row['k'] and int(u.layout.n_pick)==row['N']
        return anchor,rest_tcp,rest_q,original
    except BaseException:u.get_obs=original;raise
