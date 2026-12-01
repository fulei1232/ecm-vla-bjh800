"""Training-only full executions, retaining causal image/state prefixes."""
from full_rollout import *


class CollectionTrial(FullTrial):
    def begin(self):
        super().begin()
        self.frames=[self.front.copy()];self.wrists=[self.wrist.copy()];self.states=[self.state.copy()]
        self.target_t=None

    def emit(self,command,source,labels=None):
        try:
            event=super().emit(command,source,labels)
        finally:
            self.frames.append(self.front.copy());self.wrists.append(self.wrist.copy());self.states.append(self.state.copy())
        if event['release_complete'] and facts(self.u)['k']==self.row['N'] and self.target_t is None:
            self.target_t=self.step_count
        if self.target_t is not None and self.step_count>=self.target_t+160:
            self.end='collection_window';raise Finished()
        return event

    def run(self):
        result=super().run()
        assert self.row['split']=='train'
        assert len(self.frames)==self.step_count+1
        path=self.path/'frames.npz'
        np.savez_compressed(path,front=np.stack(self.frames),wrist=np.stack(self.wrists),state=np.stack(self.states))
        result.update(target_t=self.target_t,prompt=self.prompt,frames_sha256=sha(path),training_collection_only=True)
        write_json(self.path/'result.json',result)
        return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,required=True);args=p.parse_args()
    env,_=make_env('count')
    try:
        for pair in spec['pairs'][args.worker::spec['workers']]:
            path=RUN/'results'/f"pair_{pair['pair_id']:03d}.json"
            if path.exists():continue
            write_json(path,CollectionTrial(env,pair,0,args.worker).run())
    finally:
        env.close()
