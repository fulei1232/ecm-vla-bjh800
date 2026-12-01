import fcntl
import os
import record_showcase

old = record_showcase.Pi05PolicyClient.predict
def one_predict(self,*args,**kwargs):
    with open(os.environ['E2E_POLICY_LOCK'], 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return old(self,*args,**kwargs)
record_showcase.Pi05PolicyClient.predict=one_predict
record_showcase.DEFAULT_SHOWCASE_CASES = [record_showcase.DEFAULT_SHOWCASE_CASES[1]]
record_showcase.main()
