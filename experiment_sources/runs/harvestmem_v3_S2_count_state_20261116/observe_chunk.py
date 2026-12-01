"""Change only feedback frequency; no count-based stopping or action replacement."""
import os
from observe_eval import evaluation
from openpi_client import websocket_client_policy as wcp

chunk=int(os.environ['COUNT_ACTION_CHUNK'])
assert chunk in (4,8,16)
original=wcp.MMEVLAWebsocketClientPolicy.infer

def infer(self,obs):
    result=original(self,obs)
    result['actions']=result['actions'][:chunk]
    return result

wcp.MMEVLAWebsocketClientPolicy.infer=infer

if __name__=='__main__':raise SystemExit(evaluation.main())
