"""Exact-output gate for two identical L20 policy replicas."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request
import numpy as np

INPUTS = Path('/media/fulei/fuleivla/ecm_vla/runs/memharvest_v33_harness_recovery_20261126/hardware-fairness-20261130')


def assert_equal_responses(left, right):
    a = np.asarray(left['actions'], dtype=np.float32)
    b = np.asarray(right['actions'], dtype=np.float32)
    assert a.shape == b.shape and a.ndim == 2 and a.shape[1] == 8, (a.shape, b.shape)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert a.tobytes() == b.tobytes(), f'Replica actions differ: maximum absolute difference {float(np.max(np.abs(a-b)))}'
    assert left.get('self_check') == right.get('self_check'), 'Replica self-check outputs differ'
    return hashlib.sha256(a.tobytes()).hexdigest()


def validate_replicas(scope, checkpoint, ports=(23857, 23860)):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    health = [json.load(opener.open(f'http://127.0.0.1:{port}/health', timeout=10)) for port in ports]
    assert health[0] == health[1], health
    assert health[0]['checkpoint'] == str(checkpoint)
    rows = []
    for item in json.loads((INPUTS/'fixed-policy-inputs.json').read_text()):
        payload = (INPUTS/f"fixed-policy-{item['case']}.npz").read_bytes()
        assert hashlib.sha256(payload).hexdigest() == item['sha256']
        outputs = []
        for repeat in range(2):
            for port in ports:
                request = urllib.request.Request(f'http://127.0.0.1:{port}/infer?' + item['query'], data=payload, headers={'Content-Type':'application/octet-stream'})
                started = time.monotonic()
                result = json.load(opener.open(request, timeout=180))
                outputs.append(result)
                rows.append(dict(case=item['case'], repeat=repeat, port=port, input_sha256=item['sha256'], wall_s=round(time.monotonic()-started, 6), server_s=result['latency_s']))
        for output in outputs[1:]:
            assert_equal_responses(outputs[0], output)
        digest = assert_equal_responses(outputs[0], outputs[1])
        for row in rows[-4:]:
            row['action_sha256'] = digest
    report = dict(status='PASSED', ports=list(ports), checkpoint=str(checkpoint), health=health[0], cases=3, repeats_per_replica=2, exact_actions_and_self_checks=True, requests=rows)
    (scope/'replica-equivalence.json').write_text(json.dumps(report, indent=2)+'\n')
    return report


def self_test():
    a={'actions':[[0.0]*8], 'self_check':{'p':0.5}}
    assert_equal_responses(a, a)
    b={'actions':[[0.0]*7+[0.001]], 'self_check':{'p':0.5}}
    try:
        assert_equal_responses(a,b)
    except AssertionError:
        pass
    else:
        raise AssertionError('Mismatch was not rejected')
    for n in (9,18,54):
        shards=[list(range(w,n,8)) for w in range(8)]
        flat=[i for shard in shards for i in shard]
        assert sorted(flat)==list(range(n)) and len(flat)==len(set(flat))
        assert sum(len(s) for s in shards[:4])+sum(len(s) for s in shards[4:])==n
    print('REPLICA_VALIDATION_TESTS_PASSED')


if __name__=='__main__':
    self_test()
