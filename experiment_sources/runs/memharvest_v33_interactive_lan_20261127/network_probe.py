"""Inspect this pod's own service mapping permission; never print credentials."""
import json
import os
from pathlib import Path
import ssl
import urllib.request
import urllib.error

account = Path('/var/run/secrets/kubernetes.io/serviceaccount')
namespace = (account/'namespace').read_text().strip()
api = 'https://' + os.environ['KUBERNETES_SERVICE_HOST'] + ':' + os.environ['KUBERNETES_SERVICE_PORT']
context = ssl.create_default_context(cafile=str(account/'ca.crt'))
token = (account/'token').read_text().strip()
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),urllib.request.HTTPSHandler(context=context))

def request(path, data=None):
    req = urllib.request.Request(api+path,data=json.dumps(data).encode() if data is not None else None,
        headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
    try:
        with opener.open(req,timeout=10) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        return dict(code=error.code,reason=json.load(error).get('reason'))

pod = request('/api/v1/namespaces/'+namespace+'/pods/'+os.environ['HOSTNAME'])
print(json.dumps(dict(namespace=namespace,pod_access=pod.get('code',200),
    labels=pod.get('metadata',{}).get('labels'),node=pod.get('spec',{}).get('nodeName')),ensure_ascii=False))
for verb in ('get','list','create'):
    result=request('/apis/authorization.k8s.io/v1/selfsubjectaccessreviews',dict(
        apiVersion='authorization.k8s.io/v1',kind='SelfSubjectAccessReview',
        spec=dict(resourceAttributes=dict(namespace=namespace,verb=verb,resource='services'))))
    print(json.dumps(dict(verb=verb,result=result.get('status',result))))
