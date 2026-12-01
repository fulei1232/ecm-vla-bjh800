"""Serialize access to the unchanged production Qwen backend for evaluator workers."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from harness.compiler import QwenBackend

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        body=json.dumps({'status':'ok','model':'Qwen3-VL-4B-Instruct'}).encode()
        self.send_response(200); self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        try:
            request=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            result=self.server.backend.generate(request['messages'],request['schema'])
            payload={'raw':result}; status=200
        except Exception as error:
            payload={'error':repr(error)}; status=500
        body=json.dumps(payload,ensure_ascii=False).encode()
        self.send_response(status); self.send_header('Content-Type','application/json')
        self.end_headers(); self.wfile.write(body)

if __name__=='__main__':
    backend=QwenBackend(Path('/media/fulei/fuleivla/ecm_vla/cache/memharvest_v33/weights/Qwen3-VL-4B-Instruct'),
                        memory_fraction=.36,max_images=8)
    server=HTTPServer(('127.0.0.1',23858),Handler)
    server.backend=backend
    print('Qwen backend ready on 23858',flush=True)
    server.serve_forever()
