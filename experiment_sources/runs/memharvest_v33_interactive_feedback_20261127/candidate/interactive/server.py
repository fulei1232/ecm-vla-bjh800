"""LAN console for Qwen + Harness + MuJoCo."""

import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import re
import queue
import subprocess
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
from PIL import Image

from harness.compiler import Compiler, QwenBackend
from harness.memory import Journal
from harness.runtime import Harness
from online_perception import OnlinePerceptor, Sam3Client
from pi05_policy import Pi05PolicyClient
from vla_executor import VlaOrchardExecutor
from viewer import FreeViewer, camera_parameters
from decisions import DecisionTrace


class Session:
    def __init__(self, repo, collection, storage, model, policy_url, sam3_url):
        self.repo, self.collection, self.storage = repo, collection, storage
        self.scenes = {scene['id']:scene for scene in json.loads((collection/'scenes.json').read_text())['scenes']}
        self.scene_counts = {id:{level:sum(bool(f['present']) and f.get('ripeness_score')==level
                                          for f in scene['slots']) for level in (0,1,2)}
                             for id,scene in self.scenes.items()}
        self.model = model
        self.policy = Pi05PolicyClient(policy_url)
        self.perceptor = OnlinePerceptor(Sam3Client(sam3_url))
        self.lock = threading.Lock()
        self.phase = 'loading'
        self.job = None
        self.pending = None
        self.events = []
        self.revision = 0
        self.preview = None
        self.report = None
        self.basket = []
        self.fruit = []
        self.film = False
        self.error = None
        self.scene = next(iter(self.scenes))
        self.viewer = FreeViewer()
        self.trace = DecisionTrace()
        self.decision_file = None
        self.updated_at = None
        self.policy_info = None

    def snapshot(self):
        with self.lock:
            return dict(phase=self.phase,job=self.job,events=self.events[-28:],revision=self.revision,
                        report=self.report,basket=self.basket,fruit=self.fruit,film=self.film,error=self.error,
                        scenes=list(self.scenes),scene=self.scene,pending=self.pending,execution_mode='vla',
                        decisions=self.trace.entries,observed=list(self.trace.nodes.values()),
                        target=self.trace.target,spec=self.trace.spec,viewer=self.viewer.metadata(),
                        updated_at=self.updated_at,scene_counts=self.scene_counts,policy=self.policy_info,
                        result_summary=self.trace.result_summary(self.report))

    def publish_frame(self, world):
        env, _, wrist, _ = world.render_sensors()
        self.viewer.publish(world.model, world.data)
        canvas = np.empty((480,1000,3), dtype=np.uint8)
        canvas[:,:640] = env
        canvas[:,640:] = (15,24,23)
        canvas[60:420,640:] = np.asarray(Image.fromarray(wrist).resize((360,360)))
        stream = BytesIO()
        Image.fromarray(canvas).save(stream,format='JPEG',quality=85)
        with self.lock:
            self.preview = stream.getvalue()
            self.revision += 1
            self.updated_at = time.time()
        return canvas

    def select_scene(self, scene):
        if not isinstance(scene,str) or scene not in self.scenes:
            raise ValueError('请选择有效场景。')
        with self.lock:
            if self.phase not in ('idle','finished','failed'):
                raise ValueError('执行中不能切换场景。')
            self.phase, self.scene = 'previewing', scene
            self.job = self.report = self.error = None
            self.film = False
            self.basket, self.fruit, self.events = [], [], []
            self.trace = DecisionTrace()
        threading.Thread(target=self.prepare_scene,args=(scene,),daemon=True).start()

    def prepare_scene(self, scene):
        world = None
        try:
            world = VlaOrchardExecutor(self.repo,self.collection,self.scenes[scene],self.policy,seed=5200000)
            self.publish_frame(world)
        except Exception as error:
            import traceback
            traceback.print_exc()
            with self.lock:
                self.error = str(error)
        finally:
            if world is not None:
                world.close()
            with self.lock:
                self.phase = 'failed' if self.error else 'idle'

    def start(self, scene, instruction):
        if not isinstance(scene,str) or scene not in self.scenes:
            raise ValueError('请选择场景。')
        if not isinstance(instruction,str) or not 1 <= len(instruction.strip()) <= 360:
            raise ValueError('请输入 1 至 360 字的采摘指令。')
        with self.lock:
            if self.phase not in ('idle','finished','failed'):
                raise ValueError('仿真正在准备或执行。')
            self.phase = 'starting'
            self.job = datetime.now().strftime('%H%M%S') + '-' + uuid4().hex[:8]
            self.pending, self.events, self.revision = None, [], self.revision + 1
            self.preview, self.report, self.error = None, None, None
            self.basket, self.film = [], False
            self.fruit = []
            self.scene = scene
            self.trace = DecisionTrace()
            job = self.job
        threading.Thread(target=self.run,args=(job,scene,instruction.strip()),daemon=True).start()
        return job

    def update(self, instruction):
        if not isinstance(instruction,str) or not 1 <= len(instruction.strip()) <= 360:
            raise ValueError('请输入 1 至 360 字的采摘指令。')
        with self.lock:
            if self.phase != 'picking' or self.pending:
                raise ValueError('可在当前摘取动作进行时提交一次更新。')
            self.pending = instruction.strip()

    def take_instruction(self):
        with self.lock:
            self.phase = 'verifying'
            update, self.pending = self.pending, None
            return update

    def on_event(self, kind, values):
        with self.lock:
            entry = self.trace.record(kind, values)
            if entry is not None and self.decision_file is not None:
                self.decision_file.write(json.dumps(entry,ensure_ascii=False,allow_nan=False)+'\n')
                self.decision_file.flush()
        labels = {
            'COMPILING':'解析指令', 'SPEC_ACCEPTED':'规约已通过校验', 'COMPILATION_REJECTED':'指令未通过校验',
            'PICK_DISPATCHED':'执行采摘', 'VERDICT':'核验', 'INSTRUCTION_UPDATE':'更新指令',
            'BASKET_INCONSISTENT':'果篮数量核验不一致', 'EXECUTION_STOPPED':'停止派发', 'SETTLEMENT':'完成结算'
        }
        if kind not in labels:
            return
        with self.lock:
            if kind=='COMPILING':
                self.phase='compiling'
            elif kind=='PICK_DISPATCHED':
                self.phase='picking'
            message = labels[kind]
            if 'target' in values:
                message += f' · {values["target"]}'
            if kind=='COMPILATION_REJECTED':
                message += ' · ' + values['error'].splitlines()[0][:140]
            elif kind=='BASKET_INCONSISTENT':
                message += f' · 预期 {len(values["expected"])} 颗，实测 {len(values["observed"])} 颗'
            if kind=='VERDICT':
                verdict = values['verdict']
                terms = {'delivered':'已交付','miss':'抓空','wrong_fruit':'错摘','unverified':'待核验',
                         'dropped_or_lost':'离开果位，交付未确认','timeout':'超时'}
                message += ' · ' + terms.get(verdict['status'],verdict['status'])
                if verdict.get('delivered'):
                    self.basket = [*self.basket, verdict['delivered']]
            self.events.append(message)
            self.events = self.events[-100:]

    def on_live_event(self, event):
        # Display failures must not change the robot's control or authoritative receipts.
        try:
            self.on_event('EXECUTOR_EVENT', {'event':event})
        except Exception:
            import traceback
            traceback.print_exc()

    def run(self, job, scene, instruction):
        directory = self.storage/job
        directory.mkdir(parents=True)
        world = journal = encoder = None
        frame_count = 0
        session = self

        class LiveJournal(Journal):
            def append(self,kind,**values):
                super().append(kind,**values)
                session.on_event(kind,values)

        try:
            with self.lock:
                self.decision_file = (directory/'decisions.jsonl').open('x',encoding='utf-8')
            encoder = subprocess.Popen(
                ['ffmpeg','-v','error','-f','rawvideo','-pixel_format','rgb24','-video_size','1000x480',
                 '-framerate','10','-i','pipe:0','-an','-c:v','libx264','-threads','2','-preset','veryfast',
                 '-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(directory/'replay.mp4')],
                stdin=subprocess.PIPE)

            journal = LiveJournal(directory/'events.jsonl')
            policy_info = self.policy.health()
            with self.lock:
                self.policy_info = policy_info
            world = VlaOrchardExecutor(self.repo,self.collection,self.scenes[scene],self.policy,
                                       perceptor=self.perceptor,next_instruction=self.take_instruction,
                                       seed=5200000,evidence_dir=directory/'evidence',on_live_event=self.on_live_event)
            def draw():
                nonlocal frame_count
                canvas = self.publish_frame(world)
                encoder.stdin.write(canvas.tobytes())
                frame_count += 1
            step = world._step_physics
            def filmed_step(arm, jaw):
                step(arm,jaw)
                draw()
            world._step_physics = filmed_step
            draw()
            compiler = Compiler(self.backend)
            diagnose = compiler.diagnose_failure
            def visible_diagnosis(target, telemetry, images):
                self.on_event('VLM_DIAGNOSIS_STARTED',dict(target=target,telemetry=telemetry,image_count=len(images)))
                return diagnose(target,telemetry,images)
            compiler.diagnose_failure = visible_diagnosis
            report = Harness(compiler,world,journal).run(instruction)
            draw()
            evidence = dict(instruction=instruction,scene=scene,report=report,basket=report['delivered'],
                            judge=world.judge_truth(),motion=[t.__dict__ for t in world.traces],
                            vlm_calls=compiler.calls,execution_mode='vla',policy=policy_info,
                            gripper_design=world.gripper_design,ui_summary=self.trace.result_summary(report))
            (directory/'result.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
            with self.lock:
                self.report=report
                self.basket=report['delivered']
        except Exception as error:
            import traceback
            traceback.print_exc()
            with self.lock:
                self.error=str(error)
        finally:
            if journal is not None:
                journal.close()
            if world is not None:
                world.close()
            if encoder is not None:
                try:
                    encoder.stdin.close()
                except BrokenPipeError:
                    pass
                encoded = encoder.wait(timeout=40)==0
            else:
                encoded=False
            with self.lock:
                if self.decision_file is not None:
                    self.decision_file.close()
                    self.decision_file = None
                self.pending=None
                self.film=encoded and frame_count>1
                self.phase='failed' if self.error else 'finished'


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        if self.command=='POST' or self.path=='/':
            super().log_message(format,*args)

    def response(self, status, content_type, body, headers=None):
        self.send_response(status)
        self.send_header('Content-Type',content_type)
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(body)))
        for key,value in (headers or {}).items():
            self.send_header(key,str(value))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):
            pass

    def reply(self,status,content):
        self.response(status,'application/json; charset=utf-8',json.dumps(content,ensure_ascii=False).encode())

    def do_GET(self):
        if self.path=='/':
            self.response(200,'text/html; charset=utf-8',self.server.page)
        elif self.path=='/api/state':
            self.reply(200,self.server.session.snapshot())
        elif self.path.split('?',1)[0]=='/api/view.jpg':
            try:
                camera = camera_parameters(urlsplit(self.path).query)
                picture, sequence, sim_time = self.server.session.viewer.render(camera)
                self.response(200,'image/jpeg',picture,{'X-Sim-Frame':sequence,'X-Sim-Time':sim_time})
            except ValueError as error:
                self.reply(400,{'error':str(error)})
            except (queue.Full,TimeoutError,RuntimeError) as error:
                self.reply(503,{'error':str(error) or '三维渲染繁忙，请稍后重试。'})
        elif self.path.split('?',1)[0]=='/api/preview.jpg':
            with self.server.session.lock:
                image=self.server.session.preview
            if image is None:
                self.send_error(404)
            else:
                self.response(200,'image/jpeg',image)
        elif match:=re.fullmatch(r'/runs/(\d{6}-[a-f0-9]{8})/(replay\.mp4|result\.json|events\.jsonl|decisions\.jsonl)',self.path):
            self.artifact(match[1],match[2])
        else:
            self.send_error(404)

    def artifact(self, job, name):
        path=self.server.session.storage/job/name
        if not path.is_file():
            return self.send_error(404)
        if name!='replay.mp4':
            return self.response(200,'application/json; charset=utf-8',path.read_bytes())
        size=path.stat().st_size
        first,last,status=0,size-1,200
        if request:=self.headers.get('Range'):
            match=re.fullmatch(r'bytes=(\d*)-(\d*)',request)
            if match is None or not (match[1] or match[2]):
                return self.send_error(416)
            if match[1]:
                first=int(match[1])
                last=min(last,int(match[2])) if match[2] else last
            else:
                first=max(0,size-int(match[2]))
            if first>last:
                return self.send_error(416)
            status=206
        self.send_response(status)
        self.send_header('Content-Type','video/mp4')
        self.send_header('Accept-Ranges','bytes')
        self.send_header('Content-Length',str(last-first+1))
        if status==206:
            self.send_header('Content-Range',f'bytes {first}-{last}/{size}')
        self.end_headers()
        with path.open('rb') as source:
            source.seek(first)
            while first<=last:
                data=source.read(min(128*1024,last-first+1))
                try:
                    self.wfile.write(data)
                except (BrokenPipeError,ConnectionResetError):
                    return
                first+=len(data)

    def do_POST(self):
        if self.headers.get('Origin') not in (None,'http://'+self.headers.get('Host','')):
            return self.reply(403,{'error':'仅接受当前页面的请求。'})
        try:
            size=int(self.headers.get('Content-Length','0'))
            if self.headers.get_content_type()!='application/json' or not 0<size<=4096:
                raise ValueError('需要 JSON 指令。')
            body=json.loads(self.rfile.read(size))
            if not isinstance(body,dict):
                raise ValueError('需要 JSON 对象。')
            if self.path=='/api/run':
                self.reply(202,{'job':self.server.session.start(body.get('scene'),body.get('instruction'))})
            elif self.path=='/api/update':
                self.server.session.update(body.get('instruction'))
                self.reply(202,{'queued':True})
            elif self.path=='/api/scene':
                self.server.session.select_scene(body.get('scene'))
                self.reply(202,{'preparing':True})
            else:
                self.send_error(404)
        except ValueError as error:
            self.reply(400,{'error':str(error)})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    parser.add_argument('--host',default='10.108.2.94')
    parser.add_argument('--port',type=int,default=23860)
    parser.add_argument('--policy-url',default='http://127.0.0.1:23852')
    parser.add_argument('--sam3-url',default='http://127.0.0.1:23851')
    args=parser.parse_args()
    repo=args.repo
    storage=repo/'runs/memharvest_v33_interactive'
    storage.mkdir(exist_ok=True)
    session=Session(repo,repo/'runs/memharvest_v33_collection_v2_20261124',storage,
                    repo/'cache/memharvest_v33/weights/Qwen3-VL-4B-Instruct',args.policy_url,args.sam3_url)
    server=ThreadingHTTPServer((args.host,args.port),Handler)
    server.session=session
    server.page=Path(__file__).with_name('index.html').read_bytes()

    def boot():
        try:
            session.backend=QwenBackend(session.model)
            session.policy_info=session.policy.health()
            with session.lock:
                session.phase='previewing'
            session.prepare_scene(session.scene)
        except Exception as error:
            import traceback
            traceback.print_exc()
            with session.lock:
                session.phase='unavailable'
                session.error=str(error)

    print(f'Listening on http://{args.host}:{args.port}',flush=True)
    # vLLM starts child processes and installs signal handlers from the main thread.
    threading.Thread(target=server.serve_forever,daemon=True).start()
    boot()
    threading.Event().wait()


if __name__=='__main__':
    main()
