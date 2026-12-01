"""Render saved physics states; never call or replace the VLA policy."""
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from generalize import REPO, COLL, setting_for, VlaOrchardExecutor
from online_perception import project_sphere

out, target = Path(sys.argv[1]), sys.argv[2]
cases = [c for c in json.loads((out/'plan.json').read_text()) if c['target']==target]
assert len(cases)==3
scenes={s['id']:s for s in json.loads((COLL/'scenes.json').read_text())['scenes']}
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',22)
results=[json.loads((out/c['id']/'result.json').read_text()) for c in cases]
tracks=[np.load(out/c['id']/'replay.npz') for c in cases]
assert all(len(t['times'])>0 for t in tracks)
with ExitStack() as stack:
    executors=[]
    for c,t in zip(cases,tracks):
        ex=stack.enter_context(VlaOrchardExecutor(REPO,COLL,setting_for(c,scenes),None,
                                                gripper_design=c['gripper']))
        # The legacy scene loader narrows a module-global manifest per active scene.
        # Restore it before constructing another independent replay model.
        ex._MANIFEST['apples']=ex._all_apples
        assert ex.model.nq==t['qpos'].shape[1], (ex.model.nq,t['qpos'].shape)
        executors.append(ex)
    initial=Image.new('RGB',(1920,520),(20,24,30))
    for i,(ex,c) in enumerate(zip(executors,cases)):
        rgb,_,_,cam=ex.render_sensors()
        im=Image.fromarray(rgb)
        point=project_sphere(cam,c['center_m'],.035)
        draw=ImageDraw.Draw(im)
        u,v,rx,ry,_=point
        draw.ellipse((u-rx-5,v-ry-5,u+rx+5,v+ry+5),outline=(255,215,0),width=3)
        initial.paste(im,(i*640,40))
        ImageDraw.Draw(initial).text((i*640+12,8),f'{target} | shift {c["shift_mm"]} mm',font=font,fill='white')
    initial.save(out/f'{target}-position-comparison.png')
    path=out/f'{target}-paired-replay.mp4'
    proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
                           '-s','1920x520','-r','2.5','-i','-','-an','-c:v','libx264','-preset','fast',
                           '-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    try:
        for frame in range(max(len(t['times']) for t in tracks)):
            canvas=Image.new('RGB',(1920,520),(20,24,30))
            draw=ImageDraw.Draw(canvas)
            for i,(ex,c,t,r) in enumerate(zip(executors,cases,tracks,results)):
                k=min(frame,len(t['times'])-1)
                ex.data.qpos[:]=t['qpos'][k]
                ex.data.eq_active[:]=t['eq_active'][k]
                ex.data.time=float(t['times'][k])
                rgb,_,wrist,_=ex.render_sensors()
                im=Image.fromarray(rgb)
                im.paste(Image.fromarray(wrist).resize((160,160)),(480,320))
                canvas.paste(im,(i*640,40))
                status=('PASS' if r['strict_success'] else 'FAIL') if frame>=len(t['times'])-1 else 'RUN'
                draw.text((i*640+10,8),f'{c["shift_mm"]}mm | t={ex.data.time:.1f}s | {status}',font=font,fill='white')
            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        code=proc.wait()
        assert code==0, code
    print(path)
