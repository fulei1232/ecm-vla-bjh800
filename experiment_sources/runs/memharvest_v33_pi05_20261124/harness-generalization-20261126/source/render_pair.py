"""Replay the two checkpoints' recorded states with synchronized cameras."""
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from generalize import REPO,COLL,setting_for,VlaOrchardExecutor
from online_perception import project_sphere

root=Path(sys.argv[1]); name=sys.argv[2]
case=next(c for c in json.loads((root/'plan.json').read_text()) if c['id']==name)
scenes={s['id']:s for s in json.loads((COLL/'scenes.json').read_text())['scenes']}
tracks=[np.load(root/str(k)/name/'replay.npz') for k in (20000,10000)]
rows=[json.loads((root/str(k)/name/'result.json').read_text()) for k in (20000,10000)]
frames=[json.loads((root/str(k)/name/'trace.json').read_text()) for k in (20000,10000)]
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
with ExitStack() as stack:
    executors=[]
    for t in tracks:
        ex=stack.enter_context(VlaOrchardExecutor(REPO,COLL,setting_for(case,scenes),None,gripper_design='cradle'))
        ex._MANIFEST['apples']=ex._all_apples
        assert ex.model.nq==t['qpos'].shape[1]
        executors.append(ex)
    output=root/f'{name}-20k-vs-10k.mp4'
    proc=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1280x520','-r','2.5','-i','-','-an','-c:v','libx264','-preset','fast','-crf','23',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
    try:
        for index in range(max(len(t['times']) for t in tracks)):
            canvas=Image.new('RGB',(1280,520),(18,22,28));draw=ImageDraw.Draw(canvas)
            for i,(ex,t,r,fr) in enumerate(zip(executors,tracks,rows,frames)):
                k=min(index,len(t['times'])-1)
                ex.data.qpos[:]=t['qpos'][k];ex.data.eq_active[:]=t['eq_active'][k];ex.data.time=float(t['times'][k])
                rgb,_,wrist,cam=ex.render_sensors();im=Image.fromarray(rgb)
                # Human-facing referee overlay only; never part of the policy input.
                g=ex.model.geom(case['target']+'_contact')
                projected=project_sphere(cam,ex.data.geom_xpos[g.id],.035)
                if projected is not None:
                    u,v,rx,ry,_=projected
                    ImageDraw.Draw(im).ellipse((u-rx-4,v-ry-4,u+rx+4,v+ry+4),outline=(255,215,0),width=2)
                im.paste(Image.fromarray(wrist).resize((160,160)),(480,320));canvas.paste(im,(i*640,40))
                event=fr[min(4*k+3,len(fr)-1)]
                status=('PASS' if r['strict_success'] else 'FAIL') if index>=len(t['times'])-1 else event['skill']
                draw.text((i*640+8,9),f'{[20,10][i]}k | attempt {event["cycle"]} | t={ex.data.time:.1f}s | {status}',font=font,fill='white')
            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        assert proc.wait()==0
    print(output)
