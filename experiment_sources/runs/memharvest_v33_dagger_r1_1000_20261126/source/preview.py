"""Show the actual learner prefix and expert continuation in synchronized cameras."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from collect_dagger import REPO, COLL, VlaOrchardExecutor

root=REPO/'runs/memharvest_v33_dagger_r1_1000_20261126'
episode=sys.argv[1]
dest=root/'episodes'/episode
case=json.loads((dest/'case.json').read_text())
meta=json.loads((dest/'accepted.json').read_text())
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',20)
small=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
outfile=root/f'{episode}-dagger.mp4'
process=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1024x560',
                          '-r','10','-i','-','-an','-c:v','libx264','-crf','22','-pix_fmt','yuv420p',
                          '-movflags','+faststart',str(outfile)],stdin=subprocess.PIPE)

def frame(env,wrist,phase,t):
    image=Image.new('RGB',(1024,560),(20,24,32))
    image.paste(Image.fromarray(env),(10,50))
    image.paste(Image.fromarray(wrist).resize((320,320)),(680,50))
    draw=ImageDraw.Draw(image)
    color=(255,200,75) if phase.startswith('LEARNER') else (90,230,160)
    draw.text((10,10),phase,fill=color,font=font)
    draw.text((680,400),f'{episode} | {case["scene"]} | {case["target"]}',fill='white',font=small)
    draw.text((680,430),f'Fruit shifted {case["shift_mm"]:.1f} mm',fill='white',font=small)
    draw.text((680,460),f'Simulation time: {t:.1f} s',fill='white',font=small)
    draw.text((10,535),'Environment RGB                         Synchronized wrist RGB; playback 1x',fill='white',font=small)
    process.stdin.write(np.asarray(image).tobytes())
    return image

with np.load(dest/'learner-prefix.npz',allow_pickle=False) as prefix, \
        VlaOrchardExecutor(REPO,COLL,case['setting'],None,gripper_design='cradle') as ex:
    for i, q in enumerate(prefix['qpos']):
        ex.data.qpos[:]=q
        ex.data.eq_active[:]=prefix['eq_active'][i]
        env,_,wrist,_=ex.render_sensors()
        frame(env,wrist,'LEARNER 20k - audit only',float(prefix['time_s'][i]))
with np.load(dest/'expert.npz',allow_pickle=False) as raw:
    envs,wrists=raw['environment_rgb'],raw['wrist_rgb']
    for i,(env,wrist) in enumerate(zip(envs,wrists)):
        image=frame(env,wrist,'EXPERT CORRECTION - training labels',meta['intervention']['learner_time_s']+i/10)
        if i==0:
            image.save(root/f'{episode}-handoff.png')
process.stdin.close()
assert process.wait()==0
print(outfile)
