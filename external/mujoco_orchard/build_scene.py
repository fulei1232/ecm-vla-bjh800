"""Translate the bundled RealMan RM75-B URDF and assemble the orchard MJCF."""
from pathlib import Path
from xml.etree import ElementTree as ET
import argparse
import math
import struct
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/'assets/robot/RM75-B.urdf'
DEFAULT_BASE = (.15, -.51, .46)
OVERVIEW_AIM = (.065, -.27, .500)


def fmt(v):
    return ' '.join(f'{float(x):.8g}' for x in np.atleast_1d(v))


def el(parent, tag, **fields):
    return ET.SubElement(parent, tag, {k: v if isinstance(v,str) else fmt(v) for k,v in fields.items()})


def num(e,key,default='0 0 0'):
    return np.fromstring(e.get(key,default) if e is not None else default,sep=' ')


def quat(rpy):
    cr,cp,cy = np.cos(np.array(rpy)*.5)
    sr,sp,sy = np.sin(np.array(rpy)*.5)
    return (cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy)


def rotation(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def pose(origin):
    return {'pos':num(origin,'xyz'),'quat':quat(num(origin,'rpy'))}


def box(parent,name,xyz,size,color,**kwargs):
    return el(parent,'geom',name=name,type='box',pos=xyz,size=np.array(size)/2,rgba=color,**kwargs)


def view(parent,name,location,target,fovy):
    z=np.array(location)-target; z/=np.linalg.norm(z)
    x=np.cross((0,0,1),z); x/=np.linalg.norm(x)
    y=np.cross(z,x)
    el(parent,'camera',name=name,pos=location,xyaxes=(*x,*y),fovy=fovy)


def studio_floor(assets, world, base):
    """Neutral studio gradient with a soft ground contact patch."""
    file=ROOT/'assets/tree/studio_floor.png'
    size=384
    axis=np.linspace(-6,6,size)
    xx,yy=np.meshgrid(axis,axis[::-1])
    lift=.155*np.exp(-.5*((xx/1.72)**2+((yy+1.02)/1.31)**2))
    shade=.082*np.exp(-.5*((xx/.080)**2+((yy-.018)/.067)**2))
    for dx in (-.302,.302):
        for dy in (-.142,.142):
            x,y=base[:2]
            shade+=.062*np.exp(-.5*(((xx-x-dx)/.058)**2+((yy-y+.057-dy)/.053)**2))
    colors=np.array((.676,.659,.635))+lift[...,None]*np.array((.96,1.02,1.09))-shade[...,None]
    rows=np.uint8(np.clip(colors*255,0,255))
    def chunk(kind,data):
        return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data))
    file.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',size,size,8,2,0,0,0))
                     +chunk(b'IDAT',zlib.compress(b''.join(b'\0'+row.tobytes() for row in rows)))+chunk(b'IEND',b''))
    mesh=ROOT/'assets/tree/studio_floor.obj'
    mesh.write_text('v -6 -6 -0.0005\nv 6 -6 -0.0005\nv 6 6 -0.0005\nv -6 6 -0.0005\n'
                    'v -6 -6 -0.0055\nv 6 -6 -0.0055\nv 6 6 -0.0055\nv -6 6 -0.0055\n'
                    'vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n'
                    'f 1/1 2/2 3/3\nf 1/1 3/3 4/4\nf 8/4 7/3 6/2 5/1\n'
                    'f 5/1 6/2 2/2 1/1\nf 6/2 7/3 3/3 2/2\nf 7/3 8/4 4/4 3/3\nf 8/4 5/1 1/1 4/4\n')
    el(assets,'texture',name='studio_floor',type='2d',colorspace='linear',file='assets/tree/studio_floor.png')
    el(assets,'material',name='studio_floor',texture='studio_floor',emission=1,specular=0,shininess=0)
    el(assets,'mesh',name='studio_floor',file='assets/tree/studio_floor.obj')
    el(world,'geom',name='studio_floor',type='mesh',mesh='studio_floor',material='studio_floor',
       group=2,contype=0,conaffinity=0,mass=0)


def rm75(world, assets, actuators, base, contacts):
    source=ET.parse(SOURCE).getroot()
    links={l.get('name'):l for l in source.findall('link')}
    joints=source.findall('joint')
    assert len(joints)==7 and all(j.get('type')=='revolute' for j in joints)
    kids={j.find('parent').get('link'):j for j in joints}
    base_body=el(world,'body',name='base_link',pos=base)
    colors=[(.27,.30,.32,1),(.80,.84,.86,1),(.88,.90,.91,1),(.68,.72,.75,1),(.86,.89,.91,1),(.67,.72,.75,1),(.85,.88,.90,1),(.35,.39,.41,1)]
    arm_contact=dict(contype=1,conaffinity=15,condim=3,friction=(.7,.003,.0002))
    body=base_body; name='base_link'; idx=0
    while True:
        link=links[name]
        ins=link.find('inertial')
        po=ins.find('origin')
        i=ins.find('inertia')
        a,b,c,u,v,w=[float(i.get(k)) for k in ('ixx','iyy','izz','ixy','ixz','iyz')]
        r=rotation(quat(num(po,'rpy')))
        a,b,c,u,v,w=(r@np.array([[a,u,v],[u,b,w],[v,w,c]])@r.T)[[0,1,2,0,0,1],[0,1,2,1,2,2]]
        el(body,'inertial',pos=num(po,'xyz'),mass=ins.find('mass').get('value'),fullinertia=(a,b,c,u,v,w))
        for tag in ('collision','visual'):
            spec=link.find(tag); file=spec.find('geometry/mesh').get('filename').split('/')[-1]
            asset_name=f'rm75_{name}'
            if tag=='collision':
                el(assets,'mesh',name=asset_name,file='assets/robot/'+file)
                geom_name='arm_'+name
                el(body,'geom',name=geom_name,type='mesh',mesh=asset_name,group=3,rgba=(0,0,0,0),**pose(spec.find('origin')),**arm_contact)
            else:
                matte='finish_'+name
                el(assets,'material',name=matte,rgba=colors[idx],emission=.45 if 0<idx<7 else .24,specular=.14,shininess=.23)
                el(body,'geom',name=f'visual_{name}',type='mesh',mesh=asset_name,group=2,mass=0,contype=0,conaffinity=0,material=matte,**pose(spec.find('origin')))
        j=kids.get(name)
        if j is None:break
        name=j.find('child').get('link')
        body=el(body,'body',name=name,gravcomp=1,**pose(j.find('origin')))
        limit=j.find('limit').attrib
        low,high=float(limit['lower']),float(limit['upper'])
        joint=j.get('name')
        el(body,'joint',name=joint,type='hinge',axis=num(j.find('axis'),'xyz'),range=(low,high),damping=.45,armature=.012)
        force=float(limit['effort'])
        idx+=1
        kp=[980,960,680,560,330,270,210][idx-1]
        kv=[55,52,36,31,15,13,10][idx-1]
        el(actuators,'position',name='servo_'+joint,joint=joint,ctrlrange=(low,high),forcerange=(-force,force),kp=kp,kv=kv)

    # The URDF flange face is link_7 +Z. Rotate the proxy +Y approach axis onto +Z.
    tool=el(body,'body',name='omnipicker_proxy',pos=(0,0,.132),quat=quat((math.pi/2,0,0)),gravcomp=1)
    el(tool,'inertial',pos=(0,-.094,0),mass=.29,diaginertia=(.00016,.00058,.00062))
    dark=(.23,.27,.27,1); silver=(.62,.68,.69,1); pad=(.15,.165,.16,1)
    for label,tint,emission in [('housing',dark,.23),('machined',silver,.32),('silicone',pad,.13)]:
        el(assets,'material',name='jaw_'+label,rgba=tint,emission=emission,specular=.15,shininess=.18)
    mat_by_color={dark:'jaw_housing',silver:'jaw_machined',pad:'jaw_silicone'}
    def hard(p,name,pos,size,color,**options):
        return box(p,name,pos,size,color,material=mat_by_color[color],**(arm_contact | options))
    hard(tool,'gripper_palm',(0,-.088,0),(.150,.049,.049),dark)
    hard(tool,'gripper_mount',(0,-.122,0),(.068,.018,.043),silver)
    box(tool,'wrist_marker',(0,-.085,.025),(.029,.003,.0016),(.83,.36,.073,1),contype=0,conaffinity=0,mass=0)
    hard(tool,'gripper_rail',(0,-.059,0),(.142,.009,.020),silver)
    el(tool,'site',name='TCP',size=.004,rgba=(.95,.66,.18,0))
    for side,sign in [('left',-1),('right',1)]:
        finger=el(tool,'body',name='finger_'+side,gravcomp=1)
        el(finger,'inertial',pos=(sign*.010,-.019,0),mass=.047,diaginertia=(.000027,.000006,.000024))
        axis=(sign,0,0)
        el(finger,'joint',name='jaw_'+side,type='slide',axis=axis,range=(.020,.060),ref=.060,damping=2.5,armature=.0008)
        # qpos ref is .060; actual body origin is at the open contact face.
        finger.set('pos',fmt((sign*.060,0,0)))
        hard(finger,'finger_'+side+'_bar',(sign*.013,-.017,0),(.010,.093,.022),silver)
        hard(finger,'pad_'+side,(sign*.004,-.002,0),(.008,.045,.031),pad,
             condim=6,friction=(1.85,.038,.002),priority=2,solref=(.009,1),solimp=(.94,.99,.0008))
        for k in range(4):
            box(finger,'pad_rib_'+side+str(k),(sign*.001,-.017+.01*k,.0153),(.004,.0016,.001),(.10,.11,.10,1),contype=0,conaffinity=0,mass=0)
        el(actuators,'position',name='jaw_'+side+'_motor',joint='jaw_'+side,ctrlrange=(.020,.060),forcerange=(-26,26),kp=1120,kv=7)
    # Coaxial end housings are adjacent in the actual assembly.
    el(contacts,'exclude',body1='base_link',body2='link_1')
    el(contacts,'exclude',body1='link_7',body2='finger_left')
    el(contacts,'exclude',body1='link_7',body2='finger_right')


def scene(base=DEFAULT_BASE, planning=False):
    root=ET.Element('mujoco',model='RM75-B | orchard studio')
    el(root,'compiler',angle='radian',autolimits='true',balanceinertia='true',fusestatic='false')
    el(root,'option',timestep=.002,integrator='implicitfast',cone='elliptic',jacobian='sparse',solver='Newton',iterations=55,tolerance=1e-9)
    vis=el(root,'visual')
    el(vis,'global',offwidth=1280,offheight=1080,azimuth=133,elevation=-16)
    el(vis,'headlight',ambient=(.168,.165,.160),diffuse=(.12,.12,.116),specular=(.080,.079,.077))
    el(vis,'quality',shadowsize=4096,offsamples=4)
    el(vis,'map',znear=.013,zfar=32)
    assets=el(root,'asset')
    el(assets,'texture',name='sky',type='skybox',builtin='gradient',rgb1=(.71,.695,.669),rgb2=(.69,.675,.650),width=64,height=512)
    for name,color in [('bench_top',(.24,.32,.32,1)),('bench_frame',(.29,.33,.32,1))]:
        el(assets,'material',name=name,rgba=color,emission=.32,specular=.09,shininess=.15)
    world=el(root,'worldbody')

    # Restore the source softbox directions and warm neutral studio palette.
    for name,location,color,strength in (
        ('key',(-1.08,-1.28,2.0),(1,.905,.79),.28),
        ('fill',(1.07,-.55,1.28),(.84,.91,1),.23),
        ('rim',(.50,1.02,1.64),(1,.91,.73),.19),
    ):
        el(world,'light',name=name,pos=location,dir=np.array((0,0,.62))-location,type='point',
           attenuation=(.94,.16,.21),diffuse=np.array(color)*strength,ambient=(0,0,0),
           specular=np.array(color)*(.145 if name=='key' else .064),castshadow='false')
    # A weak shadow pass grounds movable objects without double-shadowing the baked tree.
    el(world,'light',name='soft_contact',pos=(-1.08,-1.28,2.0),dir=(1.08,1.28,-1.38),
       directional='true',diffuse=(.063,.060,.055),ambient=(0,0,0),specular=(0,0,0),castshadow='true')
    el(world,'geom',name='floor',type='plane',size=(3,3,.025),rgba=(0,0,0,0),group=3,contype=2,conaffinity=0,friction=(.7,.02,.004))
    if not planning:studio_floor(assets,world,base)
    view(world,'overview',(-.72,-1.87,.94),OVERVIEW_AIM,44)
    view(world,'closeup',(-.70,-.69,.84),(-.12,-.19,.58),39)
    # Use the Blender front camera geometry at the portrait aspect ratio.
    portrait_fovy=math.degrees(2*math.atan(36/58*1000/800/2))
    view(world,'front',(0,-1.63,.66),(0,0,.536),portrait_fovy)
    x,y,z=base
    tx,ty=x,y-.057
    table=el(world,'body',name='workbench',pos=(tx,ty,0))
    box(table,'tabletop',(0,0,z-.018),(.73,.37,.036),(.24,.32,.32,1),material='bench_top',contype=2,conaffinity=0)
    for i,(dx,dy) in enumerate([(-.302,-.142),(.302,-.142),(-.302,.142),(.302,.142)]):
        height=z-.036
        box(table,'table_leg_'+str(i),(dx,dy,height/2),(.041,.041,height),(.29,.33,.32,1),material='bench_frame',contype=2,conaffinity=0)
    box(table,'table_front_edge',(0,.185,z-.019),(.728,.004,.013),(.66,.41,.17,1),contype=0,conaffinity=0)
    actuators=el(root,'actuator')
    contacts=el(root,'contact')
    rm75(world,assets,actuators,base,contacts)
    if planning:
        # Use the same hard collision geometry for the search. Spring foliage is checked in dynamics.
        tree=ET.parse(ROOT/'tree.xml').getroot()
        for group in tree:
            if group.tag in ('asset','equality','custom'):continue
            def filter_body(body):
                for child in list(body):
                    if child.get('group')=='2' or (child.tag=='body' and child.get('name','').startswith('Leaf_')):
                        body.remove(child)
                    elif child.tag=='body':filter_body(child)
            filter_body(group)
            world.extend(list(group))
    else:
        el(root,'include',file='tree.xml')
    ET.indent(root)
    return ET.tostring(root,encoding='unicode')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',nargs=3,type=float,default=DEFAULT_BASE)
    parser.add_argument('--output',type=Path,default=ROOT/'scene.xml')
    args=parser.parse_args()
    args.output.write_text(scene(tuple(args.base)))
