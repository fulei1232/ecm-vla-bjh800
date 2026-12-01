"""Run inside Blender 5.1 on the approved orchard blend to export the MuJoCo tree."""
import bpy
import json
import math
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
from mathutils import Vector
import numpy as np

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT/'assets/tree'
sys.path.insert(0,str(ROOT))
from bake_appearance import bake_all, write_obj


def fmt(v):
    return ' '.join(f'{float(x):.8g}' for x in v)


def element(parent, tag, **fields):
    return ET.SubElement(parent, tag, {k: v if isinstance(v,str) else fmt(np.atleast_1d(v)) for k,v in fields.items()})


def source_tube(o):
    # Blender tubes consist of regular vertex rings between the centerline points.
    vertices=o.data.vertices
    cap=next(p for p in o.data.polygons if len(p.vertices)>4)
    sides=len(cap.vertices)
    assert len(vertices)%sides==0
    for offset in range(0,len(vertices),sides):
        ring=[o.matrix_world@vertices[offset+j].co for j in range(sides)]
        center=sum(ring,Vector())/sides
        yield center, sum((p-center).length for p in ring)/sides


def branch_colliders(a,b,radius,fruit_bounds):
    # Trim branch proxies where a modeled twig crosses an apple at rest.
    direction=b-a
    length=direction.length
    if length < .0001:
        return
    axis=direction/length
    intervals=[(0.0,length)]
    for center,fruit_radius in fruit_bounds:
        delta=center-a
        along=delta.dot(axis)
        clearance=(fruit_radius+radius+.001)**2-(delta-axis*along).length_squared
        if clearance<=0:continue
        cut=math.sqrt(clearance)
        gap_start,gap_end=along-cut,along+cut
        retained=[]
        for lo,hi in intervals:
            if hi<=gap_start or lo>=gap_end:retained.append((lo,hi));continue
            if gap_start-lo>.002:retained.append((lo,gap_start))
            if hi-gap_end>.002:retained.append((gap_end,hi))
        intervals=retained
    for lo,hi in intervals:
        yield a+axis*lo,a+axis*hi


def build():
    ASSETS.mkdir(parents=True,exist_ok=True)
    scene=bpy.context.scene
    scene.frame_set(1)
    bpy.context.view_layer.update()
    dg=bpy.context.evaluated_depsgraph_get()
    meshes=ET.Element('mujocoinclude')
    asset=element(meshes,'asset')
    world=element(meshes,'worldbody')
    tree=element(world,'body',name='orchard_tree')
    constraints=element(meshes,'equality')
    custom=element(meshes,'custom')
    apples=sorted([o for o in scene.objects if o.get('apple_id')], key=lambda o:o.name)
    leaves=sorted([o for o in scene.objects if o.get('leaf_id')],key=lambda o:o.name)
    branches=sorted([o for o in scene.objects if o.name=='Tree_Trunk' or o.name.startswith('Branch_')],key=lambda o:o.name)
    soil=bpy.data.objects['Root soil']
    wood_parts=sorted([o for o in scene.objects if o.name.startswith(('Stem_','Calyx_'))],key=lambda o:o.name)
    baked=bake_all(dict(fruit=apples,foliage=leaves,wood=branches+[soil]+wood_parts),ASSETS,dg)
    for kind in ('fruit','foliage','wood'):
        label=kind+'_studio'
        element(asset,'texture',name=label,type='2d',colorspace='linear',file=f'assets/tree/{label}.png')
        element(asset,'material',name=label,texture=label,emission=.76 if kind=='fruit' else .86,roughness=.43,
                shininess=.18 if kind=='fruit' else .10,specular=.11 if kind=='fruit' else .055,reflectance=0)
    def geom(p,name,mat,src,world_coords=True):
        write_obj(ASSETS/(name+'.obj'),[baked[o.name] for o in src],world_coords)
        element(asset,'mesh',name=name,file=f'assets/tree/{name}.obj')
        return element(p,'geom',name=f'visual_{name}',type='mesh',mesh=name,material=mat,contype=0,conaffinity=0,group=2,density=0)

    geom(tree,'branch_mesh','wood_studio',branches)
    geom(tree,'orchard_soil','wood_studio',[soil])
    fruit_bounds=[]
    for o in apples:
        low=Vector([min(v.co[i] for v in o.data.vertices) for i in range(3)])
        high=Vector([max(v.co[i] for v in o.data.vertices) for i in range(3)])
        fruit_bounds.append((o.matrix_world @ ((low+high)/2), max(high-low)/2))
    for o in branches:
        centers=list(source_tube(o))
        for i,((a,r1),(b,r2)) in enumerate(zip(centers,centers[1:])):
            radius=max(.00055,(r1+r2)*.48)
            for k,(head,tail) in enumerate(branch_colliders(a,b,radius,fruit_bounds)):
                element(tree,'geom',name=f'wood_{o.name}_{i}_{k}',type='capsule',fromto=(*head,*tail),size=radius,
                        contype=2,conaffinity=0,group=3,rgba=(0,0,0,0))

    manifest={'source_blend':Path(bpy.data.filepath).name,'apples':[],'interactive_leaves':[], 'leaf_contact_geometry':'visual_mesh_convex_hull',
              'leaf_contact_margin_m':.0015}
    for apple in apples:
        name=apple.name
        suffix=name.split('_')[-1]
        p=apple.matrix_world.translation
        mass=apple['mass_kg']
        verts=[v.co for v in apple.data.vertices]
        limits=[(min(v[i] for v in verts),max(v[i] for v in verts)) for i in range(3)]
        radii=[(b-a)/2 for a,b in limits]
        center=[(a+b)/2 for a,b in limits]
        body=element(world,'body',name=name,pos=p)
        element(body,'freejoint',name=name+'_free')
        kind='apple_pale' if apple.data.materials[0].name.startswith('Skin | warm cream') else 'apple_red'
        geom(body,name,'fruit_studio',[apple],world_coords=False)
        element(body,'geom',name=name+'_contact',type='ellipsoid',pos=center,size=radii,mass=mass,
                contype=4,conaffinity=7,condim=6,friction=(.93,.009,.001),priority=1,group=3,rgba=(0,0,0,0),solref=(.009,1))
        for label in ('stem','calyx'):
            o=bpy.data.objects[f'{label.title()}_{suffix}']
            fruit_part=element(body,'body',name=o.name,pos=o.location)
            geom(fruit_part,o.name,'wood_studio',[o],world_coords=False)
            asset.find(f"mesh[@name='{o.name}']").set('scale',fmt(o.scale))
        anchor=list(apple['stem_anchor_world'])
        element(constraints,'weld',name='stem_'+name,body1=name,body2='orchard_tree',anchor=anchor,torquescale=.042,solref=(.012,1),solimp=(.92,.99,.001))
        element(custom,'numeric',name='pull_N_'+name,data=5.5)
        manifest['apples'].append(dict(id=name,position_m=list(p),attachment_anchor_m=anchor,mass_kg=mass,collision_radii_m=radii,
                                      diameter_m=apple['diameter_m'],material=kind))

    static=[]
    for leaf in leaves:
        o=leaf.evaluated_get(dg)
        p=o.matrix_world.translation
        # Make the dense outer/front working envelope interactive without adding inaccessible interior contacts.
        if not (leaf['is_dynamic'] or (p.y<.022 and p.z>.32 and math.hypot(p.x,p.y)>.071)):
            static.append(leaf);continue
        arr=[v.co for v in leaf.data.vertices]
        root=sum(arr[:5],Vector())/5
        tip=sum(arr[-5:],Vector())/5
        forward=(tip-root).normalized()
        side=(arr[39]-arr[35]).normalized()
        up=forward.cross(side).normalized()
        side=up.cross(forward).normalized()
        length=(tip-root).length
        pivot=element(tree,'body',name=leaf.name,pos=p,gravcomp=1)
        element(pivot,'inertial',pos=root+forward*(length*.52),mass=.00038,diaginertia=(1.3e-7,1.3e-7,1.3e-7))
        element(pivot,'joint',name=leaf.name+'_pitch',type='hinge',axis=side,range=(-1.40,1.40),stiffness=.022,damping=.0008,armature=1.4e-6)
        element(pivot,'joint',name=leaf.name+'_yaw',type='hinge',axis=up,range=(-1.20,1.20),stiffness=.026,damping=.0009,armature=1.4e-6)
        geom(pivot,leaf.name,'foliage_studio',[leaf],world_coords=False)
        # Use the visible blade's convex hull so the contact covers the edge and tip.
        element(pivot,'geom',name=leaf.name+'_contact',type='mesh',mesh=leaf.name,contype=8,conaffinity=0,
                group=3,rgba=(0,0,0,0),mass=0,friction=(.23,.001,.0001),condim=3,
                margin=.0015,priority=2,solref=(.005,1),solimp=(.94,.99,.001))
        element(pivot,'site',name=leaf.name+'_tip',pos=tip,size=.001,rgba=(0,0,0,0))
        manifest['interactive_leaves'].append(leaf.name)
    geom(tree,'leaf_canopy','foliage_studio',static)
    manifest['static_leaves']=len(static)
    ET.indent(meshes)
    ET.ElementTree(meshes).write(ROOT/'tree.xml',encoding='unicode')
    (ROOT/'tree_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('Exported',len(manifest['apples']),'apples,',len(manifest['interactive_leaves']),'spring leaves and',len(static),'static leaves')


if __name__=='__main__':
    build()
