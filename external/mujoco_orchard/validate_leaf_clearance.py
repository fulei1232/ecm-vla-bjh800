"""Measure visible leaf triangle intersections with MuJoCo's gripper boxes."""
from pathlib import Path
import argparse
import json

import mujoco as mj
import numpy as np

from demo import Pick

ROOT=Path(__file__).resolve().parent


def parse_obj(path):
    verts=[]
    faces=[]
    with path.open() as src:
        for line in src:
            if line.startswith('v '):verts.append(tuple(map(float,line.split()[1:4])))
            if line.startswith('f '):faces.append(tuple(int(x.split('/')[0])-1 for x in line.split()[1:4]))
    return np.array(verts),np.array(faces)


def foliage(root, m):
    manifest=json.loads((root/'tree_manifest.json').read_text())
    dynamic=set(manifest['interactive_leaves'])
    data=[]
    tile_root=root/'assets/tree'
    v,f=parse_obj(tile_root/'leaf_canopy.obj')
    static_count=manifest['static_leaves']
    count=static_count+len(dynamic)
    blade_vertices=len(v)//static_count
    assert blade_vertices==150 and (f//blade_vertices==f[:,:1]//blade_vertices).all()
    subsets=np.split(f,np.flatnonzero(np.diff(f[:,0]//blade_vertices))+1)
    assert len(subsets)==static_count
    j=0
    for i in range(1,count+1):
        name=f'Leaf_{i:03d}'
        if name in dynamic:
            verts,faces=parse_obj(tile_root/f'{name}.obj')
            data.append((name,m.body(name).id,verts,faces))
        else:
            data.append((name,0,v[j*blade_vertices:(j+1)*blade_vertices],subsets[j]-j*blade_vertices))
            j+=1
    assert j==static_count
    return data


def box_overlap(tris, half):
    if half.min() <=0:return False
    tri=tris[(tris.min(axis=1)<=half).all(axis=1)&(tris.max(axis=1)>=-half).all(axis=1)]
    if not len(tri):return False
    edges=np.roll(tri,-1,axis=1)-tri
    cross=np.cross(edges[:, :, None, :],np.eye(3)[None,None,:,:]).reshape(-1,9,3)
    axes=np.concatenate((np.cross(edges[:,0],edges[:,1])[:,None,:],cross),axis=1)
    projections=np.einsum('fka,fja->fkj',tri,axes)
    radius=np.abs(axes)@half
    return bool(((projections.min(axis=1)<=radius)&(projections.max(axis=1)>=-radius)).all(axis=1).any())


def audit(root, target, stride=3, inset=.00075):
    m=mj.MjModel.from_xml_path(str(root/'scene.xml'))
    d=mj.MjData(m)
    path=json.loads((root/'placement.json').read_text())['paths'][target]
    pick=Pick(m,d,path)
    leaves=foliage(root,m)
    names=[x[0] for x in leaves]
    body=np.array([x[1] for x in leaves])
    verts=np.array([l[2] for l in leaves])
    faces=np.array([l[3] for l in leaves])
    mids=(verts.min(axis=1)+verts.max(axis=1))/2
    radii=np.linalg.norm(verts-mids[:,None,:],axis=2).max(axis=1)
    part_ids=np.array([i for i in range(m.ngeom) if m.geom(i).name.startswith(('gripper_', 'finger_', 'pad_'))
                      and m.geom_type[i]==mj.mjtGeom.mjGEOM_BOX])
    apple_id=m.geom(target+'_contact').id
    fruit_radii=m.geom_size[apple_id].copy()
    stats={}
    def record(name,other,depth):
        item=stats.setdefault((name,other),[0,float(d.time),float(d.time),0.0])
        item[0]+=1
        item[2]=float(d.time)
        item[3]=max(item[3],depth)
    for step in range(-1,pick.total_steps):
        if step>=0:pick.step()
        if step%stride and step not in (-1,pick.total_steps-1):continue
        rotations=d.xmat[body].reshape(-1,3,3)
        locations=d.xpos[body]
        centers=np.einsum('nij,nj->ni',rotations,mids)+locations
        for geom in part_ids:
            pos=d.geom_xpos[geom]
            rot=d.geom_xmat[geom].reshape(3,3)
            half=m.geom_size[geom]
            prox=np.linalg.norm(np.maximum(0,np.abs((centers-pos)@rot)-half),axis=1)<=radii
            for i in np.flatnonzero(prox):
                v=(verts[i]@rotations[i].T+(locations[i]-pos))@rot
                tris=v[faces[i]]
                if not box_overlap(tris,half-inset):continue
                lo,hi=inset,half.min()
                for _ in range(7):
                    b=(lo+hi)/2
                    if box_overlap(tris,half-b):lo=b
                    else:hi=b
                record(names[i],m.geom(geom).name,float(lo*1e3))
        fruit_center=d.geom_xpos[apple_id]
        fruit_rotation=d.geom_xmat[apple_id].reshape(3,3)
        possible=np.linalg.norm(centers-fruit_center,axis=1)<radii+max(fruit_radii)
        for i in np.flatnonzero(possible):
            vv=(verts[i]@rotations[i].T+(locations[i]-fruit_center))@fruit_rotation
            # Conservative readout for the ellipsoidal proxy, around the moving fruit's side.
            dep=float((1-np.linalg.norm(vv/fruit_radii,axis=1).min())*min(fruit_radii))
            if dep>inset:record(names[i],target,dep*1e3)
    rows=[dict(leaf=k[0],geom=k[1],samples=v[0],first_s=round(v[1],4),last_s=round(v[2],4),max_mm=round(v[3],4),
               hinged=leaves[names.index(k[0])][1]!=0) for k,v in stats.items()]
    return {'target':target,'inset_mm':inset*1e3,'timestep_s':m.opt.timestep*stride,'overlaps':sorted(rows,key=lambda v:-v['max_mm']),'pick':pick.report()}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--target',default='Apple_002')
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--inset-mm',type=float,default=.20)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    report=audit(a.root.resolve(),a.target,a.stride,a.inset_mm/1000)
    a.out.write_text(json.dumps(report,indent=2))
    for row in report['overlaps']:print(row)
    print('Reached and released:',report['pick']['success'])
