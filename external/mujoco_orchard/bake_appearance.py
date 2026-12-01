"""Bake the source scene's Blender materials and studio lighting for MuJoCo."""
from dataclasses import dataclass

import bpy
import numpy as np

BAKE_UV = 'Orchard atlas'
SOURCE_UV = 'Original leaf UV'


@dataclass
class Surface:
    obj: object
    local: np.ndarray
    world: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray
    world_normals: np.ndarray
    original_uv: np.ndarray
    atlas_uv: np.ndarray


def read_surface(source, depsgraph):
    evaluated = source.evaluated_get(depsgraph)
    mesh = evaluated.data
    mesh.calc_loop_triangles()
    local = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get('co', local.ravel())
    corners = np.array([tri.loops[:] for tri in mesh.loop_triangles])
    faces = np.array([tri.vertices[:] for tri in mesh.loop_triangles])
    normals = np.empty((len(mesh.corner_normals), 3), dtype=np.float32)
    mesh.corner_normals.foreach_get('vector', normals.ravel())
    matrix = np.array(evaluated.matrix_world)
    world_normals = normals @ np.linalg.inv(matrix[:3,:3])
    world_normals /= np.linalg.norm(world_normals, axis=1, keepdims=True)
    uv = mesh.uv_layers.active
    original_uv = np.zeros((len(mesh.loops), 2), dtype=np.float32)
    if uv:
        uv.uv.foreach_get('vector', original_uv.ravel())
    return Surface(source, local, local @ matrix[:3,:3].T + matrix[:3,3], faces,
                   normals[corners], world_normals[corners], original_uv[corners], None)


def rings_uv(faces, side_count, ring_row, angle_id, poles=None):
    u = angle_id[faces].astype(float) / side_count
    if poles is None:
        real = np.ones_like(faces, dtype=bool)
    else:
        real = ~poles[faces]
    low = np.min(np.where(real,u,1),axis=1)
    high = np.max(np.where(real,u,0),axis=1)
    crossing = high-low>.50
    u += crossing[:,None] & (u<.50)
    pole_u = (u*real).sum(axis=1) / np.maximum(1,real.sum(axis=1))
    u = np.clip(np.where(real,u,pole_u[:,None]),0,1)
    return np.stack((u,ring_row[faces]),axis=2)


def fruit_uv(surface):
    count = len(surface.local)
    assert (count-2) % 48 == 0
    sides = 48
    rows = (count-2)//sides
    ids = np.arange(count)
    v = (((ids-1)//sides)+1)/(rows+1)
    v[0], v[-1] = 0,1
    return rings_uv(surface.triangles,sides,v,(ids-1)%sides,(ids==0)|(ids==count-1))


def wood_uv(surface):
    name = surface.obj.name
    if name == 'Root soil' or name.startswith('Calyx_'):
        xy = surface.local[:,:2]
        return ((xy-xy.min(axis=0))/np.maximum(np.ptp(xy,axis=0),1e-6))[surface.triangles]
    sides = len(next(p for p in surface.obj.data.polygons if len(p.vertices)>4).vertices)
    ids = np.arange(len(surface.local))
    centers = surface.local.reshape(-1,sides,3).mean(axis=1)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centers,axis=0),axis=1))]
    return rings_uv(surface.triangles,sides,(along/along[-1])[ids//sides],ids%sides)


def atlas_uv(uv, index, tile, atlas, padding=3):
    tw,th = tile
    width,height = atlas
    columns = width//tw
    x,y = (index%columns)*tw, (index//columns)*th
    assert y+th<=height
    return (np.array([x+padding+.5,y+padding+.5])+uv*np.array([tw-2*padding-1,th-2*padding-1]))/np.array(atlas)


def assign_atlas(surfaces, kind):
    if kind == 'fruit':
        atlas=(4096,2048)
        for i,surface in enumerate(surfaces):
            surface.atlas_uv=atlas_uv(fruit_uv(surface),i,(640,384),atlas,5)
    elif kind == 'foliage':
        atlas=(4096,4096)
        for i,surface in enumerate(surfaces):
            faces=surface.triangles
            source_count=len(surface.obj.data.vertices)
            assert len(surface.local)==2*source_count
            reverse=(faces>=source_count).all(axis=1)
            uv=surface.original_uv
            front=atlas_uv(uv,2*i,(64,64),atlas)
            back=atlas_uv(uv,2*i+1,(64,64),atlas)
            surface.atlas_uv=np.where(reverse[:,None,None],back,front)
    else:
        atlas=(4096,2048)
        idx=0
        for surface in surfaces:
            if surface.obj.name == 'Tree_Trunk':
                uv=(wood_uv(surface)*np.array((494,1006))+np.array((3588.5,4.5)))/np.array(atlas)
            else:
                # The rightmost 512 columns belong to the trunk.
                x=(idx%56)*64
                y=(idx//56)*128
                uv=(wood_uv(surface)*np.array((57,121))+np.array((x+3.5,y+3.5)))/np.array(atlas)
                idx+=1
            surface.atlas_uv=uv
    return atlas


def cycles_random(name):
    """Cycles 5.1's per-object random for ordinary Blender objects."""
    mask=0xffffffff
    string_hash=0
    for byte in name.encode():
        string_hash=(string_hash*37+byte)&mask
    seed=0xdeadbeef+8+13
    values=[(seed+string_hash)&mask,seed,seed]
    for target,other,shift in [(2,1,14),(0,2,11),(1,0,25),(2,1,16),(0,2,4),(1,0,14),(2,1,24)]:
        operand=values[other]
        rotated=((operand<<shift)|(operand>>(32-shift)))&mask
        values[target]=((values[target]^operand)-rotated)&mask
    return values[2]/mask


def bake_material(source, image):
    material=source.copy()
    nodes=material.node_tree.nodes
    links=material.node_tree.links
    attrs={}
    for link in list(links):
        node,socket=link.from_node,link.from_socket
        if node.type=='TEX_COORD' and socket.name in ('Generated','Object','UV'):
            key=socket.name
            if key not in attrs:
                if key=='UV':
                    replacement=nodes.new('ShaderNodeUVMap')
                    replacement.uv_map=SOURCE_UV
                    attrs[key]=replacement.outputs['UV']
                else:
                    replacement=nodes.new('ShaderNodeAttribute')
                    replacement.attribute_name='Source '+key
                    attrs[key]=replacement.outputs['Vector']
        elif node.type=='OBJECT_INFO' and socket.name=='Random':
            key='Random'
            if key not in attrs:
                replacement=nodes.new('ShaderNodeAttribute')
                replacement.attribute_name='Source Random'
                attrs[key]=replacement.outputs['Fac']
        else:
            continue
        links.new(attrs[key],link.to_socket)
    target=nodes.new('ShaderNodeTexImage')
    target.image=image
    nodes.active=target
    return material


def create_bake_object(kind, surfaces, size):
    image=bpy.data.images.new('Orchard '+kind,*size,alpha=True,float_buffer=True)
    image.colorspace_settings.name='Linear Rec.709'
    vertices=[]
    faces=[]
    material_ids=[]
    materials={}
    for s in surfaces:
        faces.extend(s.triangles+len(vertices))
        vertices.extend(s.world)
        material=s.obj.data.materials[0]
        material_ids.extend([materials.setdefault(material,len(materials))]*len(s.triangles))
    mesh=bpy.data.meshes.new('Bake '+kind)
    mesh.from_pydata(vertices,[],faces)
    mesh.update()
    for material in materials:
        mesh.materials.append(bake_material(material,image))
    mesh.polygons.foreach_set('material_index',material_ids)
    mesh.polygons.foreach_set('use_smooth',[True]*len(mesh.polygons))
    mesh.normals_split_custom_set(np.concatenate([s.world_normals for s in surfaces]).reshape(-1,3))
    src=mesh.uv_layers.new(name=SOURCE_UV)
    src.uv.foreach_set('vector',np.concatenate([s.original_uv for s in surfaces]).astype(np.float32).ravel())
    atlas=mesh.uv_layers.new(name=BAKE_UV)
    atlas.uv.foreach_set('vector',np.concatenate([s.atlas_uv for s in surfaces]).astype(np.float32).ravel())
    for name in ('Generated','Object','Random'):
        if name=='Random':
            attr=mesh.attributes.new('Source '+name,'FLOAT','POINT')
            attr.data.foreach_set('value',np.concatenate([np.full(len(s.local),cycles_random(s.obj.name),dtype=np.float32) for s in surfaces]))
        else:
            attr=mesh.attributes.new('Source '+name,'FLOAT_VECTOR','POINT')
            if name=='Generated':
                values=[(s.local-s.local.min(axis=0))/np.maximum(np.ptp(s.local,axis=0),1e-7) for s in surfaces]
            else:
                values=[s.local for s in surfaces]
            attr.data.foreach_set('vector',np.concatenate(values).astype(np.float32).ravel())
    o=bpy.data.objects.new('Bake '+kind,mesh)
    bpy.context.scene.collection.objects.link(o)
    return o,image


def bake_all(sources, out, depsgraph):
    groups={kind:[read_surface(o,depsgraph) for o in objects] for kind,objects in sources.items()}
    prepared={}
    for kind,surfaces in groups.items():
        size=assign_atlas(surfaces,kind)
        prepared[kind]=create_bake_object(kind,surfaces,size)
        print('Atlas ready',kind,size,flush=True)
    # The combined meshes preserve world placement, so Cycles still sees occlusion and bounce light.
    sc=bpy.context.scene
    for objects in sources.values():
        for o in objects:o.hide_render=True
    for collection in bpy.data.collections:
        if collection.name.startswith('05 '):
            for o in list(collection.all_objects):
                if o is not None:o.hide_render=True
    sc.render.engine='CYCLES'
    sc.cycles.samples=18
    sc.cycles.use_adaptive_sampling=False
    preferences=bpy.context.preferences.addons['cycles'].preferences
    sc.cycles.device='CPU'
    for api in ('CUDA','OPTIX'):
        try:
            preferences.compute_device_type=api
            preferences.refresh_devices()
            devices=[d for d in preferences.devices if d.type==api]
            if devices:
                for d in preferences.devices:d.use=(d.type==api)
                sc.cycles.device='GPU'
                break
        except (RuntimeError,TypeError):
            pass
    sc.render.image_settings.file_format='PNG'
    sc.render.image_settings.color_mode='RGB'
    sc.render.image_settings.color_depth='8'
    for kind,(obj,image) in prepared.items():
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.context.view_layer.objects.active=obj
        print('Baking',kind,sc.cycles.device,flush=True)
        bpy.ops.object.bake(type='COMBINED',uv_layer=BAKE_UV,
                            pass_filter={'DIRECT','INDIRECT','DIFFUSE','GLOSSY','TRANSMISSION','EMIT'},
                            margin=2,margin_type='EXTEND',use_clear=True)
        image.save_render(str(out/f'{kind}_studio.png'),scene=sc)
        print('Saved',kind,flush=True)
    return {s.obj.name:s for group in groups.values() for s in group}


def write_obj(path, surfaces, world=True):
    vertex_base=uv_base=1
    with path.open('w') as target:
        for s in surfaces:
            coords=s.world if world else s.local
            normals=s.world_normals if world else s.normals
            np.savetxt(target,coords,fmt='v %.8g %.8g %.8g')
            np.savetxt(target,s.atlas_uv.reshape(-1,2),fmt='vt %.8g %.8g')
            np.savetxt(target,normals.reshape(-1,3),fmt='vn %.7g %.7g %.7g')
            for i,triangle in enumerate(s.triangles):
                indices=uv_base+3*i
                target.write('f '+' '.join(f'{vertex_base+j}/{indices+k}/{indices+k}' for k,j in enumerate(triangle))+'\n')
            vertex_base+=len(coords)
            uv_base+=3*len(s.triangles)
