"""Use rays against owned air-borne fixtures to verify actual geometry, not caches."""
import json
import math
import sys
from pathlib import Path

from planar_dynamics.model import BodyState
from .visual import GroundProfile, TrailerVisual
from .private_server import set_step


def verify_geometry(carla,client,world,parameters,geometry,output):
    output=Path(output);output.mkdir(exist_ok=False)
    set_step(world,.05)
    visual=TrailerVisual(carla,client,world,None,parameters,geometry,output)
    rows=[]
    try:
        # Contacts are enabled only for this isolated, non-simulating fixture,
        # before the road scene/hero exists. The runtime proxy never enables them.
        for p in visual.parts:p['actor'].set_collisions(True)
        client.apply_batch_sync([],False)
        for index,yaw in enumerate((0.,.7,-1.1)):
            body=BodyState(x_m=20+index*4,y_m=-10+index,yaw_rad=yaw)
            visual.place(body,GroundProfile(80.,[(0.,80.)]),index,index)
            client.apply_batch_sync([],False);world.tick()
            debug={'parts':[
                {'name':p['name'],'id':p['actor'].id,'alive':p['actor'].is_alive,
                 'transform':str(p['actor'].get_transform())} for p in visual.parts]}
            (output/('actors_'+str(index)+'.json')).write_text(json.dumps(debug,indent=2))
            center_x=body.x_m+math.cos(yaw)*visual.body_center_x
            center_y=-(body.y_m+math.sin(yaw)*visual.body_center_x)
            center=carla.Location(center_x,center_y,80+geometry.body_bottom_m+geometry.body_height_m/2)
            axes=[carla.Vector3D(math.cos(yaw),-math.sin(yaw),0.),
                  carla.Vector3D(math.sin(yaw),math.cos(yaw),0.),carla.Vector3D(0.,0.,1.)]
            spans=[];center_errors=[]
            for direction in axes:
                hits=[]
                for sign in (-1.,1.):
                    result=world.cast_ray(center+20*sign*direction,center-20*sign*direction)
                    if not result:raise ValueError('visual fixture ray missed actual body surface: '+str((index,len(spans),sign,str(center))))
                    hits.append(result[0].location)
                spans.append(hits[0].distance(hits[1]))
                midpoint=(hits[0]+hits[1])*.5
                center_errors.append(midpoint.distance(center))
            expected=[geometry.body_length_m,geometry.body_width_m,geometry.body_height_m]
            row={'yaw_rad':yaw,'surface_dimensions_m':spans,'expected_dimensions_m':expected,
                 'dimension_error_m':max(abs(x-y) for x,y in zip(spans,expected)),
                 'center_error_m':max(center_errors)}
            rows.append(row)
            if row['dimension_error_m']>.005 or row['center_error_m']>.005:
                raise ValueError('actual visual surface disagrees with configured dimensions: '+str(row))
        result={'passed':True,'method':'bidirectional actual scene ray hits, after repeated mesh movement',
                'fixture_collision_only':True,'rows':rows,
                'max_dimension_error_m':max(r['dimension_error_m'] for r in rows)}
        (output/'geometry.json').write_text(json.dumps(result,indent=2))
        return result
    finally:
        ids=list(visual.metadata['actor_ids']);visual.close()
        active_error=sys.exc_info()[0] is not None
        client.apply_batch_sync([],False)
        for _ in range(3):world.tick()
        # get_actor can reconstruct stale descriptions; the new world snapshot
        # is the authority on actors still participating in this simulation.
        snapshot=world.get_snapshot()
        remaining=[actor_id for actor_id in ids if snapshot.find(actor_id) is not None]
        (output/'cleanup.json').write_text(json.dumps({'remaining':remaining}))
        if remaining and not active_error:
            raise RuntimeError('owned visual fixture actors were not all destroyed')
