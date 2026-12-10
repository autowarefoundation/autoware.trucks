"""Verify requested native physics after an RPC barrier and native tick."""
import math


def compare_physics(physics, requested):
    records=[]

    def check(field,want,got):
        if isinstance(want,bool):
            same=isinstance(got,bool) and want==got
        else:
            same=math.isclose(float(want),float(got),rel_tol=1e-5,abs_tol=1e-5)
        records.append({'field':field,'requested':want,'readback':got,'matches':same})

    for field,want in requested.items():
        if field.startswith('_') or field in ('wheels','front_wheels','wheels_by_index'):
            continue
        got=getattr(physics,field)
        if field=='center_of_mass':
            for k in ('x','y','z'):check(field+'.'+k,want[k],getattr(got,k))
        elif field in ('torque_curve','steering_curve','forward_gears'):
            names=('ratio','down_ratio','up_ratio') if field=='forward_gears' else ('x','y')
            check(field+'.length',len(want),len(got))
            for i,(w,g) in enumerate(zip(want,got)):
                values=[w[n] for n in names] if isinstance(w,dict) else w
                for n,v in zip(names,values):check(f'{field}[{i}].{n}',v,getattr(g,n))
        else:
            check(field,want,got)
    by_index={int(k):v for k,v in requested.get('wheels_by_index',{}).items()}
    for i,wheel in enumerate(physics.wheels):
        expected=dict(requested.get('wheels',{}))
        if i<2:expected.update(requested.get('front_wheels',{}))
        expected.update(by_index.get(i,{}))
        for field,want in expected.items():
            if not field.startswith('_'):
                check(f'wheel[{i}].{field}',want,getattr(wheel,field))
    mismatch=[r for r in records if not r['matches']]
    blocking=[r for r in mismatch if r['field']!='use_sweep_wheel_collision']
    return {'fields':records,'mismatches':mismatch,'blocking_mismatches':blocking,
            'accepted_except_known_sweep_limitation':not blocking}
