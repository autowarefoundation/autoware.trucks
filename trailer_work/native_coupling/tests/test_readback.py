from pathlib import Path
from types import SimpleNamespace as NS
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from native_coupling.readback import compare_physics


class ReadbackTests(unittest.TestCase):
    def test_sweep_is_recorded_but_other_scalar_failures_block(self):
        p=NS(mass=16000.,use_sweep_wheel_collision=False,wheels=[])
        result=compare_physics(p,{'mass':16000.,'use_sweep_wheel_collision':True})
        self.assertTrue(result['accepted_except_known_sweep_limitation'])
        self.assertEqual(len(result['mismatches']),1)
        p.mass=7000.
        self.assertFalse(compare_physics(p,{'mass':16000.})['accepted_except_known_sweep_limitation'])

    def test_wheel_override_precedence_and_com(self):
        p=NS(center_of_mass=NS(x=0.,y=0.,z=1.2),
             wheels=[NS(radius=57.,max_brake_torque=4.) for _ in range(6)])
        p.wheels[0].radius=58.
        p.wheels[1].radius=59.
        request={'center_of_mass':{'x':0.,'y':0.,'z':1.2},
                 'wheels':{'radius':57.,'max_brake_torque':4.,'_note':'ignored metadata'},
                 'front_wheels':{'radius':59.},'wheels_by_index':{'0':{'radius':58.}}}
        self.assertTrue(compare_physics(p,request)['accepted_except_known_sweep_limitation'])
        p.center_of_mass.z=-1.2
        self.assertEqual(compare_physics(p,request)['blocking_mismatches'][0]['field'],'center_of_mass.z')

    def test_gear_count_and_torque_curve_are_checked(self):
        p=NS(forward_gears=[NS(ratio=4.,down_ratio=.2,up_ratio=.8)],
             torque_curve=[NS(x=0.,y=200.)],wheels=[])
        req={'forward_gears':[{'ratio':4.,'down_ratio':.2,'up_ratio':.8}],
             'torque_curve':[[0.,200.]]}
        self.assertTrue(compare_physics(p,req)['accepted_except_known_sweep_limitation'])
        p.forward_gears=[]
        self.assertFalse(compare_physics(p,req)['accepted_except_known_sweep_limitation'])
