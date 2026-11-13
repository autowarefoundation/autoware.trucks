"""Kingpin vertical load: option parsing, ramp, wrench geometry and the model's own kingpin load."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from planar_dynamics.model import Parameters
from native_coupling import pin_load


class PinLoadTests(unittest.TestCase):
    def test_options(self):
        self.assertIsNone(pin_load.parse_options({}))
        self.assertIsNone(pin_load.parse_options({'vertical_pin_load':{'enabled':False}}))
        o=pin_load.parse_options({'vertical_pin_load':{'enabled':True}})
        self.assertEqual((o['ramp_s'],o['settle_s'],o['max_pitch_deg'],o['static_check']),(3.0,2.0,5.0,True))
        for bad in ({'enabled':True,'ramp_s':-1},{'enabled':True,'ramp_s':99},{'enabled':True,'max_pitch_deg':0.1},
                    {'enabled':True,'settle_s':float('nan')},{'enabled':True,'typo':1}):
            with self.assertRaises(ValueError):pin_load.parse_options({'vertical_pin_load':bad})

    def test_ramp(self):
        self.assertEqual(pin_load.ramp_factor(0.,3.),0.)
        self.assertAlmostEqual(pin_load.ramp_factor(1.5,3.),.5)
        self.assertEqual(pin_load.ramp_factor(9.,3.),1.)
        self.assertEqual(pin_load.ramp_factor(0.,0.),1.)

    def test_wrench_geometry(self):
        force,torque,nose=pin_load.wrench(100000.,-2.64,.5,1.,1000.,(0.,1.,0.))
        self.assertEqual(force,(0.,0.,-50000.))
        self.assertAlmostEqual(nose,50000.*2.64)
        self.assertAlmostEqual(torque[1],50000.*2.64*1000.)
        self.assertEqual((torque[0],torque[2]),(0.,0.))
        # opposite measured sign flips only the torque
        f2,t2,_=pin_load.wrench(100000.,-2.64,.5,-1.,1000.,(0.,1.,0.))
        self.assertEqual(f2,force);self.assertAlmostEqual(t2[1],-torque[1])
        # the couple follows the tractor's own lateral axis in the world frame
        _,t3,_=pin_load.wrench(100000.,-2.64,1.,1.,1000.,(-1.,0.,0.))
        self.assertAlmostEqual(t3[0],-100000.*2.64*1000.);self.assertEqual((t3[1],t3[2]),(0.,0.))
        # a kingpin in front of the COM would pitch the nose down
        _,t4,nose4=pin_load.wrench(100000.,1.0,1.,1.,1000.,(0.,1.,0.))
        self.assertLess(nose4,0.);self.assertLess(t4[1],0.)

    def test_wrench_rejects_bad_input(self):
        ok=dict(load_n=1e5,hitch_x_from_com_m=-2.,ramp=.5,pitch_sign=1.,raw_torque_units_per_nm=1e3,right_vector=(0.,1.,0.))
        pin_load.wrench(**ok)
        for key,value in (('ramp',1.5),('ramp',-.1),('load_n',0.),('load_n',float('nan')),('pitch_sign',0.),
                          ('raw_torque_units_per_nm',0.),('right_vector',(0.,2.,0.))):
            with self.assertRaises(ValueError):pin_load.wrench(**dict(ok,**{key:value}))

    def test_kingpin_load_of_the_scene_parameters(self):
        p=Parameters.load(Path(__file__).resolve().parents[2]/'real_params/vehicle_parameters_to_fill.json')
        load=pin_load.hitch_load_n(p)
        s=p.trailer;sx=sum(a.x_m for a in s.axles)/len(s.axles)
        expected=s.mass_kg*p.gravity_mps2*(1-s.hitch_x_m/(s.hitch_x_m-sx))
        self.assertAlmostEqual(load,expected,delta=1.)
        self.assertGreater(load,.5*s.mass_kg*p.gravity_mps2)   # most of the trailer weight sits on the kingpin
        self.assertLess(load,.7*s.mass_kg*p.gravity_mps2)


if __name__=='__main__':
    unittest.main()
