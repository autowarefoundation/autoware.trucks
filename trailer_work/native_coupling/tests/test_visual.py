"""Independent geometry invariants; native movement is checked on private CARLA."""
from dataclasses import replace
import itertools
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from native_coupling.visual import VisualGeometry,body_tiles,anchored_trailer,hitch_xy,mesh_origin
from planar_dynamics.model import Parameters,BodyState


class VisualGeometryTests(unittest.TestCase):
    def setUp(self):
        self.p=Parameters.load(Path(__file__).resolve().parents[2]/'real_params/vehicle_parameters_to_fill.json')

    def test_dimensioned_cube_union_has_no_gaps_or_wrong_extent(self):
        for length,width,height in [(12.5,2.5,2.5),(11.5,2.5,2.8),(12.1,2.55,2.65)]:
            g=VisualGeometry(body_length_m=length,body_width_m=width,body_height_m=height)
            pieces=body_tiles(g)
            for axis,target in enumerate((length,width,height)):
                lo=min(p[axis]-p[3]/2 for p in pieces)
                hi=max(p[axis]+p[3]/2 for p in pieces)
                self.assertAlmostEqual(hi-lo,target)
            # Sample the interior independently, rather than reusing tile centers.
            for x,y,z in itertools.product(*[[-d/2+d*i/10 for i in range(11)] for d in (length,width,height)]):
                self.assertTrue(any(all(abs(v-p[k])<=p[3]/2+1e-9 for k,v in enumerate((x,y,z))) for p in pieces))

    def test_connection_remains_exact_for_translation_and_both_turn_directions(self):
        for t_yaw in (-2.,0.,1.2):
            tractor=BodyState(120.,-37.,t_yaw)
            for articulation in (-.4,0.,.4):
                body=anchored_trailer(tractor,t_yaw-articulation,self.p)
                self.assertLess(math.dist(hitch_xy(tractor,self.p.tractor.hitch_x_m),
                                          hitch_xy(body,self.p.trailer.hitch_x_m)),1e-12)

    def test_mesh_center_compensation_and_coordinate_reflection(self):
        center=(12.,-3.);offset=(.02,.01,.004);yaw=.8
        origin=mesh_origin(center,2.,yaw,offset)
        c,s=math.cos(-yaw),math.sin(-yaw)
        world=(origin[0]+c*offset[0]-s*offset[1],origin[1]+s*offset[0]+c*offset[1],origin[2]+offset[2])
        for got,want in zip(world,(12.,3.,2.)):self.assertAlmostEqual(got,want)

    def test_short_body_wrong_width_nan_and_bad_flags_are_rejected(self):
        for patch in [{'body_length_m':9.},{'body_width_m':1.},{'wheel_radius_m':float('nan')},
                      {'enabled':1},{'placeholder':'false'},{'typo':1}]:
            with self.assertRaises(ValueError):VisualGeometry.from_config({'enabled':True,**patch},self.p)

    def test_disabled_is_backward_compatible(self):
        self.assertIsNone(VisualGeometry.from_config({},self.p))
        g=VisualGeometry.from_config({'enabled':True},self.p)
        self.assertEqual(len(body_tiles(g)),117)
        self.assertTrue(g.placeholder)


if __name__=='__main__':unittest.main()
