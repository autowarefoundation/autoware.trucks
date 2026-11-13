import math
from pathlib import Path
import sys
from types import SimpleNamespace as N
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from native_coupling.com_calibration import fit_com
from native_coupling.adapter import observation_from_snapshot


def matrix(yaw,pitch,com=(.4,-.1,2.5)):
    c,s=math.cos(yaw),math.sin(yaw)
    a,b=math.cos(pitch),math.sin(pitch)
    r=[[c*a,-s,c*b],[s*a,c,s*b],[-b,0.,a]]
    position=[10.,20.,90.]
    return [r[i]+[position[i]-sum(r[i][j]*com[j] for j in range(3))] for i in range(3)]+[[0,0,0,1]]


class ComCalibrationTests(unittest.TestCase):
    def test_pure_rotations_identify_fixed_com(self):
        inputs=[matrix(yaw,pitch) for yaw,pitch in [(0,0),(.2,0),(.4,.1),(.5,.3),(.1,-.2)]]
        fit=fit_com(inputs)
        for want,got in zip((.4,-.1,2.5),fit['actor_to_com_local_m']):
            self.assertAlmostEqual(want,got,places=10)
        self.assertLess(fit['max_residual_m'],1e-10)

    def test_yaw_only_cannot_identify_height(self):
        with self.assertRaises(ValueError):fit_com([matrix(x,0) for x in (0,.1,.2,.3)])

    def test_nonrigid_motion_has_visible_residual(self):
        poses=[matrix(yaw,pitch) for yaw,pitch in [(0,0),(.2,0),(.4,.1),(.5,.3),(.1,-.2)]]
        poses[-1][0][3]+=.1
        self.assertGreater(fit_com(poses)['max_residual_m'],.005)

    def test_native_origin_is_converted_to_measured_com(self):
        mat=matrix(.2,.1)
        actor=N(get_transform=lambda:N(get_matrix=lambda:mat,location=N(x=mat[0][3],y=mat[1][3]),
                    rotation=N(yaw=math.degrees(.2),pitch=math.degrees(.1),roll=0.)),
                get_velocity=lambda:N(x=0.,y=0.),get_acceleration=lambda:N(x=0.,y=0.),
                get_angular_velocity=lambda:N(x=0.,y=0.,z=0.))
        snap=N(find=lambda _:actor,frame=1,timestamp=N(elapsed_seconds=0.))
        obs=observation_from_snapshot(snap,1,com_offset_m=(.4,-.1,2.5),max_pitch_deg=10.)
        self.assertAlmostEqual(obs.tractor.x_m,10.)
        self.assertAlmostEqual(obs.tractor.y_m,-20.)
        self.assertAlmostEqual(obs.tractor.yaw_rad,-.2)


if __name__=='__main__':unittest.main()
