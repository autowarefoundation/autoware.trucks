from pathlib import Path
import math
import sys
from types import SimpleNamespace as N
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from native_coupling.adapter import observation_from_snapshot,apply_wrench


class AdapterTests(unittest.TestCase):
    def snapshot(self,pitch=0.,roll=0.):
        t=N(location=N(x=10.,y=20.),rotation=N(yaw=90.,pitch=pitch,roll=roll))
        a=N(get_transform=lambda:t,get_velocity=lambda:N(x=3.,y=4.),
            get_acceleration=lambda:N(x=.1,y=.2),get_angular_velocity=lambda:N(z=30.))
        return N(find=lambda actor_id:a,frame=7,timestamp=N(elapsed_seconds=1.))

    def test_reflection_and_degrees_conversion(self):
        obs=observation_from_snapshot(self.snapshot(),1)
        self.assertEqual((obs.tractor.x_m,obs.tractor.y_m),(10.,-20.))
        self.assertEqual((obs.tractor.vx_mps,obs.tractor.vy_mps),(3.,-4.))
        self.assertAlmostEqual(obs.tractor.yaw_rad,-math.pi/2)
        self.assertAlmostEqual(obs.tractor.yaw_rate_radps,-math.pi/6)
        self.assertEqual(obs.bootstrap_acceleration,(.1,-.2,0.))

    def test_tilt_and_nan_are_rejected(self):
        for pitch,roll in [(6,0),(0,6),(float('nan'),0)]:
            with self.assertRaises(ValueError):observation_from_snapshot(self.snapshot(pitch,roll),1)

    def test_batch_torque_bypasses_broken_actor_helper_and_never_ticks(self):
        calls=[]
        commands=N(ApplyForce=lambda a,v:('force',a,v),ApplyTorque=lambda a,v:('torque',a,v))
        carla=N(command=commands,Vector3D=lambda *v:v)
        def batch(commands,do_tick):
            calls.append((commands,do_tick))
            return [N(has_error=lambda:False),N(has_error=lambda:False)]
        client=N(apply_batch_sync=batch)
        step=N(feedback_enabled=True,force_on_tractor_n=(2.,3.),moment_on_tractor_nm=4.)
        apply_wrench(carla,client,5,step,10000.)
        self.assertEqual(calls,[([('force',5,(2.,-3.,0.)),('torque',5,(0.,0.,-40000.))],False)])

    def test_shadow_does_not_send_a_wrench(self):
        client=N(apply_batch_sync=lambda *a:self.fail('shadow sent commands'))
        apply_wrench(None,client,1,N(feedback_enabled=False),1.)


if __name__=='__main__':unittest.main()
