"""Exercise pin_load.calibrate and TrailerRuntime._apply_pin with fake CARLA objects (no simulator)."""
import math
from pathlib import Path
import sys
import types
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from native_coupling import pin_load
from native_coupling.runtime import TrailerRuntime


class V3:
    def __init__(self,x=0.,y=0.,z=0.):self.x,self.y,self.z=x,y,z


class Cmd:
    def __init__(self,actor_id,vector):self.actor_id,self.vector=actor_id,vector


class ApplyForce(Cmd):pass
class ApplyTorque(Cmd):pass


FAKE_CARLA=types.SimpleNamespace(Vector3D=V3,Location=lambda **k:V3(**k),Transform=lambda loc=None:loc,
                                 command=types.SimpleNamespace(ApplyForce=ApplyForce,ApplyTorque=ApplyTorque))


class Response:
    def __init__(self,error=None):self.error=error
    def has_error(self):return self.error is not None


class Actor:
    """Cube: vertical velocity follows held force*gain; pitch follows the y torque with a chosen sign."""
    def __init__(self,gain,pitch_direction):
        self.id=7;self.vz=0.;self.pitch=0.;self.gain=gain;self.dir=pitch_direction;self.queue=[];self.destroyed=False
    def set_enable_gravity(self,v):pass
    def set_collisions(self,v):pass
    def get_velocity(self):return V3(z=self.vz)
    def set_target_velocity(self,v):self.vz=v.z
    def set_target_angular_velocity(self,v):pass
    def get_transform(self):
        pitch=self.pitch
        return types.SimpleNamespace(get_forward_vector=lambda:V3(math.cos(pitch),0.,math.sin(pitch)))
    def destroy(self):self.destroyed=True


class World:
    def __init__(self,actor):self.actor=actor;self.dt=.1
    def get_blueprint_library(self):
        return types.SimpleNamespace(find=lambda name:types.SimpleNamespace(set_attribute=lambda k,v:None))
    def spawn_actor(self,bp,transform):return self.actor
    def tick(self):
        a=self.actor
        for c in a.queue:
            if isinstance(c,ApplyForce):a.vz+=c.vector.z/100.*self.dt*a.gain
            else:a.pitch+=a.dir*c.vector.y/1e9*self.dt
        a.queue=[]


class Client:
    def __init__(self,actor=None,error=None):self.actor=actor;self.error=error;self.sent=[]
    def apply_batch_sync(self,commands,flag):
        self.sent.append(list(commands))
        if self.actor is not None:self.actor.queue.extend(commands)
        return [Response(self.error) for _ in commands]


def calibrate(gain=1.,direction=1.):
    actor=Actor(gain,direction)
    pin_load.set_step=lambda world,dt:None
    return pin_load.calibrate(FAKE_CARLA,Client(actor),World(actor),.1,572957.8),actor


class CalibrationTests(unittest.TestCase):
    def test_pitch_sign_both_ways(self):
        r,actor=calibrate(1.,1.);self.assertEqual(r['pitch_sign'],1.);self.assertAlmostEqual(r['force_gain'],1.,places=6)
        self.assertTrue(actor.destroyed)
        r,_=calibrate(1.,-1.);self.assertEqual(r['pitch_sign'],-1.)

    def test_force_gain_outside_tolerance_raises_and_cleans_up(self):
        with self.assertRaises(ValueError):
            pin_load.set_step=lambda world,dt:None
            actor=Actor(.1,1.)   # force only acts for one substep
            pin_load.calibrate(FAKE_CARLA,Client(actor),World(actor),.1,572957.8)
        self.assertTrue(actor.destroyed)


def stub(frames,speed_ok=True,error=None):
    pin={'ramp_s':3.,'settle_s':2.,'max_pitch_deg':5.,'static_check':True,'load_n':124649.,
         'hitch_x_from_com_m':-2.64,'pitch_sign':1.,'checked':False}
    return types.SimpleNamespace(pin=pin,frames=frames,dt=.1,torque_units=572957.8,client=Client(error=error),
                                 carla=FAKE_CARLA,vehicle=types.SimpleNamespace(id=7),metadata={})


def transform(pitch=0.,roll=0.,z=-0.2,right=(0.,1.,0.)):
    return types.SimpleNamespace(get_right_vector=lambda:V3(*right),location=V3(z=z),
                                 rotation=types.SimpleNamespace(pitch=pitch,roll=roll))


class ApplyPinTests(unittest.TestCase):
    def test_ramp_and_commands(self):
        s=stub(0);self.assertEqual(TrailerRuntime._apply_pin(s,transform(),0.),0.)
        self.assertEqual(len(s.client.sent[0]),2)
        s=stub(15);ramp=TrailerRuntime._apply_pin(s,transform(),0.)
        self.assertAlmostEqual(ramp,.5)
        force,torque=s.client.sent[0]
        self.assertAlmostEqual(force.vector.z,-.5*124649.);self.assertEqual((force.vector.x,force.vector.y),(0.,0.))
        self.assertAlmostEqual(torque.vector.y,.5*124649.*2.64*572957.8,delta=1.)

    def test_torque_axis_follows_vehicle_heading(self):
        s=stub(40);TrailerRuntime._apply_pin(s,transform(right=(-1.,0.,0.)),0.)
        torque=s.client.sent[0][1]
        self.assertAlmostEqual(torque.vector.x,-124649.*2.64*572957.8,delta=1e3);self.assertEqual(torque.vector.y,0.)

    def test_static_check(self):
        s=stub(60);TrailerRuntime._apply_pin(s,transform(pitch=1.,roll=.2),0.)
        self.assertTrue(s.metadata['vertical_pin_static_check']['performed'])
        self.assertTrue(s.pin['checked'])
        with self.assertRaises(ValueError):TrailerRuntime._apply_pin(stub(60),transform(pitch=7.),0.)
        with self.assertRaises(ValueError):TrailerRuntime._apply_pin(stub(60),transform(roll=-6.),0.)
        moving=stub(60);TrailerRuntime._apply_pin(moving,transform(pitch=7.),5.)   # driving: no static check
        self.assertFalse(moving.metadata['vertical_pin_static_check']['performed'])
        early=stub(30);TrailerRuntime._apply_pin(early,transform(pitch=9.),0.)       # still inside ramp+settle
        self.assertNotIn('vertical_pin_static_check',early.metadata)

    def test_disabled_and_command_errors(self):
        s=stub(60);s.pin=None;self.assertEqual(TrailerRuntime._apply_pin(s,transform(),0.),0.);self.assertEqual(s.client.sent,[])
        with self.assertRaises(RuntimeError):TrailerRuntime._apply_pin(stub(10,error='boom'),transform(),0.)


if __name__=='__main__':
    unittest.main()
