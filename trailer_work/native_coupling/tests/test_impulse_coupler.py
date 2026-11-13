from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from native_coupling.impulse_coupler import ImpulseTractorCoupler
from native_coupling.coupler import Observation
from planar_dynamics.model import BodyState
from test_coupler import params


def run(p,dt=.1,force=8000.,brake=0.,steps=20):
    c=ImpulseTractorCoupler(p);t=BodyState(vx_mps=5.)
    records=[]
    for i in range(steps):
        r=c.advance(Observation(i*dt,i,t),dt,brake)
        vx=t.vx_mps+r.linear_impulse_on_tractor_ns[0]/p.tractor.mass_kg
        vy=t.vy_mps+r.linear_impulse_on_tractor_ns[1]/p.tractor.mass_kg
        rate=t.yaw_rate_radps+r.angular_impulse_on_tractor_nms/p.tractor.yaw_inertia_kg_m2
        t=replace(t,x_m=t.x_m+vx*dt+.5*force/p.tractor.mass_kg*dt*dt,
                  y_m=t.y_m+vy*dt,yaw_rad=t.yaw_rad+rate*dt,
                  vx_mps=vx+force/p.tractor.mass_kg*dt,vy_mps=vy,yaw_rate_radps=rate)
        records.append(r)
    return t,records


class ImpulseTests(unittest.TestCase):
    def test_mass_weighted_acceleration_after_startup(self):
        p=params();dt=.05
        end,rows=run(p,dt=dt,steps=40)
        a=8000/(p.tractor.mass_kg+p.trailer.mass_kg)
        # End snapshots contain the last native force step before its joint projection.
        self.assertAlmostEqual(end.vx_mps,5+a*2+(8000/p.tractor.mass_kg-a)*dt,places=8)
        self.assertAlmostEqual(rows[-1].force_on_tractor_n[0],-p.trailer.mass_kg*a,places=6)

    def test_heavy_trailer_remains_stable(self):
        p=params();heavy=replace(p,trailer=replace(p.trailer,mass_kg=100000.))
        a,_=run(p);b,rows=run(heavy)
        self.assertLess(b.vx_mps,a.vx_mps)
        self.assertTrue(all(r.projection_energy_j<=1e-6 for r in rows))

    def test_longitudinal_momentum_conserved_by_each_impulse(self):
        p=params();c=ImpulseTractorCoupler(p)
        c.advance(Observation(0,0,BodyState(vx_mps=3)),.1)
        prior=c.prediction.trailer
        t=BodyState(x_m=.32,vx_mps=3.4)
        before=p.tractor.mass_kg*t.vx_mps+p.trailer.mass_kg*prior.vx_mps
        r=c.advance(Observation(.1,1,t),.1)
        after=p.tractor.mass_kg*(t.vx_mps+r.linear_impulse_on_tractor_ns[0]/p.tractor.mass_kg)+p.trailer.mass_kg*r.prediction.trailer.vx_mps
        self.assertAlmostEqual(before,after,places=7)
        self.assertLess(r.projection_energy_j,0.)

    def test_no_unpaired_velocity_reset_energy(self):
        _,rows=run(params())
        self.assertTrue(all(r.reconciliation_energy_j==0 for r in rows))
        self.assertTrue(all(r.projection_energy_j<=1e-6 for r in rows))

    def test_trailer_braking_and_tractor_braking_signs(self):
        end,rows=run(params(),force=0.,brake=.1)
        self.assertLess(end.vx_mps,5.)
        self.assertLess(rows[-1].force_on_tractor_n[0],0.)
        _,rows=run(params(),force=-3000.)
        self.assertGreater(rows[-1].force_on_tractor_n[0],0.)

    def test_timestep_error_reduces(self):
        p=params();expected=5+8000/(p.tractor.mass_kg+p.trailer.mass_kg)*2
        errors=[abs(run(p,dt=dt,steps=round(2/dt))[0].vx_mps-expected) for dt in (.1,.05,.01)]
        self.assertGreater(errors[0],errors[1]);self.assertGreater(errors[1],errors[2])

    def test_gap_is_rejected_without_committing(self):
        c=ImpulseTractorCoupler(params());c.advance(Observation(0,0,BodyState()),.1)
        old=c.prediction
        with self.assertRaises(ValueError):c.advance(Observation(.1,2,BodyState()),.1)
        self.assertIs(old,c.prediction)

    def test_stationary_has_no_artificial_force(self):
        c=ImpulseTractorCoupler(params())
        for i in range(20):
            r=c.advance(Observation(i*.1,i,BodyState()),.1)
            self.assertEqual(r.linear_impulse_on_tractor_ns,(0.,0.))

    def test_yaw_impulse_energy_and_mirror(self):
        outputs=[]
        for sign in (1.,-1.):
            c=ImpulseTractorCoupler(params())
            c.advance(Observation(0,0,BodyState(vx_mps=3.)),.1)
            r=c.advance(Observation(.1,1,BodyState(x_m=.3,vy_mps=sign*.1,yaw_rate_radps=sign*.05,vx_mps=3.)),.1)
            self.assertLessEqual(r.projection_energy_j,1e-8);outputs.append(r)
        self.assertAlmostEqual(outputs[0].linear_impulse_on_tractor_ns[1],-outputs[1].linear_impulse_on_tractor_ns[1])
        self.assertAlmostEqual(outputs[0].angular_impulse_on_tractor_nms,-outputs[1].angular_impulse_on_tractor_nms)
