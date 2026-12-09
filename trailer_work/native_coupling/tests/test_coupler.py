"""Analytical surrogate checks; these do not claim to test native CARLA."""
from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from planar_dynamics.model import Parameters, BodyState
from native_coupling.coupler import NativeTractorCoupler, Observation
from native_coupling.adapter import world_wrench
from native_coupling.private_server import validate_port


def params():
    p=Parameters.load(Path(__file__).resolve().parents[2]/'planar_dynamics/placeholder_parameters.json')
    return replace(p,rolling_resistance_coefficient=0.,air_density_kg_m3=0.,
                   tractor=replace(p.tractor,axles=tuple(replace(a,cornering_stiffness_n_per_rad=0.) for a in p.tractor.axles)),
                   trailer=replace(p.trailer,axles=tuple(replace(a,cornering_stiffness_n_per_rad=0.) for a in p.trailer.axles)))


def straight(p,drive=8000.,brake=0.,dt=.01,steps=100,enabled=True):
    c=NativeTractorCoupler(p)
    t=BodyState(vx_mps=8.)
    a0=drive/p.tractor.mass_kg
    results=[]
    for i in range(steps):
        out=c.advance(Observation(i*dt,i,t,(a0,0.,0.)),dt,brake,feedback_enabled=enabled)
        fx=out.force_on_tractor_n[0] if enabled else 0.
        ax=(drive+fx)/p.tractor.mass_kg
        t=replace(t,x_m=t.x_m+t.vx_mps*dt+.5*ax*dt*dt,vx_mps=t.vx_mps+ax*dt)
        results.append(out)
    return t,results


def planar_surrogate(p,dt=.01,side=1.,duration=1.):
    """Known constant native force/torque, independent of the prediction code."""
    c=NativeTractorCoupler(p)
    t=BodyState(vx_mps=3.)
    native=(2000.,side*500.,side*1000.)
    mass=p.tractor.mass_kg;inertia=p.tractor.yaw_inertia_kg_m2
    for i in range(round(duration/dt)):
        r=c.advance(Observation(i*dt,i,t,(native[0]/mass,native[1]/mass,native[2]/inertia)),dt)
        ax=(native[0]+r.force_on_tractor_n[0])/mass
        ay=(native[1]+r.force_on_tractor_n[1])/mass
        ar=(native[2]+r.moment_on_tractor_nm)/inertia
        t=BodyState(t.x_m+t.vx_mps*dt+.5*ax*dt*dt,
                    t.y_m+t.vy_mps*dt+.5*ay*dt*dt,
                    t.yaw_rad+t.yaw_rate_radps*dt+.5*ar*dt*dt,
                    t.vx_mps+ax*dt,t.vy_mps+ay*dt,t.yaw_rate_radps+ar*dt)
    return t,r


class CouplerTests(unittest.TestCase):
    def test_constant_force_matches_combination_analytic_solution(self):
        p=params();end,rows=straight(p)
        acceleration=8000/(p.tractor.mass_kg+p.trailer.mass_kg)
        self.assertAlmostEqual(end.vx_mps,8+acceleration,places=9)
        for r in rows:
            self.assertAlmostEqual(r.force_on_tractor_n[0],-p.trailer.mass_kg*acceleration,places=6)
            self.assertAlmostEqual(r.native_free_acceleration[0],1.,places=9)
            self.assertLess(r.reconciliation_position_m,1e-10)
            self.assertLess(r.reconciliation_velocity_mps,1e-10)

    def test_heavier_trailer_slows_the_native_surrogate(self):
        p=params();a,_=straight(p)
        heavy=replace(p,trailer=replace(p.trailer,mass_kg=40000.))
        b,_=straight(heavy)
        self.assertLess(b.vx_mps,a.vx_mps)

    def test_trailer_brake_can_pull_and_slow_tractor(self):
        p=params();end,rows=straight(p,drive=0.,brake=.25)
        brake=.25*sum(a.max_brake_force_n for a in p.trailer.axles)
        expected=-brake/(p.tractor.mass_kg+p.trailer.mass_kg)
        self.assertAlmostEqual(end.vx_mps,8+expected,places=8)
        self.assertLess(rows[0].force_on_tractor_n[0],0.)

    def test_native_deceleration_creates_forward_push(self):
        _,rows=straight(params(),drive=-8000.)
        self.assertGreater(rows[0].force_on_tractor_n[0],0.)

    def test_shadow_mode_does_not_subtract_unapplied_feedback(self):
        end,rows=straight(params(),enabled=False)
        self.assertAlmostEqual(end.vx_mps,9.,places=9)
        self.assertAlmostEqual(rows[-1].native_free_acceleration[0],1.,places=9)

    def test_offline_engine_and_tractor_tyre_changes_do_not_drive_native_tractor(self):
        p=params()
        q=replace(p,max_drive_force_n=1e9,
                  tractor=replace(p.tractor,axles=tuple(replace(a,cornering_stiffness_n_per_rad=1e8,max_brake_force_n=1e8) for a in p.tractor.axles)))
        a,ar=straight(p);b,br=straight(q)
        self.assertEqual(a,b)
        self.assertEqual(ar[-1].force_on_tractor_n,br[-1].force_on_tractor_n)

    def test_constant_force_at_three_timesteps(self):
        values=[straight(params(),dt=dt,steps=round(1/dt))[0].vx_mps for dt in (.01,.05,.1)]
        self.assertLess(max(values)-min(values),1e-10)

    def test_planar_left_right_mirror(self):
        a,ar=planar_surrogate(params(),side=1.)
        b,br=planar_surrogate(params(),side=-1.)
        self.assertAlmostEqual(a.x_m,b.x_m,places=9)
        self.assertAlmostEqual(a.y_m,-b.y_m,places=9)
        self.assertAlmostEqual(a.yaw_rad,-b.yaw_rad,places=9)
        self.assertAlmostEqual(ar.force_on_tractor_n[0],br.force_on_tractor_n[0],places=7)
        self.assertAlmostEqual(ar.force_on_tractor_n[1],-br.force_on_tractor_n[1],places=7)
        self.assertAlmostEqual(ar.moment_on_tractor_nm,-br.moment_on_tractor_nm,places=7)

    def test_planar_prediction_converges_with_exchange_interval(self):
        a,_=planar_surrogate(params(),dt=.02)
        b,_=planar_surrogate(params(),dt=.01)
        ref,_=planar_surrogate(params(),dt=.0025)
        error=lambda t:math.hypot(t.x_m-ref.x_m,t.y_m-ref.y_m)+abs(t.yaw_rad-ref.yaw_rad)
        self.assertLess(error(b),error(a))

    def test_signed_reverse_is_not_frozen(self):
        c=NativeTractorCoupler(params())
        r=c.advance(Observation(0.,0,BodyState(vx_mps=-2.),(-.2,0.,0.)),.01)
        self.assertLess(r.prediction.trailer.vx_mps,-2.)
        self.assertLess(r.prediction.trailer.x_m,-5.7)

    def test_frame_gap_and_duplicate_rejected(self):
        for frame,time in [(0,.01),(2,.01),(1,.02)]:
            c=NativeTractorCoupler(params())
            c.advance(Observation(0.,0,BodyState()),.01)
            with self.assertRaises(ValueError):c.advance(Observation(time,frame,BodyState()),.01)

    def test_drift_is_reported_not_silently_hidden(self):
        c=NativeTractorCoupler(params())
        c.advance(Observation(0.,0,BodyState()),.01)
        out=c.advance(Observation(.01,1,BodyState(x_m=.1)),.01)
        self.assertAlmostEqual(out.reconciliation_position_m,.1)

    def test_excess_drift_stops_without_committing_state(self):
        c=NativeTractorCoupler(params())
        c.advance(Observation(0.,0,BodyState()),.01)
        prior=c.prediction
        with self.assertRaises(ValueError):c.advance(Observation(.01,1,BodyState(x_m=2.)),.01)
        self.assertIs(prior,c.prediction)

    def test_wrench_mirror_and_torque_calibration(self):
        f,t=world_wrench((20.,30.),40.,10000.)
        self.assertEqual(f,(20.,-30.,0.))
        self.assertEqual(t,(0.,0.,-400000.))
        with self.assertRaises(ValueError):world_wrench((0.,0.),0.,0.)

    def test_main_port_and_adjacent_main_ports_are_refused(self):
        for port in [2000,2001,2002,2099,2191,True]:
            with self.assertRaises(ValueError):validate_port(port)
        validate_port(2100)

    def test_invalid_input_does_not_enter_prediction(self):
        c=NativeTractorCoupler(params())
        for dt in [0.,-.1,.2,float('nan'),True]:
            with self.assertRaises(ValueError):c.advance(Observation(0.,0,BodyState()),dt)
        with self.assertRaises(ValueError):c.advance(Observation(0.,0,BodyState(vx_mps=float('nan'))),.01)
        with self.assertRaises(ValueError):c.advance(Observation(0.,0,BodyState()),.01,trailer_brake=2)


if __name__=='__main__':unittest.main()
