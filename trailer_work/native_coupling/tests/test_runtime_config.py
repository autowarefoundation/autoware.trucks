from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock,patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from native_coupling.runtime import TrailerRuntime,controller_gains,resolved_path,forward_speed_limit,configured_manual_gear


class RuntimeConfigTests(unittest.TestCase):
    def test_native_outer_increment_scales_entire_pid_output_by_dt(self):
        values={'speed_kp':.5,'speed_ki':.1,'speed_kd':1.,'accel_kp':2.,'accel_ki':0.,'accel_kd':.25}
        result=controller_gains({'controller_gains_per_second':values},.1)
        self.assertAlmostEqual(result['speed_kp'],.05)
        self.assertAlmostEqual(result['speed_ki'],.01)
        self.assertAlmostEqual(result['accel_kd'],.025)

    def test_bad_gain_rejected(self):
        with self.assertRaises(ValueError):controller_gains({'controller_gains_per_second':{'speed_kp':1}},.1)
        self.assertIsNone(controller_gains({},.1))

    def test_parameter_path_relative_to_rig_not_working_directory(self):
        path=resolved_path('/tmp/project/Simulation/CARLA/ROS2/config/truck.json',
                           '../../../../trailer_work/real_params/vehicle_parameters_to_fill.json')
        self.assertEqual(str(path),'/tmp/project/trailer_work/real_params/vehicle_parameters_to_fill.json')

    def test_forward_speed_default_and_explicit_limit(self):
        self.assertEqual(forward_speed_limit({}),4.5)
        self.assertEqual(forward_speed_limit({'max_forward_speed_mps':8.5}),8.5)
        for value in (True,False,None,'8.5',0,-1,float('nan'),float('inf')):
            with self.subTest(value=value),self.assertRaises(ValueError):
                forward_speed_limit({'max_forward_speed_mps':value})

    def test_speed_guard_stops_before_applying_any_impulse(self):
        for limit,speed in ((4.5,4.501),(8.5,8.501),(8.5,-.301)):
            runtime=TrailerRuntime.__new__(TrailerRuntime)
            runtime.closed=False;runtime.vehicle=Mock();runtime.world=Mock()
            runtime.manual_gear=2;runtime.max_forward_speed=limit;runtime.offset=(0,0,0)
            runtime.metadata={};runtime.frames=0;runtime._metadata=Mock();runtime.coupler=Mock()
            obs=SimpleNamespace(tractor=SimpleNamespace(longitudinal_speed_mps=speed))
            with patch('native_coupling.runtime.observation_from_snapshot',return_value=obs):
                with self.assertRaisesRegex(ValueError,'trailer speed outside'):
                    runtime.before_tick()
            runtime.coupler.advance.assert_not_called()
            self.assertEqual(runtime.metadata['status'],'failed')

    def test_explicit_manual_gear_and_legacy_first_gear(self):
        self.assertIsNone(configured_manual_gear({}))
        self.assertEqual(configured_manual_gear({'manual_first_gear':True}),1)
        self.assertEqual(configured_manual_gear({'manual_first_gear':False,'manual_forward_gear':2}),2)
        for value in (True,False,0,-1,2.,'2'):
            with self.subTest(value=value),self.assertRaises(ValueError):
                configured_manual_gear({'manual_forward_gear':value})
        with self.assertRaises(ValueError):configured_manual_gear({'manual_first_gear':True,'manual_forward_gear':2})
