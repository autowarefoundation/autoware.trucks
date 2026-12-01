"""Display audit policy: warn on small excursions, abort on a large or sustained one."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from native_coupling import visual


class RenderAuditTests(unittest.TestCase):
    def test_within_bound_is_ok_and_resets_the_run(self):
        self.assertEqual(visual.render_error_action(0.05,0.12,7),('ok',0))
        self.assertEqual(visual.render_error_action(0.12,0.12,7),('ok',0))   # exactly at the bound is not over it

    def test_small_excursion_only_warns(self):
        self.assertEqual(visual.render_error_action(0.1223,0.12,0),('warn',1))   # the 2 mm excursion that killed the scene
        self.assertEqual(visual.render_error_action(0.30,0.12,5),('warn',6))

    def test_large_single_frame_error_aborts(self):
        self.assertEqual(visual.render_error_action(0.51,0.12,0),('abort',1))
        self.assertEqual(visual.render_error_action(2.0,0.12,0)[0],'abort')

    def test_sustained_excursion_aborts(self):
        over=0
        for k in range(visual.RENDER_SUSTAINED_FRAMES-1):
            action,over=visual.render_error_action(0.2,0.12,over)
            self.assertEqual(action,'warn',k)
        self.assertEqual(visual.render_error_action(0.2,0.12,over)[0],'abort')
        # a good frame in between restarts the count
        action,over=visual.render_error_action(0.2,0.12,over-1)
        self.assertEqual(visual.render_error_action(0.05,0.12,over),('ok',0))

    def test_non_finite_error_aborts(self):
        for bad in (float('nan'),float('inf')):
            self.assertEqual(visual.render_error_action(bad,0.12,0)[0],'abort')
