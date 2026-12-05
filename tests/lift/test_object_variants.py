"""单primitive的XML、旋转支持高度与原始XML不变性。"""
import unittest
import numpy as np
from mlpj.lift.object_variants import make_variant_xml,vertical_support

XML='<mujoco><worldbody><body><geom name="cube_g0" type="box" size=".02 .02 .02"/><geom name="cube_g0_vis" type="box" size=".02 .02 .02"/></body></worldbody></mujoco>'


class ObjectTests(unittest.TestCase):
    def test_original_box_xml_unchanged(self):
        xml,spec=make_variant_xml(XML,'box',.06,[1,.005,.0001])
        self.assertEqual(xml,XML)
        self.assertEqual(spec['size'],[.02,.02,.02])

    def test_support_geometry_rotation(self):
        eye=np.eye(3);tilt=np.array([[1,0,0],[0,0,-1],[0,1,0]])
        self.assertAlmostEqual(vertical_support('box',[.02,.03,.04],eye),.04)
        self.assertAlmostEqual(vertical_support('box',[.02,.03,.04],tilt),.03)
        self.assertAlmostEqual(vertical_support('cylinder',[.02,.04],eye),.04)
        self.assertAlmostEqual(vertical_support('cylinder',[.02,.04],tilt),.02)
        self.assertAlmostEqual(vertical_support('sphere',[.03],tilt),.03)
        self.assertIn('type="sphere"',make_variant_xml(XML,'sphere',.06,[1,.005,.0001])[0])

    def test_geometric_metrics_keep_full_denominator(self):
        import json
        import tempfile
        from pathlib import Path
        from mlpj.lift.eval.run_act_validation import write_metrics
        fields=['success_any','stable_native_success_10_steps','success_final','first_lift_hold_success','first_lift_hold_2s_success']
        result={k:True for k in fields}
        result.update(first_lift_hold_status='success',first_lift_step=40,first_success_step=40,first_lift_confirmation_step=49)
        result['geometric_metrics']=dict(result)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            write_metrics(root,{'metric_hold_seconds':2.,'control_freq':20},[],[result],3)
            data=json.loads((root/'metrics.json').read_text())['geometric_metrics']
            self.assertEqual(data['counts']['first_lift_hold_success'],1)
            self.assertAlmostEqual(data['rates']['first_lift_hold_success'],1/3)
            self.assertEqual(data['lift_latency']['first_lift_step']['not_observed_or_incomplete'],2)
