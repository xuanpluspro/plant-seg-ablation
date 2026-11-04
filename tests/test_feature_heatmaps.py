import ast
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from PIL import Image
from utils.feature_heatmaps import (plan_inputs,normalize_pair,resize_response,heatmap_overlay,
    load_gt,default_palette,indexed_mask,panel)

class HeatmapTests(unittest.TestCase):
    def test_pair_uses_joint_range(self):
        a,b,bounds=normalize_pair(np.array([[0.,1.]]),np.array([[2.,4.]]))
        np.testing.assert_allclose(a,[[0,.25]]);np.testing.assert_allclose(b,[[.5,1.]])
        self.assertEqual(bounds,(0,4))
    def test_constant_and_invalid_maps(self):
        a,b,_=normalize_pair(np.ones((2,2)),np.ones((2,2)))
        self.assertFalse(a.any());self.assertFalse(b.any())
        with self.assertRaises(ValueError):normalize_pair(np.zeros((2,2)),np.zeros((1,2)))
        with self.assertRaises(ValueError):normalize_pair(np.array([[np.nan]]),np.zeros((1,1)))
    def test_resize_and_overlay_preserve_source(self):
        image=Image.new('RGB',(6,4),(100,120,130));original=np.asarray(image).copy()
        response=resize_response(np.ones((2,3)),image.size)
        self.assertEqual(response.shape,(4,6))
        out=heatmap_overlay(image,np.zeros((4,6)),alpha=0)
        np.testing.assert_array_equal(np.asarray(out),original);np.testing.assert_array_equal(np.asarray(image),original)
    def test_relative_unicode_paths_and_collisions(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);src=root/'输入';(src/'sub').mkdir(parents=True)
            (src/'sub/叶.jpg').touch();plan=plan_inputs(src,root/'out')
            self.assertEqual(plan[0][2],root/'out/images/sub/叶')
            (src/'sub/叶.png').touch()
            with self.assertRaises(ValueError):plan_inputs(src,root/'out')
            with self.assertRaises(ValueError):plan_inputs(src,src/'out')
    def test_palette_gt_and_prediction(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'gt.png';palette=np.array([[0,0,0],[50,255,132],[50,132,255],[214,255,50]],np.uint8)
            labels=np.array([[0,1],[2,3]],np.uint8);indexed_mask(labels,palette).save(path)
            gt,p=load_gt(path,4,(2,2),'index')
            np.testing.assert_array_equal(gt,labels);np.testing.assert_array_equal(p,palette)
            np.testing.assert_array_equal(np.asarray(indexed_mask(gt,p).convert('RGB')),palette[labels])
    def test_binary255_and_invalid_gt(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'gt.png';Image.fromarray(np.array([[0,255]],np.uint8)).save(path)
            gt,_=load_gt(path,2,(2,1),'binary255');np.testing.assert_array_equal(gt,[[0,1]])
            with self.assertRaises(ValueError):load_gt(path,2,(2,1),'index')
            with self.assertRaises(ValueError):load_gt(path,2,(1,1),'binary255')
    def test_panel_dimensions(self):
        image=Image.new('RGB',(20,10));out=panel([image,image],['H','Y'])
        self.assertEqual(out.size,(40,46))
        with self.assertRaises(ValueError):panel([image],[])
    def test_observation_hooks_and_cleanup_without_torch(self):
        # Execute only hook class with fake tensor/module; never construct a neural network.
        source=Path(__file__).resolve().parents[1]/'visualize_dcam.py'
        cls=next(n for n in ast.parse(source.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='DCAMCapture')
        ns={};exec(compile(ast.Module(body=[cls],type_ignores=[]),'capture-test','exec'),ns)
        class Handle:
            def __init__(self):self.removed=False
            def remove(self):self.removed=True
        class Module:
            def register_forward_hook(self,hook):self.hook=hook;self.handle=Handle();return self.handle
        class Tensor:
            def __init__(self,x):self.x=np.array(x);self.shape=self.x.shape
            def detach(self):return self
            def float(self):return self
            def abs(self):return Tensor(abs(self.x))
            def mean(self,dim):return Tensor(self.x.mean(axis=dim))
            def __getitem__(self,i):return Tensor(self.x[i])
            def cpu(self):return self
            def numpy(self):return self.x
        m=Module();m.project_high=Module();cap=ns['DCAMCapture'](m)
        x=Tensor([[[[-2,4]],[[4,-2]]]])
        self.assertIsNone(m.project_high.hook(m.project_high,(),x));m.hook(m,(),x)
        np.testing.assert_array_equal(cap.maps['projected_deep'],[[3,3]])
        self.assertEqual(cap.shapes['dcam_output'],[1,2,1,2]);cap.close()
        self.assertTrue(m.handle.removed and m.project_high.handle.removed)
