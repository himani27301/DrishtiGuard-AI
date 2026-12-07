import unittest, numpy as np
from core import quality,triage,classify
class TestSafety(unittest.TestCase):
    def test_black(self):self.assertFalse(quality(np.zeros((224,224,3),np.uint8))[0])
    def test_white(self):self.assertFalse(quality(np.full((224,224,3),255,np.uint8))[0])
    def test_missing(self):self.assertIn('Review',triage({'state':'gradable','grade':0},{'state':'missing'})[0])
    def test_uncertain(self):self.assertIn('Review',triage({'state':'gradable','grade':0},{'state':'uncertain','candidate_grade':4})[0])
    def test_worse_eye(self):self.assertEqual(triage({'state':'gradable','grade':0},{'state':'gradable','grade':3})[1],3)
    def test_reject_before_inference(self):self.assertEqual(classify(np.zeros((224,224,3),np.uint8))['state'],'ungradable')
if __name__=='__main__':unittest.main()
