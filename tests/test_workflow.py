import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import app
class Workflow(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); root=Path(self.tmp.name)
        self.patches=[patch.object(app,'ROOT',root),patch.object(app,'db',root/'demo.sqlite')]
        for p in self.patches:p.start()
    def tearDown(self):
        for p in self.patches:p.stop()
        self.tmp.cleanup()
    def test_consent(self):
        self.assertIsNone(app.screen('DEMO','Worker',False,None,None)[1]); self.assertEqual(app.records(),[])
    def test_pdf_and_referral(self):
        result,pdf=app.screen('DEMO','Worker',True,None,None); r=json.loads(result)
        self.assertEqual(r['left']['state'],'missing'); self.assertIn('Review',r['action']); self.assertTrue(Path(pdf).read_bytes().startswith(b'%PDF')); self.assertEqual(len(app.records()),1)
        self.assertEqual(app.update(r['id'],'Completed'),'Invalid transition')
        for s in ['Clinic acknowledged','Visit confirmed','Completed']:self.assertTrue(app.update(r['id'],s).startswith('Updated'))
        self.assertEqual(app.records()[0]['status'],'Completed')
    def test_inference_failure(self):
        with patch.object(app,'classify',side_effect=RuntimeError('demo')):
            result,_=app.screen('DEMO','Worker',True,np.zeros((224,224,3),np.uint8),None)
        self.assertEqual(json.loads(result)['left']['state'],'uncertain')
