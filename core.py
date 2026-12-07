"""Research prototype only. Never provides clinical clearance."""
import cv2, numpy as np
from pathlib import Path
GRADES=['No DR','Mild','Moderate','Severe','Proliferative DR']
def quality(rgb):
    gray=cv2.cvtColor(cv2.resize(rgb,(224,224)),cv2.COLOR_RGB2GRAY)
    mask=gray>15
    if mask.mean()<.25: return False,'Insufficient visible field'
    v=gray[mask]; focus=cv2.Laplacian(gray,cv2.CV_64F)[mask].var()
    if v.mean()<45 or v.mean()>220: return False,'Exposure check failed'
    if focus<20: return False,'Focus check failed'
    return True,'Basic quality checks passed; retinal validity not established'

def classify(rgb, model_path='models/dr.tflite', legacy=False):
    ok,reason=quality(rgb)
    if not ok: return {'state':'ungradable','reason':reason}
    if not Path(model_path).exists(): return {'state':'uncertain','reason':'Model unavailable'}
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite import Interpreter
    it=Interpreter(model_path=str(model_path),num_threads=2); it.allocate_tensors()
    a,b=it.get_input_details()[0],it.get_output_details()[0]
    x=cv2.resize(rgb,(224,224)).astype(np.float32)[None]
    if legacy: x/=255.
    if a['dtype']!=np.float32:
        s,z=a['quantization']; x=np.clip(np.round(x/s+z),np.iinfo(a['dtype']).min,np.iinfo(a['dtype']).max).astype(a['dtype'])
    it.set_tensor(a['index'],x); it.invoke(); y=it.get_tensor(b['index'])[0].astype(float)
    if b['dtype']!=np.float32:
        s,z=b['quantization']; y=(y-z)*s
    if len(y)!=5 or not np.isfinite(y).all() or abs(y.sum()-1)>.1 or min(y)<-.01: return {'state':'uncertain','reason':'Unexpected model output'}
    g=int(y.argmax()); score=float(y[g])
    return {'state':'uncertain','reason':'Unvalidated model; clinical review required','candidate_grade':g,'score':score,'quality':reason}

def triage(left,right):
    eyes=[left,right]; grades=[e.get('candidate_grade',e.get('grade',-1)) for e in eyes]
    worst=max(grades)
    if any(e.get('state')!='gradable' for e in eyes): return 'Review required / incomplete',worst
    return ('Referral review' if worst>=2 else 'Routine review; no clinical clearance'),worst
