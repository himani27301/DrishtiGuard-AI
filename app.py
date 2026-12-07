import gradio as gr, json, uuid, sqlite3, os, zipfile
import cv2, numpy as np
from pathlib import Path
from datetime import datetime, timezone
from cryptography.fernet import Fernet
from reportlab.pdfgen import canvas
from core import classify,triage,GRADES
ROOT=Path('local_data'); ROOT.mkdir(exist_ok=True)
key=ROOT/'demo.key'
if not key.exists(): key.write_bytes(Fernet.generate_key()); os.chmod(key,0o600)
f=Fernet(key.read_bytes()); db=ROOT/'demo.sqlite'
def conn():
    c=sqlite3.connect(db); c.execute('CREATE TABLE IF NOT EXISTS referrals(id TEXT PRIMARY KEY, payload BLOB)'); return c
def save(r):
    with conn() as c:c.execute('INSERT OR REPLACE INTO referrals VALUES (?,?)',(r['id'],f.encrypt(json.dumps(r).encode())))
def records():
    with conn() as c:return [json.loads(f.decrypt(p)) for (p,) in c.execute('SELECT payload FROM referrals')]
def screen(patient,worker,consent,left,right):
    if not consent or not patient.strip() or not worker.strip(): return 'Consent, sample patient ID and worker required',None
    def eye(x):
        if x is None:return {'state':'missing'}
        try:return classify(x, 'models/dr.tflite' if Path('models/dr.tflite').exists() else 'models/legacy.tflite',legacy=not Path('models/dr.tflite').exists())
        except Exception as e:return {'state':'uncertain','reason':'Inference failed: '+type(e).__name__}
    l,r=eye(left),eye(right); action,worst=triage(l,r)
    rec={'id':'DG-'+uuid.uuid4().hex[:12], 'patient':patient,'worker':worker,'left':l,'right':r,'action':action,'worst_candidate_grade':worst,'status':'Awaiting visit','created':datetime.now(timezone.utc).isoformat()}; save(rec)
    pdf=ROOT/(rec['id']+'.pdf'); c=canvas.Canvas(str(pdf)); c.setFont('Helvetica-Bold',18); c.drawString(45,790,'DrishtiGuard AI | DEMO REFERRAL'); c.setFont('Helvetica',11)
    lines=['Research prototype - NOT for clinical use', 'Referral: '+rec['id'],'Sample patient: '+patient,'Worker: '+worker,'Action: '+action,'Status: Awaiting visit']
    for label,e in [('Left',l),('Right',r)]:lines.append(label+': '+e['state']+'; '+(GRADES[e['candidate_grade']]+' (unvalidated candidate)' if 'candidate_grade' in e else e.get('reason','')))
    for i,line in enumerate(lines):c.drawString(45,750-i*23,line[:100])
    c.save(); return json.dumps(rec,indent=2),str(pdf)
def update(ref,status):
    for r in records():
        if r['id']==ref:
            allowed={'Awaiting visit':['Clinic acknowledged'],'Clinic acknowledged':['Visit confirmed'],'Visit confirmed':['Completed'],'Completed':[]}
            if status not in allowed[r['status']]:return 'Invalid transition'
            r['status']=status; save(r); return 'Updated '+ref
    return 'Referral not found'
with gr.Blocks(title='DrishtiGuard AI') as demo:
    gr.Markdown('# DrishtiGuard AI\nRetinal screening that works offline. Referrals that don’t end at detection.\n**Research demonstration only — use synthetic IDs, not real patient data.**')
    with gr.Tab('Screening'):
        with gr.Row(): patient=gr.Textbox(label='Sample patient ID'); worker=gr.Textbox(label='Assigned worker')
        consent=gr.Checkbox(label='Demo consent recorded')
        with gr.Row(): left=gr.Image(label='Left fundus image',type='numpy'); right=gr.Image(label='Right fundus image',type='numpy')
        run=gr.Button('Screen both eyes',variant='primary'); result=gr.Textbox(label='Screening results',lines=12); pdf=gr.File(label='Referral PDF'); run.click(screen,[patient,worker,consent,left,right],[result,pdf])
    with gr.Tab('Referral tracker'):
        refresh=gr.Button('Refresh local records'); data=gr.JSON(); refresh.click(records,outputs=data)
        ref=gr.Textbox(label='Referral ID'); status=gr.Dropdown(['Clinic acknowledged','Visit confirmed','Completed'],label='Next status'); change=gr.Button('Simulate clinic status update'); message=gr.Textbox(); change.click(update,[ref,status],message)
if __name__=='__main__':demo.launch(server_name='127.0.0.1',share=False)
