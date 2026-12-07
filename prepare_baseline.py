import zipfile,sys,pathlib
p=pathlib.Path('models'); p.mkdir(exist_ok=True)
with zipfile.ZipFile(sys.argv[1]) as z:
    prefix='Diabetic_Retinopathy-master/app/src/main/assets/'
    labels=z.read(prefix+'label.txt').decode(); print(labels)
    (p/'legacy.tflite').write_bytes(z.read(prefix+'modelUltra.tflite'))
print('Local baseline extracted; verify permission and label mapping before use.')
