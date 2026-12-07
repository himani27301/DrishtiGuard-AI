"""Train MobileNetV3 on manifest path,grade,patient_id. No invented patient IDs."""
import argparse,json,pathlib
import numpy as np,pandas as pd,tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score,cohen_kappa_score,confusion_matrix,classification_report
p=argparse.ArgumentParser(); p.add_argument('manifest'); p.add_argument('--epochs',type=int,default=12); args=p.parse_args()
tf.keras.utils.set_random_seed(42)
df=pd.read_csv(args.manifest); assert df[['path','grade','patient_id']].notna().all().all(); assert set(df.grade)==set(range(5)); assert df.path.is_unique
split=lambda d: next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=42).split(d,groups=d.patient_id))
a,b=split(df); train=df.iloc[a]; test=df.iloc[b]; a,b=split(train); val=train.iloc[b]; train=train.iloc[a]
assert not (set(train.patient_id)&set(val.patient_id) or set(train.patient_id)&set(test.patient_id) or set(val.patient_id)&set(test.patient_id))
def ds(d,shuffle=False):
    z=tf.data.Dataset.from_tensor_slices((d.path.astype(str).tolist(),d.grade.astype(int).tolist()))
    def load(p,y):
        x=tf.io.decode_image(tf.io.read_file(p),channels=3,expand_animations=False); return tf.image.resize(x,[224,224]),y
    if shuffle:z=z.shuffle(len(d),seed=42)
    return z.map(load,num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)
base=tf.keras.applications.MobileNetV3Small(input_shape=(224,224,3),include_top=False,weights='imagenet',include_preprocessing=True); base.trainable=False
x=tf.keras.Input((224,224,3)); h=base(x,training=False); h=tf.keras.layers.GlobalAveragePooling2D()(h); y=tf.keras.layers.Dense(5,activation='softmax')(h); model=tf.keras.Model(x,y)
model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy']); model.fit(ds(train,True),validation_data=ds(val),epochs=args.epochs,callbacks=[tf.keras.callbacks.EarlyStopping(patience=3,restore_best_weights=True)])
out=pathlib.Path('models'); out.mkdir(exist_ok=True); model.save(out/'dr.keras')
c=tf.lite.TFLiteConverter.from_keras_model(model); c.optimizations=[tf.lite.Optimize.DEFAULT]
def representative():
    for x,_ in ds(train).unbatch().take(200):yield [x[None]]
c.representative_dataset=representative; c.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]; c.inference_input_type=tf.int8; c.inference_output_type=tf.int8
(out/'dr.tflite').write_bytes(c.convert()); it=tf.lite.Interpreter(model_path=str(out/'dr.tflite')); it.allocate_tensors(); i,o=it.get_input_details()[0],it.get_output_details()[0]; pred=[]; truth=[]
for x,y in ds(test).unbatch():
    s,z=i['quantization']; it.set_tensor(i['index'],np.clip(np.round(x.numpy()[None]/s+z),-128,127).astype(np.int8)); it.invoke(); pred.append(int(it.get_tensor(o['index'])[0].argmax())); truth.append(int(y))
t=np.array(truth)>=2; q=np.array(pred)>=2
metrics={'n':len(truth),'accuracy':accuracy_score(truth,pred),'quadratic_kappa':cohen_kappa_score(truth,pred,weights='quadratic'),'sensitivity_grade_ge_2':float(q[t].mean()) if t.any() else None,'specificity_grade_ge_2':float((~q[~t]).mean()) if (~t).any() else None,'confusion_matrix':confusion_matrix(truth,pred,labels=range(5)).tolist(),'classification_report':classification_report(truth,pred,labels=range(5),output_dict=True,zero_division=0)}
(out/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(metrics)
