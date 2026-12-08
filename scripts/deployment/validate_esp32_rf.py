"""M4.5: compare actual ESP32 RF with frozen sklearn model, Validation only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import time
import tempfile
import joblib
import numpy as np
import serial

SHA = '1a6c6a587cd9931cf09fb5968c0d008038fc4961e23387204fa66987d5d68ab6'
THRESHOLD = 0.3224545942621212
N = 24600

def file_sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def check(ok, msg):
    if not ok: raise RuntimeError(msg)

def send(port, line):
    data = (line + '\n').encode('ascii')
    chunk_size = 64

    for offset in range(0, len(data), chunk_size):
        chunk = data[offset:offset + chunk_size]
        port.write(chunk)
        port.flush()
        time.sleep(0.02)

def receive(port):
    return port.readline().decode('ascii',errors='replace').strip()

def handshake(port):
    deadline=time.monotonic()+45
    while time.monotonic()<deadline:
        send(port,'PING')
        limit=time.monotonic()+1.5
        while time.monotonic()<limit:
            line=receive(port)
            if line.startswith('RF_READY,'):
                check(line=='RF_READY,'+SHA,'ESP32 model SHA mismatch')
                return
            if line: print('ESP32:',line,flush=True)
    raise RuntimeError('No RF_READY. Check port, reset ESP32 and close Serial Monitor.')

def infer(port, i, row):
    # Network-order pack gives hex representation of uint32 bits; ESP32 reconstructs float via memcpy.
    payload=struct.pack('>34f',*row).hex()
    send(port,f'RF,{i},{payload}')
    deadline=time.monotonic()+5
    while time.monotonic()<deadline:
        line=receive(port)
        if line.startswith('RF_ERROR,'): raise RuntimeError(line)
        if line.startswith('RF_RESULT,'):
            _,got,score,label,us=line.split(',')
            check(int(got)==i,'Unexpected result ID; stopping to avoid mismatched rows')
            score=float(score); label=int(label); us=int(us)
            check(math.isfinite(score) and 0<=score<=1 and label in (0,1) and us>=0,'Invalid ESP32 result')
            check(label==int(score>=THRESHOLD),'ESP32 label disagrees with locked threshold')
            return score,label,us
    raise RuntimeError(f'Timeout on Validation index {i}')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--port',default='/dev/ttyACM0')
    ap.add_argument('--all',action='store_true',help='all 24600 Validation windows')
    args=ap.parse_args()
    root=Path.cwd(); out=root/'artifacts/deployment/random_forest'
    cp=root/'artifacts/random_forest/rf_baseline.joblib'; scaler=root/'data/processed/m2_w200_s100/scaler.json'
    threshold_file=root/'artifacts/evaluation/validation_threshold_analysis.json'
    manifest=json.loads((out/'fall_rf_v1.manifest.json').read_text())
    paths=[cp,scaler,threshold_file,out/'fall_rf_v1.bin']
    before={p:file_sha(p) for p in paths}
    check(manifest['model_sha256']==before[paths[3]]==SHA and manifest['locked_threshold']==THRESHOLD,'Wrong model/threshold')
    check(manifest['checkpoint_sha256']==before[cp] and manifest['scaler_json_sha256']==before[scaler] and manifest['validation_threshold_json_sha256']==before[threshold_file],'Checkpoint/scaler/threshold hash mismatch')
    from src.feature_engineering import FEATURE_NAMES, extract_features
    from src.final_binary_pipeline import FinalBinaryPipeline, PipelineConfig
    bundle=joblib.load(cp); model=bundle['model']; model.n_jobs=1
    check(list(FEATURE_NAMES)==list(bundle['feature_names'])==manifest['feature_names'],'Wrong feature order')
    check(list(model.classes_)==[0,1],'Wrong classes')
    val=FinalBinaryPipeline(PipelineConfig.from_project_root(root)).load_split('validation')
    x=extract_features(val.X); y=np.asarray(val.y).reshape(-1)
    check(x.shape==(N,34) and x.dtype==np.float32 and np.isfinite(x).all() and y.shape==(N,) and val.loss_mask.all(),'Wrong Validation shape/dtype')
    p=model.predict_proba(x)[:,1]; pred=(p>=THRESHOLD).astype(int)
    check(np.isfinite(p).all(),'Invalid Python scores')
    cm=[int(np.sum((y==a)&(pred==b))) for a,b in [(0,0),(0,1),(1,0),(1,1)]]
    check(cm==[23630,243,36,691],'Python reference does not match frozen Validation')
    near=np.flatnonzero(np.abs(p-THRESHOLD)<=.01)
    check(len(near)==18,'Unexpected near-threshold count')
    rng=np.random.default_rng(42)
    if args.all: ids=np.arange(N)
    else:
        # Include boundary cases, then deterministic balanced sampling by true labels.
        mandatory=set(map(int,near))|{3123,12151}
        picked=[]
        for cls in (0,1):
            have=sorted(i for i in mandatory if y[i]==cls)
            pool=np.array([i for i in np.flatnonzero(y==cls) if i not in mandatory])
            picked.extend(have+list(rng.choice(pool,100-len(have),replace=False)))
        ids=np.array(sorted(picked))
    print(f'Reference ready: {len(ids)} windows; {len(near)} near threshold; port={args.port}',flush=True)
    run=Path(tempfile.mkdtemp(prefix='esp32_rf_validation_',dir=out))
    rows=[]; max_err=0.0
    with serial.Serial(port=args.port,baudrate=115200,timeout=.25,write_timeout=3) as port, (run/'results.csv').open('w',newline='') as f:
        writer=csv.writer(f); writer.writerow(['window_index','y_true','python_score','esp32_score','python_label','esp32_label','absolute_error','inference_us'])
        handshake(port); print('ESP32 HANDSHAKE: PASS',flush=True)
        for k,i in enumerate(ids,1):
            i=int(i); score,label,us=infer(port,i,x[i]); err=abs(float(p[i])-score)
            row=[i,int(y[i]),float(p[i]),score,int(pred[i]),label,err,us]
            rows.append(row); max_err=max(max_err,err); writer.writerow(row); f.flush()
            if k%25==0 or k==len(ids): print(f'{k}/{len(ids)}; max error so far={max_err:.3g}',flush=True)
    errors=np.array([r[6] for r in rows]); times=np.array([r[7] for r in rows]); mismatches=[r[0] for r in rows if r[4]!=r[5]]
    protected=all(file_sha(path)==h for path,h in before.items())
    near_set=set(map(int,near))
    report={'scope':'Validation only; RF inference on precomputed float32 features; no sensor or preprocessing test', 'model_sha256':SHA,'windows':len(rows),'all_validation':bool(args.all),'true_not_fall':sum(r[1]==0 for r in rows),'true_fall':sum(r[1]==1 for r in rows),'near_threshold_tested':sum(r[0] in near_set for r in rows),'matching_labels':len(rows)-len(mismatches),'label_mismatches':len(mismatches),'first_mismatch_indices':mismatches[:20],'mean_absolute_score_error':float(errors.mean()),'max_absolute_score_error':float(errors.max()),'old_failure_cases':[{'window_index':r[0],'python_score':r[2],'esp32_score':r[3],'same_label':r[4]==r[5]} for r in rows if r[0] in (3123,12151)],'inference_us':{'mean':float(times.mean()),'p50':float(np.percentile(times,50)),'p95':float(np.percentile(times,95)),'p99':float(np.percentile(times,99)),'max':int(times.max())},'protected_files_unchanged':protected,'pass':bool(not mismatches and errors.max()<=1e-12 and protected)}
    (run/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2)); print('Saved:',run)
    if not report['pass']: raise SystemExit('FAIL: inspect CSV, do not integrate sensor yet.')

if __name__=='__main__': main()
