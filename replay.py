"""Replay the released frozen models. No training or parameter updates."""
from pathlib import Path
import argparse,csv,hashlib,json,platform,sys
import numpy as np

ROOT=Path(__file__).resolve().parent

def verify_files():
    entries=(ROOT/'MANIFEST.sha256').read_text(encoding='utf-8').splitlines()
    for line in entries:
        expected,relative=line.split('  ',1)
        p=(ROOT/relative).resolve()
        if not p.is_relative_to(ROOT.resolve()):
            raise ValueError('Manifest entry points outside the release')
        actual=hashlib.sha256(p.read_bytes()).hexdigest()
        if actual!=expected:
            raise ValueError(f'File integrity check failed: {relative}')
    return len(entries)

def csv_write(p,rows):
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)

def regression_metrics(truth,prediction):
    error=np.asarray(prediction,dtype=np.float64)-np.asarray(truth,dtype=np.float64)
    return {'n':len(error),'mae_mm':float(np.abs(error).mean()),
            'rmse_mm':float(np.sqrt(np.square(error).mean())),
            'bias_mm':float(error.mean())}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,default=ROOT/'results')
    ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--verify-only',action='store_true')
    args=ap.parse_args()
    checked=verify_files()
    if args.verify_only:
        print(f'PASS: {checked} release files match MANIFEST.sha256')
        return
    if args.threads<1:ap.error('--threads must be positive')
    import onnxruntime as ort
    config=json.loads((ROOT/'metadata/model_config.json').read_text(encoding='utf-8'))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=args.threads
    opts.inter_op_num_threads=1
    def session(relative):
        return ort.InferenceSession(str(ROOT/relative),sess_options=opts,
                                   providers=['CPUExecutionProvider'])
    data=np.load(ROOT/'test_data/classification.npz',allow_pickle=False)
    x,y=data['X'],data['y']
    assert x.dtype==np.float32 and x.shape==(61,1,65)
    logits=np.empty((3,len(x),3),dtype=np.float32)
    for seed,model in enumerate(config['classification']['models']):
        net=session(model);name=net.get_inputs()[0].name
        for i,row in enumerate(x):
            logits[seed,i]=net.run(None,{name:row[None]})[0][0]
    maximum_logit_error=float(np.abs(logits-data['expected_logits']).max())
    assert np.allclose(logits,data['expected_logits'],atol=5e-4,rtol=1e-5)
    seed_predictions=logits.argmax(axis=2)
    assert np.array_equal(seed_predictions,data['expected_seed_predictions'])
    vote=np.array([np.bincount(seed_predictions[:,i],minlength=3).argmax()
                   for i in range(len(x))],dtype=np.int64)
    assert np.array_equal(vote,data['expected_vote'])
    cm=np.zeros((3,3),dtype=np.int64)
    np.add.at(cm,(y,vote),1)
    classes=config['classification']['class_names']
    precision=np.divide(cm.diagonal(),cm.sum(axis=0),out=np.zeros(3),where=cm.sum(axis=0)>0)
    recall=np.divide(cm.diagonal(),cm.sum(axis=1),out=np.zeros(3),where=cm.sum(axis=1)>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(3),where=(precision+recall)>0)
    classification={'scope':'One held-out device only (manuscript D1, archive D5)',
                    'n':len(x),'correct':int((vote==y).sum()),
                    'accuracy_percent':float((vote==y).mean()*100),
                    'macro_f1_percent':float(f1.mean()*100),
                    'confusion_matrix_truth_rows_prediction_columns':cm.tolist(),
                    'maximum_logit_difference':maximum_logit_error,
                    'matches_archived_seed_predictions':True,
                    'matches_archived_vote':True}
    classification_rows=[{'test_id':f'C{i+1:04d}','device_id':'D1',
                          'truth_class':classes[int(y[i])],
                          'seed0':classes[int(seed_predictions[0,i])],
                          'seed1':classes[int(seed_predictions[1,i])],
                          'seed2':classes[int(seed_predictions[2,i])],
                          'prediction':classes[int(vote[i])]} for i in range(len(x))]

    dx=np.load(ROOT/'test_data/diameter_inputs.npy',allow_pickle=False)
    dy=np.load(ROOT/'test_data/diameter_targets_mm.npy',allow_pickle=False)
    groups=np.load(ROOT/'test_data/diameter_triplet_ids.npy',allow_pickle=False)
    archived=np.load(ROOT/'test_data/diameter_expected_predictions_mm.npy',allow_pickle=False)
    assert dx.dtype==np.float32 and dx.shape==(84,2,70)
    net=session(config['diameter']['model']);name=net.get_inputs()[0].name
    transform=config['diameter']['output_transform']
    predicted=np.array([float(net.run(None,{name:row[None]})[0].reshape(-1)[0])
                        *transform['scale']+transform['center'] for row in dx])
    maximum_diameter_error=float(np.abs(predicted-archived).max())
    assert np.allclose(predicted,archived,atol=1e-3,rtol=0)
    diameter_rows=[{'test_id':f'D{i+1:04d}','triplet_id':int(groups[i]),
                    'truth_mm':float(dy[i]),'prediction_mm':float(predicted[i]),
                    'absolute_error_mm':float(abs(predicted[i]-dy[i]))} for i in range(len(dx))]
    triplets=[]
    for group in np.unique(groups):
        mask=groups==group
        assert mask.sum()==3 and len(np.unique(dy[mask]))==1
        truth=float(dy[mask][0]);prediction=float(np.median(predicted[mask]))
        triplets.append({'triplet_id':int(group),'truth_mm':truth,'prediction_mm':prediction,
                         'signed_error_mm':prediction-truth,'absolute_error_mm':abs(prediction-truth)})
    assert len(triplets)==28
    diameter={'scope':'Independent sensor-pair deployment replay; not nine-fold CV',
              'single_grasps':regression_metrics(dy,predicted),
              'median_of_three':regression_metrics([r['truth_mm'] for r in triplets],
                                                     [r['prediction_mm'] for r in triplets]),
              'maximum_archived_prediction_difference_mm':maximum_diameter_error,
              'matches_archived_predictions':True}
    report={'status':'PASS','manifest_files_checked':checked,
            'runtime':{'python':platform.python_version(),'platform':platform.platform(),
                       'numpy':np.__version__,'onnxruntime':ort.__version__,
                       'provider':'CPUExecutionProvider','threads':args.threads},
            'training_performed':False,'classification':classification,'diameter':diameter}
    args.output.mkdir(parents=True,exist_ok=True)
    csv_write(args.output/'classification_predictions.csv',classification_rows)
    csv_write(args.output/'diameter_single_predictions.csv',diameter_rows)
    csv_write(args.output/'diameter_triplet_predictions.csv',triplets)
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':'PASS','classification_n':len(x),
                      'classification_accuracy_percent':classification['accuracy_percent'],
                      'diameter_grasps':len(dx),'diameter_triplets':len(triplets),
                      'diameter_triplet_mae_mm':diameter['median_of_three']['mae_mm']},indent=2))

if __name__=='__main__':main()
