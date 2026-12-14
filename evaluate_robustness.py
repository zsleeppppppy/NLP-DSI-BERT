"""Frozen diagnostic probes + full official-dev order-swap checks. No tuning."""
import argparse
import csv
import gc
import hashlib
import json
from collections import Counter,defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification
from train_tfidf import cosine_scores,load_records,metric_summary,write_csv,write_json,pair_key

BASE=Path(__file__).resolve().parent
ROOT=BASE/'artifacts/robustness'


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


class BertScorer:
    def __init__(self,path):
        torch.set_num_threads(4)
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.config=json.loads((path/'decision_threshold.json').read_text(encoding='utf-8'))
        self.threshold=self.config['threshold']
        self.tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        architecture = json.loads((path/'config.json').read_text(encoding='utf-8')).get('architectures', [])
        model_class = AutoModelForSequenceClassification
        if 'DSIBertForMatching' in architecture:
            from modeling_dsi import DSIBertForMatching
            model_class = DSIBertForMatching
        self.model = model_class.from_pretrained(path, local_files_only=True, use_safetensors=True).to(self.device).eval()

    def __call__(self,rows):
        values=[]
        for offset in range(0,len(rows),16):
            batch=rows[offset:offset+16]
            inputs=self.tokenizer([r['sentence1'] for r in batch],[r['sentence2'] for r in batch],
                truncation=True,max_length=self.config['max_length'],padding=True,pad_to_multiple_of=8,return_tensors='pt').to(self.device)
            with torch.inference_mode():
                if self.device=='cuda':
                    with torch.autocast('cuda',dtype=torch.float16):logits=self.model(**inputs).logits
                else:logits=self.model(**inputs).logits
            values.extend(logits.double().softmax(-1)[:,1].cpu().numpy().tolist())
        return np.array(values)


def evaluate(name,score,threshold,cases,dev,signature):
    result_file=ROOT/f'results_{name}.json'
    if result_file.exists():
        cached=json.loads(result_file.read_text(encoding='utf-8'))
        if cached['signature']==signature:
            print('Verified cached robustness:',name,flush=True)
            return cached
        raise ValueError(f'Existing evaluation signature differs: {name}')
    base=[{'sentence1':c['base_sentence1'],'sentence2':c['base_sentence2']} for c in cases]
    variant_scores=score(cases);base_scores=score(base)
    predictions=(variant_scores>=threshold).astype(int);base_predictions=(base_scores>=threshold).astype(int)
    rows=[]
    for i,c in enumerate(cases):
        rows.append({**c,'model':name,'threshold':threshold,'score':float(variant_scores[i]),'pred_label':int(predictions[i]),
                     'base_score':float(base_scores[i]),'base_pred_label':int(base_predictions[i]),
                     'correct':int(predictions[i]==c['label']),'base_correct':int(base_predictions[i]==c['base_label']),
                     'joint_correct':int(predictions[i]==c['label'] and base_predictions[i]==c['base_label']),
                     'prediction_changed':int(predictions[i]!=base_predictions[i])})
    write_csv(ROOT/f'challenge_predictions_{name}.csv',rows)
    categories=[]
    for category in dict.fromkeys(c['category'] for c in cases):
        subset=[r for r in rows if r['category']==category]
        categories.append({'category':category,'n':len(subset),'positive':sum(r['label'] for r in subset),
                           'accuracy':float(np.mean([r['correct'] for r in subset])),
                           'base_accuracy':float(np.mean([r['base_correct'] for r in subset])),
                           'joint_accuracy':float(np.mean([r['joint_correct'] for r in subset])),
                           'prediction_change_rate':float(np.mean([r['prediction_changed'] for r in subset]))})
    write_csv(ROOT/f'category_metrics_{name}.csv',categories)
    forward=score(dev)
    swapped=[{**r,'sentence1':r['sentence2'],'sentence2':r['sentence1']} for r in dev]
    reverse=score(swapped)
    original_pred=(forward>=threshold).astype(int);reversed_pred=(reverse>=threshold).astype(int)
    labels=np.array([r['label'] for r in dev])
    order_rows=[{'id':r['id'],'label':r['label'],'forward_score':float(a),'swapped_score':float(b),
                 'forward_label':int(pa),'swapped_label':int(pb),'label_changed':int(pa!=pb)}
                for r,a,b,pa,pb in zip(dev,forward,reverse,original_pred,reversed_pred)]
    write_csv(ROOT/f'order_predictions_{name}.csv',order_rows)
    results={'model':name,'signature':signature,'threshold':threshold,'n_probes':len(cases),
             'probe_label_counts':dict(Counter(str(c['label']) for c in cases)),
             'probe_metrics':metric_summary(np.array([c['label'] for c in cases]),predictions),
             'probe_joint_accuracy':float(np.mean([r['joint_correct'] for r in rows])),
             'categories':categories,'order_swap':{'n':len(dev),'label_flips':int(np.sum(original_pred!=reversed_pred)),
             'label_flip_rate':float(np.mean(original_pred!=reversed_pred)),
             'mean_absolute_score_change':float(np.mean(np.abs(forward-reverse))),
             'max_absolute_score_change':float(np.max(np.abs(forward-reverse))),
             'forward_metrics':metric_summary(labels,original_pred),'swapped_metrics':metric_summary(labels,reversed_pred)}}
    write_json(result_file,results)
    print('ROBUSTNESS COMPLETE',name,json.dumps({'probe':results['probe_metrics'],'order_swap':results['order_swap']},ensure_ascii=False),flush=True)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--available',action='store_true',help='Evaluate only completed models; otherwise require all seeds')
    args=parser.parse_args()
    manifest=json.loads((ROOT/'challenge_manifest.json').read_text(encoding='utf-8'))
    assert sha(ROOT/'challenge_v1.jsonl')==manifest['sha256']
    cases=[json.loads(line) for line in (ROOT/'challenge_v1.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(cases)==160 and Counter(c['label'] for c in cases)=={0:80,1:80}
    dev=load_records(BASE/'afqmc_public/dev.json')
    train=load_records(BASE/'afqmc_public/train.json')
    train_keys={pair_key(r) for r in train};dev_keys={pair_key(r) for r in dev}
    overlap={'exact_pair_overlap_official_train':sum(pair_key(c) in train_keys for c in cases),
             'exact_pair_overlap_official_dev':sum(pair_key(c) in dev_keys for c in cases)}
    write_json(ROOT/'overlap_audit.json',overlap)
    data_hash=sha(BASE/'afqmc_public/dev.json')
    model_paths={42:BASE/'artifacts/bert',2024:BASE/'artifacts/multiseed/seed_2024',2025:BASE/'artifacts/multiseed/seed_2025'}
    if not args.available:
        for seed,path in model_paths.items():
            if not (path/'completed.json').exists():raise FileNotFoundError(f'Seed {seed} is not complete')
    tf_path=BASE/'artifacts/tfidf/model.joblib';bundle=joblib.load(tf_path)
    results=[evaluate('tfidf',lambda rows:cosine_scores(bundle['vectorizer'],rows),bundle['threshold'],cases,dev,
                      {'model_sha256':sha(tf_path),'suite_sha256':manifest['sha256'],'dev_sha256':data_hash})]
    for seed,path in model_paths.items():
        if not (path/'completed.json').exists():continue
        folder=path/'best_model'
        signature={'model_sha256':sha(folder/'model.safetensors'),'threshold_sha256':sha(folder/'decision_threshold.json'),
                   'suite_sha256':manifest['sha256'],'dev_sha256':data_hash}
        result_file=ROOT/f'results_bert_seed{seed}.json'
        if result_file.exists() and json.loads(result_file.read_text(encoding='utf-8'))['signature']==signature:
            results.append(json.loads(result_file.read_text(encoding='utf-8')));continue
        scorer=BertScorer(folder)
        results.append(evaluate(f'bert_seed{seed}',scorer,scorer.threshold,cases,dev,signature))
        del scorer;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    write_json(ROOT/'evaluation_status.json',{'complete':len(results)==4,'models':[r['model'] for r in results],
        'suite_sha256':manifest['sha256'],'label_status':'provisional authored probes; independent review not completed'})


if __name__=='__main__':main()
