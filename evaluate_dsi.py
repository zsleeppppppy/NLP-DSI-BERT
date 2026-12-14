"""Run fixed-split diagnostics, symmetric inference, and experiment summaries."""
import argparse
import itertools
import json
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer
from sklearn.metrics import cohen_kappa_score

import evaluate_robustness as robustness
from train_bert import saved_splits
from train_tfidf import choose_threshold, cosine_scores, evaluate, export_predictions, write_csv, write_json

ROOT = Path('artifacts/dsi_full')
SUITE = Path('artifacts/robustness')
SEEDS = (42, 2024, 2025)
GROUPS = {'E0': SEEDS, 'E1': (42,), 'E2': (42,), 'E3_swap': (42,), 'E3': (42,),
          'E4': SEEDS, 'E5': (42,), 'E6': SEEDS, 'E7': (42,)}
TTA = {'E0', 'E4', 'E5', 'E6'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def swapped(rows):
    return [{**row, 'sentence1': row['sentence2'], 'sentence2': row['sentence1']} for row in rows]


class CachedScorer:
    def __init__(self, score):
        self.score = score
        self.cache = {}

    def __call__(self, rows):
        keys = [(row['sentence1'], row['sentence2']) for row in rows]
        missing = list(dict.fromkeys(key for key in keys if key not in self.cache))
        if missing:
            values = self.score([{'sentence1': a, 'sentence2': b} for a, b in missing])
            self.cache.update(zip(missing, values, strict=True))
        return np.asarray([self.cache[key] for key in keys])

    def symmetric(self, rows):
        return 0.5 * (self(rows) + self(swapped(rows)))


class BGEScorer:
    def __init__(self):
        path = Path('models/bge-small-zh-v1.5')
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True, use_safetensors=True).eval()
        self.cache = {}

    @torch.inference_mode()
    def encode(self, texts):
        batches = []
        for start in range(0, len(texts), 64):
            inputs = self.tokenizer(texts[start:start + 64], padding=True, truncation=True,
                                    max_length=128, return_tensors='pt')
            batches.append(normalize(self.model(**inputs).last_hidden_state[:, 0]).numpy())
        return np.concatenate(batches)

    def __call__(self, rows):
        missing = list(dict.fromkeys(row[key] for row in rows for key in ('sentence1', 'sentence2') if row[key] not in self.cache))
        if missing:
            self.cache.update(zip(missing, self.encode(missing), strict=True))
        return np.clip(np.array([np.dot(self.cache[row['sentence1']], self.cache[row['sentence2']]) for row in rows]), 0, 1)


def calibration(rows, probabilities):
    labels = np.array([row['label'] for row in rows])
    bins = np.minimum((probabilities * 10).astype(int), 9)
    ece = sum(mask.mean() * abs(probabilities[mask].mean() - labels[mask].mean())
              for i in range(10) if (mask := bins == i).any())
    return {'brier': float(np.mean((probabilities - labels) ** 2)), 'ece_10': float(ece)}


def fixed_inputs():
    data_dir = Path('afqmc_public')
    splits = saved_splits(data_dir, Path('artifacts/tfidf/split_manifest.csv'))
    manifest = read(SUITE / 'challenge_manifest.json')
    probe_path = SUITE / 'challenge_v1.jsonl'
    if robustness.sha(probe_path) != manifest['sha256']:
        raise ValueError('Probe manifest hash mismatch')
    probes = [json.loads(line) for line in probe_path.read_text(encoding='utf-8').splitlines()]
    if len(probes) != 160:
        raise ValueError('Expected 160 fixed probes')
    return splits, probes, {'suite_sha256': manifest['sha256'], 'dev_sha256': robustness.sha(data_dir / 'dev.json')}


def score_run(key):
    group = key.rsplit('_s', 1)[0]
    splits, cases, signature = fixed_inputs()
    validation, dev = splits['validation'], splits['local_test']
    bge = group == 'E7'
    if bge:
        raw = BGEScorer()
        signature['model_sha256'] = robustness.sha(Path('models/bge-small-zh-v1.5/model.safetensors'))
    else:
        folder = ROOT / key / 'best_model'
        raw = robustness.BertScorer(folder)
        signature['model_sha256'] = robustness.sha(folder / 'model.safetensors')
        signature['threshold_sha256'] = robustness.sha(folder / 'decision_threshold.json')
    scorer = CachedScorer(raw)
    robustness.ROOT = ROOT / 'robustness'
    robustness.ROOT.mkdir(exist_ok=True)
    output = ROOT / key
    output.mkdir(exist_ok=True)
    labels = np.array([row['label'] for row in validation])
    vectorizer = joblib.load('artifacts/tfidf/model.joblib')['vectorizer']
    lexical_val = cosine_scores(vectorizer, validation)
    lexical_dev = cosine_scores(vectorizer, dev)
    gold = np.array([row['label'] for row in dev])
    hard_neg = (gold == 0) & (lexical_dev >= np.quantile(lexical_val[labels == 0], .75))
    hard_pos = (gold == 1) & (lexical_dev <= np.quantile(lexical_val[labels == 1], .25))
    validation_scores = scorer(validation)
    scores = scorer(dev)
    threshold = choose_threshold(labels, validation_scores)[0] if bge else raw.threshold
    if bge:
        export_predictions(output / 'dev_predictions.csv', dev, scores, threshold)
        write_json(output / 'metrics.json', {'threshold': threshold, 'validation': evaluate(validation, validation_scores, threshold),
                   'local_test_official_dev': evaluate(dev, scores, threshold)})
    variants = [('single', scorer, threshold)]
    if group in TTA:
        tta_threshold = choose_threshold(labels, scorer.symmetric(validation))[0]
        variants.append(('tta', scorer.symmetric, tta_threshold))
    diagnostics = {}
    for mode, predict, threshold in variants:
        tag = key if mode == 'single' else key + '_tta'
        dev_scores = predict(dev)
        diagnostic = robustness.evaluate(tag, predict, threshold, cases, dev, {**signature, 'mode': mode})
        diagnostics[mode] = {
            'threshold': threshold, 'metrics': evaluate(dev, dev_scores, threshold),
            'probe_accuracy': diagnostic['probe_metrics']['accuracy'],
            'flip_rate': diagnostic['order_swap']['label_flip_rate'],
            'hard_subgroups': {'high_overlap_negative_n': int(hard_neg.sum()),
                               'high_overlap_false_positive_rate': float((dev_scores[hard_neg] >= threshold).mean()),
                               'low_overlap_positive_n': int(hard_pos.sum()),
                               'low_overlap_false_negative_rate': float((dev_scores[hard_pos] < threshold).mean())},
        }
        if not bge:
            diagnostics[mode]['calibration'] = calibration(dev, dev_scores)
        if mode == 'single':
            export_predictions(output / 'diagnostic_dev_predictions.csv', dev, dev_scores, threshold)
        if mode == 'tta':
            if diagnostic['order_swap']['label_flips'] != 0:
                raise AssertionError('TTA order symmetry failed')
            export_predictions(output / 'dev_predictions_tta.csv', dev, dev_scores, threshold)
    write_json(output / 'diagnostics.json', diagnostics)


def plot_tables(table, probes):
    main = table[(table.seed == 42) & (table['mode'] == 'single')]
    if not main.empty:
        figure, axis = plt.subplots(figsize=(10, 4))
        axis.bar(main.group, main.macro_f1 * 100)
        axis.set(ylabel='Macro-F1 (%)', title='AFQMC model comparison, seed 42')
        figure.tight_layout()
        figure.savefig(ROOT / 'ablation_macro_f1.png', dpi=160)
        plt.close(figure)
    if probes:
        data = pd.DataFrame(probes)
        data.to_csv(ROOT / 'probe_categories.csv', index=False)
        subset = data[data.model.isin(['E0_s42', 'E4_s42', 'E6_s42'])].copy()
        if not subset.empty:
            pivot = subset.pivot(index='category', columns='model', values='accuracy').mul(100)
            pivot.to_csv(ROOT / 'probe_plot_labels.csv')
            pivot.index = np.arange(len(pivot)) + 1
            axis = pivot.plot.bar(figsize=(10, 4), rot=0)
            axis.set(xlabel='Category number (see probe_plot_labels.csv)', ylabel='Accuracy (%)', title='Fixed diagnostic probes')
            axis.figure.tight_layout()
            axis.figure.savefig(ROOT / 'probe_accuracy.png', dpi=160)
            plt.close(axis.figure)


def summarize():
    rows, probes, disagreement, aggregate = [], [], [], []
    for group, seeds in GROUPS.items():
        for seed in seeds:
            key = f'{group}_s{seed}'
            path = ROOT / key / 'diagnostics.json'
            if not path.exists():
                continue
            for mode, d in read(path).items():
                tag = key if mode == 'single' else key + '_tta'
                rows.append({'group': group, 'seed': seed, 'mode': mode, 'threshold': d['threshold'],
                             **{k: d['metrics'][k] for k in ('accuracy', 'macro_f1', 'f1_match')},
                             'probe_accuracy': d['probe_accuracy'], 'flip_rate': d['flip_rate'], **d.get('calibration', {}), **d['hard_subgroups']})
                probes.extend({'model': tag, **item} for item in read(ROOT / 'robustness' / f'results_{tag}.json')['categories'])
    if not rows:
        return
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / 'ablation_results.csv', index=False)
    for (group, mode), frame in table.groupby(['group', 'mode']):
        if len(frame) != 3:
            continue
        fields = ['accuracy', 'macro_f1', 'f1_match', 'threshold', 'flip_rate']
        record = {'group': group, 'mode': mode, 'n': len(frame), 'threshold_range': frame.threshold.max() - frame.threshold.min()}
        for field in fields:
            record.update({field + '_mean': frame[field].mean(), field + '_std': frame[field].std(ddof=1)})
        aggregate.append(record)
        prediction_file = 'diagnostic_dev_predictions.csv' if mode == 'single' else 'dev_predictions_tta.csv'
        for a, b in itertools.combinations(frame.seed, 2):
            x, y = [pd.read_csv(ROOT / f'{group}_s{s}' / prediction_file).set_index('id')['pred_label'].sort_index() for s in (a, b)]
            if not x.index.equals(y.index):
                raise ValueError('Prediction IDs differ between seeds')
            disagreement.append({'group': group, 'mode': mode, 'a': a, 'b': b, 'disagreement': (x != y).mean()})
    if aggregate:
        pd.DataFrame(aggregate).to_csv(ROOT / 'stability_summary.csv', index=False)
        pd.DataFrame(disagreement).to_csv(ROOT / 'seed_disagreement.csv', index=False)
    plot_tables(table, probes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('score', 'summary', 'review', 'occlusion', 'speed', 'kappa'))
    parser.add_argument('names', nargs='*')
    args = parser.parse_args()
    torch.set_num_threads(4)
    {'score': score_run, 'summary': summarize, 'review': review_packet, 'occlusion': occlusion,
     'speed': speed, 'kappa': kappa}[args.task](*args.names)


def review_packet():
    columns = ['id', 'sentence1', 'sentence2', 'true_label', 'pred_label']
    base = pd.read_csv(ROOT / 'E0_s42/dev_predictions.csv', usecols=columns)
    dsi = pd.read_csv(ROOT / 'E4_s42/dev_predictions.csv', usecols=['id', 'pred_label'])
    pairs = base.merge(dsi, on='id', suffixes=('_baseline', '_dsi'), validate='one_to_one')
    gold = pairs.true_label
    before, after = pairs.pred_label_baseline.ne(gold), pairs.pred_label_dsi.ne(gold)
    selections = []
    for tag, mask, size in [('corrected', before & ~after, 20), ('introduced', ~before & after, 15),
                            ('persistent', before & after, 15)]:
        subset = pairs[mask].sample(n=min(size, mask.sum()), random_state=42).assign(stratum=tag)
        selections.append(subset)
    sample = pd.concat(selections).sample(frac=1, random_state=42).reset_index(drop=True)
    sample.insert(0, 'review_id', range(1, len(sample) + 1))
    folder = ROOT / 'human_review'
    folder.mkdir(exist_ok=True)
    sample.to_csv(folder / 'error_review_key.csv', index=False, encoding='utf-8-sig')
    blind = sample[['review_id', 'sentence1', 'sentence2', 'true_label']].assign(category='', notes='')
    for index in (1, 2, 3):
        path = folder / f'reviewer_{index}.csv'
        if not path.exists():
            blind.to_csv(path, index=False, encoding='utf-8-sig')
    (folder / '说明.txt').write_text('每位成员独立填写一份 reviewer CSV。category 四选一：标注噪声、领域知识缺失、否定/数字逻辑误判、意图粒度差异。勿查看 error_review_key.csv。两份填完后可用 evaluate_dsi.py kappa 两个文件的路径计算一致性。\n', encoding='utf-8')


def kappa(*paths):
    if len(paths) < 2:
        raise ValueError('Provide at least two independently completed review sheets')
    allowed = {'标注噪声', '领域知识缺失', '否定/数字逻辑误判', '意图粒度差异'}
    outputs = []
    for a, b in itertools.combinations(paths, 2):
        x, y = [pd.read_csv(path).set_index('review_id')['category'].sort_index() for path in (a, b)]
        if not x.index.is_unique or not x.index.equals(y.index) or not set(x) <= allowed or not set(y) <= allowed:
            raise ValueError('Review files must use the same unique IDs and contain valid completed categories')
        outputs.append({'review_a': a, 'review_b': b, 'n': len(x), 'cohen_kappa': float(cohen_kappa_score(x, y))})
    write_csv(ROOT / 'human_review/reviewer_agreement.csv', outputs)


def occlusion():
    examples = [
        ('automatic', '如何开通自动还款？', '如何关闭自动还款？', ['如何', '开通', '关闭', '自动', '还款']),
        ('number', '逾期3天还能还款吗？', '逾期5天还能还款吗？', ['逾期', '3天', '5天', '还款']),
        ('negation', '没有银行卡可以还款吗？', '有银行卡可以还款吗？', ['没有', '银行卡', '还款']),
        ('paraphrase', '预留手机号怎么修改？', '更换绑定手机号的方法是什么？', ['预留', '手机号', '修改', '更换', '绑定']),
    ]
    output = []
    for model in ('E0_s42', 'E4_s42', 'E6_s42'):
        path = ROOT / model / 'best_model'
        if not (ROOT / model / 'completed.json').exists():
            continue
        score = robustness.BertScorer(path)
        for key, a, b, words in examples:
            rows = [{'sentence1': a, 'sentence2': b}]
            labels = []
            for side, text in [('sentence1', a), ('sentence2', b)]:
                for word in words:
                    if word not in text:
                        continue
                    mask = score.tokenizer.mask_token * len(score.tokenizer.tokenize(word))
                    rows.append({**rows[0], side: text.replace(word, mask, 1)})
                    labels.append((side, word))
            original, *masked = score(rows)
            output.extend({'model': model, 'example': key, 'side': side, 'word': word,
                           'original_probability': original, 'masked_probability': m, 'delta': m - original}
                          for (side, word), m in zip(labels, masked, strict=True))
    if output:
        write_csv(ROOT / 'word_occlusion.csv', output)
        table = pd.DataFrame(output)
        for key, rows in table.groupby('example'):
            pivot = rows.assign(item=rows.side + ':' + rows.word).pivot(index='item', columns='model', values='delta')
            pivot.to_csv(ROOT / f'occlusion_{key}.csv')
            pivot.index = np.arange(len(pivot)) + 1
            axis = pivot.plot.bar(figsize=(8, 3), rot=0)
            axis.set(xlabel='Masked position (see matching CSV)', ylabel='Probability change', title=key)
            axis.figure.tight_layout()
            axis.figure.savefig(ROOT / f'occlusion_{key}.png', dpi=150)
            plt.close(axis.figure)


def speed():
    splits, _, _ = fixed_inputs()
    queries = splits['local_test']
    documents = list(dict.fromkeys(row['sentence2'] for row in splits['train']))[:1000]
    query = queries[0]['sentence1']
    bge = BGEScorer()
    cross = robustness.BertScorer(ROOT / 'E0_s42/best_model')
    records = []
    for count in (1, 1000):
        candidates = documents[:count]
        pairs = [{'sentence1': query, 'sentence2': doc} for doc in candidates]
        start = perf_counter()
        index = bge.encode(candidates)
        indexing_ms = (perf_counter() - start) * 1000
        funcs = {'BGE_cached_candidates': lambda: bge.encode([query]) @ index.T,
                 'BERT_cross_encoder': lambda: cross(pairs)}
        for method, call in funcs.items():
            call()
            for trial in range(3):
                start = perf_counter()
                call()
                records.append({'method': method, 'candidates': count, 'trial': trial + 1, 'device': 'cpu', 'threads': 4,
                                'latency_ms': (perf_counter() - start) * 1000,
                                'candidate_index_ms': indexing_ms if method == 'BGE_cached_candidates' else 0.0})
    write_csv(ROOT / 'retrieval_latency.csv', records)


if __name__ == '__main__':
    main()
