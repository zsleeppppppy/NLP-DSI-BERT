"""Fine-tune Chinese BERT using the exact saved TF-IDF split manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

BASE = Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME', str(BASE / '.cache' / 'huggingface'))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
    Trainer, TrainerCallback, TrainingArguments, set_seed,
)
from data_subsets import select_fraction
from train_tfidf import (
    choose_threshold, evaluate, export_predictions, load_records,
    metric_summary, pair_key, write_csv, write_json,
)


def saved_splits(data_dir, manifest):
    sources = {name: load_records(data_dir / name) for name in ('train.json', 'dev.json')}
    lookup = {name: {str(row['id']): row for row in rows} for name, rows in sources.items()}
    for name, rows in sources.items():
        if len(lookup[name]) != len(rows):
            raise ValueError(f'Duplicate IDs in {name}')
    result = {'train': [], 'validation': [], 'local_test': []}
    seen = set()
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        for item in csv.DictReader(stream):
            source, identity, split = item['source'], item['id'], item['split']
            if (source, identity) in seen:
                raise ValueError('Repeated source/ID in split manifest')
            seen.add((source, identity))
            if split not in result or source not in lookup or identity not in lookup[source]:
                raise ValueError(f'Invalid manifest row: {item}')
            if (split == 'local_test') != (source == 'dev.json'):
                raise ValueError('Manifest source/split mismatch')
            result[split].append(lookup[source][identity])
    if any(not rows for rows in result.values()):
        raise ValueError('Empty data split')
    for left, right in [('train', 'validation'), ('train', 'local_test'), ('validation', 'local_test')]:
        if {pair_key(row) for row in result[left]} & {pair_key(row) for row in result[right]}:
            raise ValueError(f'Question-pair overlap: {left}/{right}')
    return result


def encoded_dataset(rows, tokenizer, max_length):
    dataset = Dataset.from_dict({
        'sentence1': [row['sentence1'] for row in rows],
        'sentence2': [row['sentence2'] for row in rows],
        'labels': [row['label'] for row in rows],
    })
    return dataset.map(
        lambda batch: tokenizer(batch['sentence1'], batch['sentence2'], truncation=True, max_length=max_length),
        batched=True, remove_columns=['sentence1', 'sentence2'],
        load_from_cache_file=False,
    )


def probabilities(logits):
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / exp.sum(axis=1, keepdims=True))[:, 1]


class Progress(TrainerCallback):
    def __init__(self, folder):
        self.folder = folder
        self.started = time.monotonic()

    def on_log(self, args, state, control, logs=None, **kwargs):
        status = {
            'step': state.global_step, 'max_steps': state.max_steps,
            'epoch': state.epoch, 'elapsed_seconds': round(time.monotonic() - self.started, 1),
            **(logs or {}),
        }
        if state.global_step:
            status['estimated_remaining_seconds'] = round(
                status['elapsed_seconds'] / state.global_step * (state.max_steps - state.global_step), 1
            )
        write_json(self.folder / 'progress.json', status)
        with (self.folder / 'progress.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(status, ensure_ascii=False) + '\n')
        print('PROGRESS ' + json.dumps(status, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=BASE / 'afqmc_public')
    parser.add_argument('--split-manifest', type=Path, default=BASE / 'artifacts/tfidf/split_manifest.csv')
    parser.add_argument('--model-dir', type=Path, default=BASE / 'models/bert-base-chinese')
    parser.add_argument('--output-dir', type=Path, default=BASE / 'artifacts/bert')
    parser.add_argument('--train-fraction', type=float, default=1.0)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--gradient-accumulation', type=int, default=2)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--resume-from-checkpoint', type=Path)
    parser.add_argument('--interaction-head', action='store_true')
    parser.add_argument('--debias-alpha', type=float, default=0.0)
    parser.add_argument('--debias-beta', type=float, default=0.0)
    parser.add_argument('--swap-training', action='store_true')
    parser.add_argument('--symmetric-kl', type=float, default=0.0)
    parser.add_argument('--fgm-eps', type=float, default=0.0)
    args = parser.parse_args()
    if min(args.debias_alpha, args.debias_beta, args.symmetric_kl, args.fgm_eps) < 0:
        parser.error('DSI weights must be nonnegative')
    if args.symmetric_kl and not args.swap_training:
        parser.error('symmetric KL requires --swap-training')
    if not args.interaction_head and (args.swap_training or args.debias_alpha or args.debias_beta or args.fgm_eps):
        parser.error('DSI losses require --interaction-head')
    if args.batch_size < 1 or args.gradient_accumulation < 1 or args.epochs < 1:
        parser.error('batch size, accumulation and epochs must be positive')
    if not 8 <= args.max_length <= 512 or args.learning_rate <= 0:
        parser.error('require 8 <= max-length <= 512 and positive learning rate')
    if not 0 < args.train_fraction <= 1:
        parser.error('--train-fraction must be in (0, 1]')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing to silently train on CPU')
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()) and not args.resume_from_checkpoint:
        raise FileExistsError(f'Output is not empty: {output}; choose another folder or resume explicitly')
    output.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    torch.set_num_threads(4)
    splits = saved_splits(args.data_dir, args.split_manifest)
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    print('Saved splits:', {name: len(rows) for name, rows in splits.items()}, flush=True)
    splits['train'] = select_fraction(splits['train'], args.train_fraction, args.seed)
    write_csv(output / 'training_subset.csv', [{'id': row['id'], 'label': row['label']} for row in splits['train']])
    if args.smoke_test:
        splits['train'] = splits['train'][:64]
        splits['validation'] = splits['validation'][:32]
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model_class = AutoModelForSequenceClassification
    model_options = {}
    trainer_class = Trainer
    trainer_options = {}
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    if args.interaction_head:
        from transformers import BertConfig
        from modeling_dsi import DSIBertForMatching, DSITrainer, PairCollator, training_dataset
        config = BertConfig.from_pretrained(args.model_dir, local_files_only=True)
        config.dsi_cls_id = tokenizer.cls_token_id
        config.dsi_sep_id = tokenizer.sep_token_id
        config.id2label = {0: 'not_match', 1: 'match'}
        config.label2id = {'not_match': 0, 'match': 1}
        model_class, model_options = DSIBertForMatching, {'config': config}
        trainer_class = DSITrainer
        trainer_options = {'kl_weight': args.symmetric_kl, 'fgm_eps': args.fgm_eps}
        collator = PairCollator(tokenizer)
    else:
        model_options = {'num_labels': 2, 'id2label': {0: 'not_match', 1: 'match'},
                         'label2id': {'not_match': 0, 'match': 1}}
    model = model_class.from_pretrained(
        args.model_dir, local_files_only=True, use_safetensors=True, **model_options,
    )
    train_dataset = encoded_dataset(splits['train'], tokenizer, args.max_length)
    if args.interaction_head:
        train_dataset = training_dataset(train_dataset, splits['train'], tokenizer, args)
    validation_dataset = encoded_dataset(splits['validation'], tokenizer, args.max_length)
    run_config = {
        'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'split_counts': {key: len(value) for key, value in splits.items()},
        'manifest_sha256': hashlib.sha256(args.split_manifest.read_bytes()).hexdigest(),
        'data_sha256': {name: hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest() for name in ('train.json', 'dev.json')},
        'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
        'protocol': 'fixed TF-IDF manifest; select checkpoint by internal validation macro-F1 at threshold 0.5; tune final threshold on validation only; evaluate official dev once at end',
    }
    write_json(output / 'run_config.json', run_config)
    training_args = TrainingArguments(
        output_dir=str(output / 'checkpoints'),
        num_train_epochs=args.epochs, max_steps=2 if args.smoke_test else -1,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate, weight_decay=0.01, warmup_ratio=0.1,
        fp16=True, optim='adamw_torch',
        eval_strategy='no' if args.smoke_test else 'epoch',
        save_strategy='no' if args.smoke_test else 'epoch',
        save_total_limit=2, load_best_model_at_end=not args.smoke_test,
        metric_for_best_model='macro_f1', greater_is_better=True,
        logging_steps=100, logging_first_step=True, disable_tqdm=True,
        report_to='none', seed=args.seed, data_seed=args.seed,
        remove_unused_columns=not args.interaction_head, dataloader_num_workers=0, dataloader_pin_memory=True,
    )
    trainer = trainer_class(
        model=model, args=training_args, train_dataset=train_dataset,
        eval_dataset=validation_dataset, processing_class=tokenizer,
        data_collator=collator, **trainer_options,
        compute_metrics=lambda result: metric_summary(result.label_ids, np.argmax(result.predictions, axis=1)),
        callbacks=[Progress(output)],
    )
    result = trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    trainer.save_state()
    write_json(output / 'training_metrics.json', result.metrics)
    if args.smoke_test:
        smoke_metrics = trainer.evaluate()
        if not np.isfinite(smoke_metrics['eval_loss']):
            raise RuntimeError('Non-finite smoke test loss')
        write_json(output / 'smoke_metrics.json', smoke_metrics)
        print('SMOKE TEST PASSED; no final-test evaluation and no smoke model saved.', flush=True)
        return
    best_dir = output / 'best_model'
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(best_dir)
    validation_scores = probabilities(trainer.predict(validation_dataset).predictions)
    threshold, curve = choose_threshold(np.array([row['label'] for row in splits['validation']]), validation_scores)
    write_csv(output / 'threshold_search.csv', curve)
    write_json(best_dir / 'decision_threshold.json', {'threshold': threshold, 'selected_on': 'internal_validation', 'criterion': 'macro_f1', 'max_length': args.max_length})
    export_predictions(output / 'validation_predictions.csv', splits['validation'], validation_scores, threshold)
    # Only now encode and evaluate the held-out official dev data.
    final_dataset = encoded_dataset(splits['local_test'], tokenizer, args.max_length)
    final_scores = probabilities(trainer.predict(final_dataset).predictions)
    rows = export_predictions(output / 'dev_predictions.csv', splits['local_test'], final_scores, threshold)
    write_csv(output / 'dev_errors.csv', [row for row in rows if row['true_label'] != row['pred_label']], list(rows[0]))
    results = {
        'threshold': threshold, 'best_checkpoint': trainer.state.best_model_checkpoint,
        'best_validation_macro_f1_at_0_5': trainer.state.best_metric,
        'validation': evaluate(splits['validation'], validation_scores, threshold),
        'local_test_official_dev': evaluate(splits['local_test'], final_scores, threshold),
        'local_test_at_0_5': evaluate(splits['local_test'], final_scores, 0.5),
    }
    write_json(output / 'metrics.json', results)
    baseline_file = args.split_manifest.parent / 'metrics.json'
    comparison = []
    if baseline_file.exists():
        baseline = json.loads(baseline_file.read_text(encoding='utf-8'))
        comparison.append({'model': 'TF-IDF + cosine', **{key: baseline['local_test_official_dev'][key] for key in ('accuracy', 'precision_match', 'recall_match', 'f1_match', 'macro_f1')}})
    comparison.append({'model': 'BERT fine-tuned', **{key: results['local_test_official_dev'][key] for key in ('accuracy', 'precision_match', 'recall_match', 'f1_match', 'macro_f1')}})
    write_csv(output / 'comparison.csv', comparison)
    source_test = args.data_dir / 'test.json'
    if source_test.exists():
        test_rows = load_records(source_test, require_labels=False)
        test_dataset = encoded_dataset(test_rows, tokenizer, args.max_length).remove_columns('labels')
        test_scores = probabilities(trainer.predict(test_dataset).predictions)
        export_predictions(output / 'test_predictions.csv', test_rows, test_scores, threshold)
        with (output / 'test_predictions.jsonl').open('w', encoding='utf-8') as stream:
            for row, score in zip(test_rows, test_scores):
                stream.write(json.dumps({'id': row['id'], 'label': str(int(score >= threshold))}, ensure_ascii=False) + '\n')
    report = {
        'status': 'complete', 'model_directory': str(best_dir), 'threshold': threshold,
        'best_checkpoint': trainer.state.best_model_checkpoint, 'comparison': comparison,
    }
    write_json(output / 'completed.json', report)
    (output / 'report.txt').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('TRAINING COMPLETE ' + json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
