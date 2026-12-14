"""Chinese sentence-pair head and optional DSI training objectives."""
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import BertModel, BertPreTrainedModel, DataCollatorWithPadding, Trainer
from transformers.modeling_outputs import SequenceClassifierOutput

from train_tfidf import cosine_scores


class DSIBertForMatching(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModel(config, add_pooling_layer=False)
        width = config.hidden_size
        self.head = nn.Sequential(
            nn.LayerNorm(5 * width), nn.Linear(5 * width, width), nn.GELU(),
            nn.Dropout(config.hidden_dropout_prob), nn.Linear(width, config.num_labels),
        )
        self.post_init()

    def forward(self, input_ids, attention_mask, token_type_ids, embedding_delta=None):
        if embedding_delta is None:
            embedded = {'input_ids': input_ids}
        else:
            embedded = {'inputs_embeds': self.get_input_embeddings()(input_ids) + embedding_delta[input_ids]}
        hidden = self.bert(attention_mask=attention_mask, token_type_ids=token_type_ids, **embedded).last_hidden_state
        real = attention_mask.bool() & (input_ids != self.config.dsi_cls_id) & (input_ids != self.config.dsi_sep_id)
        pooled = []
        for segment in (0, 1):
            mask = (real & (token_type_ids == segment)).unsqueeze(-1)
            pooled.append((hidden * mask).sum(1) / mask.sum(1).clamp_min(1))
        first, second = pooled
        features = torch.cat((hidden[:, 0], first, second, (first - second).abs(), first * second), dim=-1)
        return SequenceClassifierOutput(logits=self.head(features))


def training_dataset(dataset, rows, tokenizer, args):
    if args.debias_alpha or args.debias_beta:
        vectorizer = joblib.load(args.split_manifest.parent / 'model.joblib')['vectorizer']
        overlaps = np.concatenate([cosine_scores(vectorizer, rows[i:i + 2048]) for i in range(0, len(rows), 2048)])
        labels = np.asarray(dataset['labels'])
        weights = np.where(labels == 0, 1 + args.debias_alpha * overlaps, 1 + args.debias_beta * (1 - overlaps))
        dataset = dataset.add_column('sample_weight', weights.tolist())
    if args.swap_training:
        reverse = tokenizer([r['sentence2'] for r in rows], [r['sentence1'] for r in rows],
                            truncation=True, max_length=args.max_length)
        for name, values in reverse.items():
            dataset = dataset.add_column('reverse_' + name, values)
    return dataset


class PairCollator:
    def __init__(self, tokenizer):
        self.pad = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)

    def __call__(self, features):
        keys = features[0].keys()
        reverse = [key for key in keys if key.startswith('reverse_')]
        batch = self.pad([{k: v for k, v in item.items() if k not in reverse and k != 'sample_weight'} for item in features])
        if reverse:
            other = self.pad([{k.removeprefix('reverse_'): item[k] for k in reverse} for item in features])
            batch.update({'reverse_' + k: v for k, v in other.items()})
        if 'sample_weight' in keys:
            batch['sample_weight'] = torch.tensor([item['sample_weight'] for item in features], dtype=torch.float32)
        return batch


class DSITrainer(Trainer):
    def __init__(self, *args, kl_weight, fgm_eps, **kwargs):
        super().__init__(*args, **kwargs)
        self.kl_weight = kl_weight
        self.fgm_eps = fgm_eps
        self.label_names = ['labels']
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs['labels']
        weights = inputs.get('sample_weight')
        token_fields = ('input_ids', 'attention_mask', 'token_type_ids')
        forward = {key: inputs[key] for key in token_fields}
        reverse = {key: inputs['reverse_' + key] for key in token_fields} if 'reverse_input_ids' in inputs else None

        def objective(delta=None):
            extra = {} if delta is None else {'embedding_delta': delta}
            output = model(**forward, **extra)
            logits = output.logits.float()

            def ce(values):
                losses = F.cross_entropy(values, labels, reduction='none')
                return losses.mean() if weights is None else (losses * weights).sum() / weights.sum()

            loss = ce(logits)
            if reverse is not None:
                other = model(**reverse, **extra).logits.float()
                loss = (loss + ce(other)) * 0.5
                if self.kl_weight:
                    p, q = logits.log_softmax(-1), other.log_softmax(-1)
                    loss = loss + self.kl_weight * 0.5 * (
                        F.kl_div(p, q, reduction='batchmean', log_target=True)
                        + F.kl_div(q, p, reduction='batchmean', log_target=True)
                    )
            return loss, output

        loss, output = objective()
        if model.training and self.fgm_eps:
            embedding = self.accelerator.unwrap_model(model).get_input_embeddings().weight
            gradient, = torch.autograd.grad(loss, embedding, retain_graph=True)
            norm = torch.linalg.vector_norm(gradient.float())
            if torch.isfinite(norm) and norm > 0:
                perturbation = (gradient.detach() / norm * self.fgm_eps).to(embedding.dtype)
                adversarial_loss, _ = objective(perturbation)
                loss = (loss + adversarial_loss) * 0.5
        return (loss, output) if return_outputs else loss
