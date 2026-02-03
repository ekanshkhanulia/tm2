import os
import argparse
import collections
import itertools
from typing import List, Tuple, Dict

import numpy as np

from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    TrainingArguments,
    Trainer,
)

from seqeval.metrics import (
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)

from sklearn.metrics import precision_recall_fscore_support



# Task 1

def read_iob(path: str) -> Tuple[List[List[str]], List[List[str]]]:
    
    sentences_words: List[List[str]] = []  # [[tokens of sentence 1],[tokens of sentence 2],[],[]]
    sentences_labels: List[List[str]] = [] # [[labels of sentence 1],[labels of sentence 2],[],[]]

    words: List[str] = []
    labels: List[str] = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            # Sentence boundary (blank line)means previous sentence end
            if not line:
                if words: #append previous sentence tokens and labels
                    sentences_words.append(words)
                    sentences_labels.append(labels)
                    words, labels = [], [] # reset for next
                continue

            parts = line.split() #split based on space
            if len(parts) < 2:
                # Malformed line -> skip
                continue

            token = parts[0]
            tag = parts[-1]  # last column is the BIO label

            words.append(token)
            labels.append(tag)

    # Last sentence if file doesn't end with a blank line
    if words:
        sentences_words.append(words)
        sentences_labels.append(labels)

    return sentences_words, sentences_labels



def build_label_list(all_labels: List[List[str]]) -> List[str]: #all_labels=[["B-loc","I-loc","O"],[],[]]
    
    uniq = set(itertools.chain.from_iterable(all_labels)) #unique flat chain of labels

    if "O" not in uniq:
        uniq.add("O")

    # All labels except 'O'
    labels_no_o = [lab for lab in uniq if lab != "O"] #removes "o" form uniq
    b_labels = sorted([lab for lab in labels_no_o if lab.startswith("B-")])
    i_labels = sorted([lab for lab in labels_no_o if lab.startswith("I-")])

    label_list = ["O"] + b_labels + i_labels
    return label_list


def get_entity_types(label_list: List[str]) -> List[str]:
    """
    Extract entity types from BIO labels (e.g., B-LOC, I-ART -> ['ART', 'LOC']).
    """
    ents = {lab[2:] for lab in label_list if lab.startswith(("B-", "I-"))}
    return sorted(ents)


def label_distribution(labels: List[List[str]]) -> Dict[str, int]:
    """
    Count each BIO label occurrence in the dataset (token-level).
    """
    counter = collections.Counter(itertools.chain.from_iterable(labels))
    return dict(sorted(counter.items(), key=lambda x: (-x[1], x[0])))


def entity_type_distribution(labels: List[List[str]]) -> Dict[str, int]: #labels=[["B-loc","i-loc"],[],[],[]]
    """
    Count entity types by tokens like loc from b-loc (ignoring 'O').
    """
    counter = collections.Counter()
    for sent in labels:
        for lab in sent:
            if lab.startswith(("B-", "I-")):
                counter[lab[2:]] += 1
    return dict(sorted(counter.items(), key=lambda x: (-x[1], x[0])))



# TOKENIZATION + LABEL ALIGNMENT 

def tokenize_and_align_labels(
    tokenizer,
    words_batch: List[List[str]],
    labels_batch: List[List[str]],
    label2id: Dict[str, int],): #label2id is mapping like "O":o,"B-per":1
    """
    Tokenize a batch of pre-tokenized sentences and align BIO labels.
    """
    encodings = tokenizer(
        words_batch,
        is_split_into_words=True,
        truncation=True,
        padding=False,
    )

    aligned_labels_batch = []

    for i in range(len(words_batch)):
        word_ids = encodings.word_ids(batch_index=i)
        example_labels = labels_batch[i]
        prev_word_id = None
        label_ids = []

        for wid in word_ids:
            if wid is None:
                # Special token
                label_ids.append(-100)
            elif wid != prev_word_id:
                # First subtoken of this word -> real label
                label_ids.append(label2id[example_labels[wid]])
            else:
                # Continuation subtoken -> ignore in loss
                label_ids.append(-100)

            prev_word_id = wid

        aligned_labels_batch.append(label_ids)

    encodings["labels"] = aligned_labels_batch
    return encodings #labels:[[-100,0,-100,1,-100]]




def _flatten(seqs: List[List[str]]) -> List[str]:
    return list(itertools.chain.from_iterable(seqs))


def save_table(rows, headers, path: str):
    """Save"""
    os.makedirs(os.path.dirname(path), exist_ok=True)

    colw = [
        max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(h.ljust(colw[i]) for i, h in enumerate(headers)) + "\n")
        for r in rows:
            f.write("\t".join(str(r[i]).ljust(colw[i]) for i in range(len(headers))) + "\n")


def decode_predictions(
    pred_logits: np.ndarray,
    labels: np.ndarray,
    id2label: Dict[int, str],
):
    
    
    preds = np.argmax(pred_logits, axis=2)

    true_out = []
    pred_out = []

    for p_seq, l_seq in zip(preds, labels):
        true_labels = []
        pred_labels = []
        for p_id, l_id in zip(p_seq, l_seq):
            if l_id == -100:
                # ignore subtokens & special tokens
                continue
            true_labels.append(id2label[int(l_id)])
            pred_labels.append(id2label[int(p_id)])
        true_out.append(true_labels)
        pred_out.append(pred_labels)

    return true_out, pred_out


def token_label_tables(
    y_true: List[List[str]],
    y_pred: List[List[str]],
    entity_types: List[str],
):
    """
    Task 3 Token-level 
    """
    label_order = [f"{p}{et}" for p in ("B-", "I-") for et in entity_types]

    y_true_flat = _flatten(y_true)
    y_pred_flat = _flatten(y_pred)

    p, r, f1, _ = precision_recall_fscore_support(
        y_true_flat,
        y_pred_flat,
        labels=label_order,
        average=None,
        zero_division=0,
    )

    rows = []
    idx = 0
    for prefix in ["B-", "I-"]:
        for et in entity_types:
            rows.append(
                [
                    prefix.rstrip("-"),
                    et,
                    round(100 * p[idx], 2),
                    round(100 * r[idx], 2),
                    round(100 * f1[idx], 2),
                ]
            )
            idx += 1

    headers = ["Tag", "EntityType", "Precision%", "Recall%", "F1%"]
    return headers, rows


def entity_span_tables(
    y_true: List[List[str]],
    y_pred: List[List[str]],
    entity_types: List[str],
):
    """
    Task 4 – Entity-level
    """
    report = classification_report(
        y_true, y_pred, output_dict=True, zero_division=0
    )

    rows = []
    for et in entity_types:
        if et in report:
            p = round(100 * report[et]["precision"], 2)
            r = round(100 * report[et]["recall"], 2)
            f1 = round(100 * report[et]["f1-score"], 2)
        else:
            p = r = f1 = 0.0
        rows.append([et, p, r, f1])

    headers = ["EntityType", "Precision%", "Recall%", "F1%"]
    return headers, rows, report


def macro_micro_from_report(report_dict, entity_types: List[str]):
    """
    Task 5 Macro- and Micro-average F1 
    """
    f1s = []
    for et in entity_types:
        if et in report_dict and report_dict[et]["support"] > 0:
            f1s.append(report_dict[et]["f1-score"])
        else:
            f1s.append(0.0)

    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    if "micro avg" in report_dict:
        micro_f1 = report_dict["micro avg"]["f1-score"]
    else:
        micro_f1 = 0.0

    return macro_f1, micro_f1



# MAIN

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default=".", type=str)
    parser.add_argument("--train_file", default="train.txt", type=str)
    parser.add_argument("--val_file", default="val.txt", type=str)
    parser.add_argument("--test_file", default="test.txt", type=str)
    parser.add_argument("--model_name", default="bert-base-cased", type=str)
    parser.add_argument("--outdir", default="ner_output", type=str)
    parser.add_argument("--results_dir", default="results", type=str)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--batch_size", default=16, type=int)

    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    
    #  load IOB data and convert 
    train_path = os.path.join(args.data_dir, args.train_file)
    val_path = os.path.join(args.data_dir, args.val_file)
    test_path = os.path.join(args.data_dir, args.test_file)

    tr_words, tr_labels = read_iob(train_path)
    va_words, va_labels = read_iob(val_path)
    te_words, te_labels = read_iob(test_path)

    print("Loaded datasets:")
    print(f"  Train: {len(tr_words)} sentences, {sum(len(s) for s in tr_words)} tokens")
    print(f"  Val:   {len(va_words)} sentences, {sum(len(s) for s in va_words)} tokens")
    print(f"  Test:  {len(te_words)} sentences, {sum(len(s) for s in te_words)} tokens\n")

    # Dataset stats (useful for report)
    all_labels = tr_labels + va_labels + te_labels
    tok_dist = label_distribution(all_labels)
    ent_dist = entity_type_distribution(all_labels)
    print("Label distribution (token-level):", tok_dist)
    print("Entity-type distribution (token-level):", ent_dist)
    print()

    # Build label mappings 
    label_list = build_label_list(all_labels)
    entity_types = get_entity_types(label_list)
    id2label = {i: lab for i, lab in enumerate(label_list)}
    label2id = {lab: i for i, lab in id2label.items()}

    print("Label list / ID mapping:")
    for i, lab in id2label.items():
        print(f"  {i}: {lab}")
    print("\nEntity types:", entity_types)
    print()

    # Create raw HF data
    def to_dataset(words, labels):
        return Dataset.from_dict({"tokens": words, "ner_tags": labels})

    raw = DatasetDict(
        {
            "train": to_dataset(tr_words, tr_labels),
            "validation": to_dataset(va_words, va_labels),
            "test": to_dataset(te_words, te_labels),
        }
    )

    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if not getattr(tokenizer, "is_fast", False):
        print("WARNING: tokenizer is not a fast tokenizer. "
              "word_ids() may be slower or unavailable.")

    # Tokenize + align labels (Task 1 )
    def preprocess(batch):
        return tokenize_and_align_labels(
            tokenizer,
            batch["tokens"],
            batch["ner_tags"],
            label2id,
        )

    tokenized = raw.map(
        preprocess,
        batched=True,
        remove_columns=["tokens", "ner_tags"],
    )

    
    # Task 2 – define model, TrainingArguments, Trainer, fine-tune
    
    config = AutoConfig.from_pretrained(
        args.model_name,
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label2id,
    )

    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        config=config,
    )

    data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)


    try:
        training_args = TrainingArguments(
            output_dir=args.outdir,
            learning_rate=2e-5,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.epochs,
            weight_decay=0.01,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            seed=args.seed,
            logging_steps=50,
            report_to=[], 
        )
    except TypeError:
        
        training_args = TrainingArguments(
            output_dir=args.outdir,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.epochs,
            seed=args.seed,
        )

    
    def trainer_metrics(eval_pred):
        logits, labels = eval_pred
        y_true, y_pred = decode_predictions(logits, labels, id2label)
        return {
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=trainer_metrics,
    )

    print("\nTRAINING (Task 2)")
    trainer.train()

    print("\nEVALUATION ON TEST SET (Task 2) ")
    test_out = trainer.predict(tokenized["test"])
    y_true, y_pred = decode_predictions(
        test_out.predictions,
        test_out.label_ids,
        id2label,
    )

    
    #  Token-level BIO metrics per label
    
    headers_tok, rows_tok = token_label_tables(y_true, y_pred, entity_types)
    print("\nToken-level metrics per BIO label :")
    print("\t".join(headers_tok))
    for r in rows_tok:
        print("\t".join(map(str, r)))

    save_table(
        rows_tok,
        headers_tok,
        os.path.join(args.results_dir, "token_level_BI_per_entity.tsv"),
    )

    
    # Full-entity  per entity type
    
    headers_ent, rows_ent, report = entity_span_tables(y_true, y_pred, entity_types)
    print("\nFull-entity metrics per entity type:")
    print("\t".join(headers_ent))
    for r in rows_ent:
        print("\t".join(map(str, r)))

    save_table(
        rows_ent,
        headers_ent,
        os.path.join(args.results_dir, "entity_span_per_entity.tsv"),
    )

    
    #  Macro & Micro F1 over entities
    
    macro_f1, micro_f1 = macro_micro_from_report(report, entity_types)
    print(f"\nMacro-F1 over entity types (Task 5): {macro_f1:.4f}")
    print(f"Micro-F1 over entity types (Task 5): {micro_f1:.4f}")

    save_table(
        [[round(100 * macro_f1, 2), round(100 * micro_f1, 2)]],
        ["MacroF1%", "MicroF1%"],
        os.path.join(args.results_dir, "macro_micro.tsv"),
    )

    
    import json
    with open(os.path.join(args.results_dir, "label_distribution.json"), "w") as f:
        json.dump(tok_dist, f, indent=2)
    with open(os.path.join(args.results_dir, "entity_token_counts.json"), "w") as f:
        json.dump(ent_dist, f, indent=2)

    print(f"\n saved in '{args.results_dir}/'")
    


if __name__ == "__main__":
    main()