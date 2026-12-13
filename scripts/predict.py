"""Run trained QA checkpoints on a new test set; no historical manual overrides."""
import argparse
import gc
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, DataCollatorWithPadding, TrainingArguments

from solution import read_csv, validate, write_answer
from src import qa_runtime as qa


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('answer_model.csv'))
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    if not args.cpu and not torch.cuda.is_available():
        raise RuntimeError('GPU is unavailable. Use --cpu explicitly for slow CPU inference.')
    _, test_rows = read_csv(args.data_dir / 'test.csv', required=('chat_id', 'vertical', 'payload'))
    frame = pd.DataFrame(test_rows)
    config = json.loads(args.models.read_text(encoding='utf-8'))
    missing = set(frame.vertical) - set(config)
    if missing:
        raise ValueError(f'Missing model configuration for {missing}')
    frame['target_price'] = 'NONE'
    for vertical in sorted(frame.vertical.unique()):
        record = config[vertical]
        try:
            threshold = float(record['threshold'])
        except (ValueError, KeyError) as error:
            raise ValueError(f'{vertical}: replace the example threshold with its saved numeric value') from error
        if np.isnan(threshold):
            raise ValueError('NaN threshold is not allowed')
        directory = Path(record['model_dir'])
        if not directory.is_absolute():
            directory = (args.models.parent / directory).resolve()
        if not (directory / 'config.json').is_file():
            raise FileNotFoundError(f'{vertical}: local trained checkpoint missing: {directory}')
        qa.tokenizer = AutoTokenizer.from_pretrained(directory, use_fast=True)
        if not qa.tokenizer.is_fast:
            raise ValueError('A fast tokenizer with offset_mapping is required')
        model, loading = AutoModelForQuestionAnswering.from_pretrained(directory, output_loading_info=True)
        if any('qa_outputs' in key for key in loading.get('missing_keys', [])):
            raise ValueError('The checkpoint has an untrained QA head')
        if model.config.pad_token_id != qa.tokenizer.pad_token_id:
            raise ValueError('Checkpoint/tokenizer padding mismatch; use the tokenizer from that training run')
        subset = frame.loc[frame.vertical.eq(vertical), ['chat_id', 'vertical', 'payload']].reset_index(drop=True)
        dataset, metadata, dialogues, _ = qa.prepare_dataset(subset, training=False)
        use_bf16 = not args.cpu and torch.cuda.is_bf16_supported()
        inference_args = TrainingArguments(
            output_dir=str(args.output.parent / 'runs/inference'),
            per_device_eval_batch_size=args.batch_size,
            use_cpu=args.cpu, fp16=not args.cpu and not use_bf16, bf16=use_bf16,
            label_names=['start_positions', 'end_positions'],
            report_to='none', dataloader_num_workers=0,
        )
        trainer = qa.OrderedQATrainer(
            model=model, args=inference_args, processing_class=qa.tokenizer,
            data_collator=DataCollatorWithPadding(qa.tokenizer, pad_to_multiple_of=8),
        )
        prediction = trainer.predict(dataset)
        prices, scores = qa.decode_predictions(*prediction.predictions, metadata, dialogues)
        accepted = np.where(np.isfinite(scores) & (scores > threshold), prices, 'NONE')
        mapping = dict(zip(subset.chat_id, accepted))
        mask = frame.vertical.eq(vertical)
        frame.loc[mask, 'target_price'] = frame.loc[mask, 'chat_id'].map(mapping)
        print(f'{vertical}: {len(subset)} dialogues, {int(np.sum(accepted != "NONE"))} prices')
        del trainer, model, prediction, dataset, metadata, dialogues
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    answer = frame[['chat_id', 'target_price']].to_dict('records')
    validate(test_rows, ['chat_id', 'target_price'], answer)
    write_answer(answer, args.output)
    print(f'Saved model predictions: {args.output}. Historical ID overrides were not applied.')


if __name__ == '__main__':
    main()
