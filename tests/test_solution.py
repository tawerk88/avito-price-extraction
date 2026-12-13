import csv
import json
from pathlib import Path

import pytest

from solution import content_hash, evaluate, exact_metrics, read_csv, reproduce, validate, write_answer


def test_metric_from_task_statement():
    result = exact_metrics(['13 тысяч', 'NONE', '8.5к', 'шесть сотен', 'NONE'],
                           ['13 тысяч', '1 лям', '8к', 'NONE', 'NONE'])
    assert (result['P'], result['T'], result['C']) == (3, 3, 1)
    assert result['f1'] == pytest.approx(1 / 3)


def test_none_does_not_inflate_f1():
    assert exact_metrics(['NONE'] * 100 + ['10'], ['NONE'] * 101)['f1'] == 0.


def test_reproduction_and_string_ids(tmp_path):
    test = tmp_path / 'test.csv'
    with test.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['chat_id', 'vertical', 'payload'])
        writer.writeheader()
        writer.writerows([
            dict(chat_id='007', vertical='Services', payload=json.dumps([dict(side=False, text='За 12,5к заберу?')], ensure_ascii=False)),
            dict(chat_id='0008', vertical='Goods', payload='[]'),
        ])
    baseline = tmp_path / 'base.csv'
    original = [dict(chat_id='0008', target_price='1 000 руб'), dict(chat_id='007', target_price='NONE')]
    write_answer(original, baseline)
    manifest = tmp_path / 'overrides.json'
    edits = dict(baseline_content_sha256=content_hash(original), overrides=[dict(chat_id='007', expected_price='NONE', new_price='12,5к')])
    manifest.write_text(json.dumps(edits), encoding='utf-8')
    output = tmp_path / 'answer.csv'
    result = reproduce(test, baseline, manifest, output)
    assert result == [dict(chat_id='0008', target_price='1 000 руб'), dict(chat_id='007', target_price='12,5к')]
    assert read_csv(output)[1] == result
    assert '"12,5к"' in output.read_text(encoding='utf-8')
    edits['overrides'][0]['chat_id'] = '0008'
    manifest.write_text(json.dumps(edits), encoding='utf-8')
    with pytest.raises(ValueError, match='Services only'):
        reproduce(test, baseline, manifest, output)


def test_validate_rejects_missing_ids_and_empty_prices():
    test = [dict(chat_id='007')]
    with pytest.raises(ValueError):
        validate(test, ['chat_id', 'target_price'], [])
    with pytest.raises(ValueError):
        validate(test, ['chat_id', 'target_price'], [dict(chat_id='007', target_price='')])


def test_metrics_align_by_id(tmp_path):
    labels = tmp_path / 'val.csv'
    labels.write_text('chat_id,vertical,target\n007,Services,10\n008,Services,NONE\n', encoding='utf-8')
    predictions = tmp_path / 'pred.csv'
    predictions.write_text('chat_id,prediction\n008,NONE\n007,10\n', encoding='utf-8')
    result = evaluate(labels, predictions, vertical='Services')
    assert result['Services']['C'] == 1
    assert result['macro_f1'] == 1.


def test_duplicate_ids_rejected(tmp_path):
    path = tmp_path / 'bad.csv'
    path.write_text('chat_id,target_price\n007,NONE\n007,NONE\n', encoding='utf-8')
    with pytest.raises(ValueError, match='duplicate'):
        read_csv(path)


def test_public_artifacts_contain_no_conversations():
    root = Path(__file__).resolve().parents[1]
    allowed = {'baseline_predictions.csv': ['chat_id', 'target_price'],
               'services_validation_predictions.csv': ['chat_id', 'prediction']}
    for path in (root / 'artifacts').glob('*.csv'):
        columns, rows = read_csv(path)
        assert path.name in allowed and columns == allowed[path.name]
        assert all('payload' not in row and 'text' not in row for row in rows)
    for path in list((root / 'notebooks').glob('*.ipynb')) + list((root / 'experiments').glob('*.ipynb')):
        notebook = json.loads(path.read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                assert cell['outputs'] == []
                assert cell['execution_count'] is None


def test_historical_manifest_covers_nine_changes():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / 'configs/final_overrides.json').read_text(encoding='utf-8'))
    assert len(manifest['overrides']) == 9
    _, baseline = read_csv(root / 'artifacts/baseline_predictions.csv')
    assert len(baseline) == 3349
    assert content_hash(baseline) == manifest['baseline_content_sha256']
    by_id = {row['chat_id']: row for row in baseline}
    for edit in manifest['overrides']:
        assert by_id[edit['chat_id']]['target_price'] == edit['expected_price']
        by_id[edit['chat_id']]['target_price'] = edit['new_price']
    assert content_hash(list(by_id.values())) == manifest['final_content_sha256']
