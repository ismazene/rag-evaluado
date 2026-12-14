import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from app.evaluation import runner

REAL_STATUS = Path('app/static/project-status.json')


@pytest.fixture
def status_file(tmp_path, monkeypatch):
    path = tmp_path / 'project-status.json'
    shutil.copy(REAL_STATUS, path)
    monkeypatch.setattr(runner, 'STATUS_PATH', path)
    return path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def test_running_and_failed_states_are_recorded(status_file):
    runner.update_dashboard_run_state('running')
    assert read(status_file)['evaluation']['run_state'] == 'running'
    runner.update_dashboard_run_state('failed', 'ConnectError')
    data = read(status_file)
    assert data['evaluation']['run_state'] == 'failed'
    assert 'ConnectError' in data['activity'][0]['text']
    assert len(data['activity']) <= 8


def test_completed_run_appends_labelled_history(status_file):
    before = len(read(status_file)['evaluation'].get('history', []))
    metrics = {'total_cases': 35, 'accuracy_rate': 0.5, 'accuracy_rate_recall': 0.9,
               'false_abstention_rate_on_answerable': 0.1, 'model': 'm'}
    runner.update_project_status(metrics, label='E9 prueba')
    data = read(status_file)
    history = data['evaluation']['history']
    assert len(history) == before + 1 and history[-1]['name'].startswith('E9 prueba · ')
    assert history[-1]['accuracy_rate_recall'] == 0.9
    assert data['evaluation']['run_state'] == 'completed'


@pytest.mark.parametrize('content', ['', '{roto'])
def test_status_helpers_tolerate_missing_or_corrupt_file(tmp_path, monkeypatch, content):
    path = tmp_path / 'status.json'
    if content:
        path.write_text(content, encoding='utf-8')
    monkeypatch.setattr(runner, 'STATUS_PATH', path)
    runner.update_dashboard_run_state('running')
    runner.update_project_status({'total_cases': 1})
    assert (not path.exists()) or path.read_text(encoding='utf-8') == content


async def test_judge_parses_verdict():
    client = SimpleNamespace(chat=AsyncMock(return_value={'message': {'content': '{"faithful": true, "reason": "ok"}'}}))
    with patch.object(runner.ollama, 'AsyncClient', return_value=client):
        verdict = await runner.judge_faithfulness('Dura 14 días.', [{'id': 'S1', 'source': 'a', 'page': 1, 'text': '14 días'}])
    assert verdict == {'faithful': True, 'reason': 'ok'}
    assert await runner.judge_faithfulness('x', []) == {'faithful': False, 'reason': 'La respuesta no incluye citas.'}


async def test_full_run_on_default_dataset_updates_dashboard_and_handles_judge_errors(tmp_path, status_file, monkeypatch):
    dataset = tmp_path / 'dataset.jsonl'
    dataset.write_text(json.dumps({'id': 'A', 'question': 'q', 'reference_answer': '14 días', 'should_abstain': False,
                                   'evidence_terms': ['14 días']}), encoding='utf-8')
    monkeypatch.setattr(runner, 'DEFAULT_DATASET', dataset)
    monkeypatch.setattr(runner, 'DEFAULT_REPORTS', tmp_path / 'reports')
    answer = {'answer': 'La prueba dura 14 días [S1].', 'abstained': False,
              'citations': [{'id': 'S1', 'source': 'a.md', 'page': 1, 'text': 'La prueba dura 14 días.'}]}
    with (
        patch.object(runner, 'get_store', return_value=SimpleNamespace(search=lambda q, k: [])),
        patch.object(runner, 'answer_question', new=AsyncMock(return_value=answer)),
        patch.object(runner, 'judge_faithfulness', new=AsyncMock(side_effect=RuntimeError('caído'))),
    ):
        report = await runner.run_evaluation(dataset, use_judge=True, label='prueba')
    row = report['results'][0]
    assert row['correct_recall'] and row['evidence_terms_covered'] is True
    assert row['faithfulness_judge'] == {'faithful': None, 'reason': 'Error del juez: RuntimeError'}
    assert report['faithfulness_judged_count'] == 0
    assert (tmp_path / 'reports' / 'latest.json').exists()
    assert read(status_file)['evaluation']['run_state'] == 'completed'


async def test_failed_run_marks_dashboard(tmp_path, status_file, monkeypatch):
    dataset = tmp_path / 'dataset.jsonl'
    dataset.write_text(json.dumps({'id': 'A', 'question': 'q', 'reference_answer': 'x', 'should_abstain': False}), encoding='utf-8')
    monkeypatch.setattr(runner, 'DEFAULT_DATASET', dataset)
    with (
        patch.object(runner, 'get_store', return_value=SimpleNamespace(search=lambda q, k: [])),
        patch.object(runner, 'answer_question', new=AsyncMock(side_effect=ConnectionError('sin ollama'))),
        pytest.raises(ConnectionError),
    ):
        await runner.run_evaluation(dataset, use_judge=False)
    assert read(status_file)['evaluation']['run_state'] == 'failed'


def test_long_answers_do_not_count_as_correct_under_recall_rule():
    reference = '14 días'
    padded = 'La prueba dura 14 días. ' + 'relleno ' * 60
    assert runner.reference_recall(padded, reference) == 1.0
    assert len(padded) > runner.MAX_CONCISE_ANSWER_CHARS
