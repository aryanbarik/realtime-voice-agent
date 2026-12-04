import json

from fastapi import FastAPI
from fastapi.testclient import TestClient

from server.proof import proof_router


def test_local_results_and_trace(tmp_path):
    results = tmp_path / 'results'
    traces = tmp_path / 'traces'
    (results / 'sample').mkdir(parents=True)
    traces.mkdir()
    result = {'profile': 'v3-hosted', 'scenarios': [{'scenario_id': 'simple-01', 'grade': {'success': True}}]}
    (results / 'sample' / 'results.json').write_text(json.dumps(result))
    session = 'a' * 32
    (traces / f'{session}.jsonl').write_text(json.dumps({'turn_id': 1, 'user_text': 'hello'}) + '\n')
    app = FastAPI()
    app.include_router(proof_router(results, traces, False))
    local = TestClient(app, client=('127.0.0.1', 1234))
    assert local.get('/api/proof/runs').json()['runs'][0]['label'] == 'sample'
    assert local.get('/api/proof/runs/sample').json() == result
    assert local.get(f'/api/proof/sessions/{session}').json()[0]['user_text'] == 'hello'
    assert local.get('/api/proof/runs/..%2Fsecret').status_code == 404
    remote = TestClient(app, client=('203.0.113.1', 1234))
    assert remote.get('/api/proof/runs').status_code == 404


def test_public_demo_never_exposes_recordings(tmp_path):
    app = FastAPI()
    app.include_router(proof_router(tmp_path, tmp_path, True))
    local = TestClient(app, client=('127.0.0.1', 1234))
    assert local.get('/proof').status_code == 404
    assert local.get('/api/proof/runs').status_code == 404
