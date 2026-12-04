"""Local-only access to recorded evaluation results and session traces."""
import json
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

LABEL = re.compile(r"[A-Za-z0-9_-]{1,100}\Z")
SESSION = re.compile(r"[0-9a-f]{32}\Z")


def proof_router(results_dir: Path, trace_dir: Path, public_demo: bool) -> APIRouter:
    router = APIRouter()
    results_dir = results_dir.resolve()
    trace_dir = trace_dir.resolve()

    def local_only(request: Request):
        if public_demo or not request.client or request.client.host not in {"127.0.0.1", "::1", "localhost"}:
            raise HTTPException(status_code=404)

    def safe_file(base: Path, path: Path) -> Path:
        path = path.resolve()
        if not path.is_relative_to(base) or not path.is_file():
            raise HTTPException(status_code=404)
        return path

    @router.get('/proof')
    def page(request: Request):
        local_only(request)
        return FileResponse(Path(__file__).resolve().parent.parent / 'client' / 'proof.html')

    @router.get('/api/proof/runs')
    def runs(request: Request):
        local_only(request)
        runs = []
        if results_dir.is_dir():
            for path in sorted(results_dir.glob('*/results.json'), reverse=True):
                if not LABEL.fullmatch(path.parent.name):
                    continue
                try:
                    data = json.loads(safe_file(results_dir, path).read_text(encoding='utf-8'))
                except (OSError, ValueError, HTTPException):
                    continue
                runs.append({'label': path.parent.name, 'profile': data.get('profile'),
                             'started_at': data.get('started_at'), 'git_sha': data.get('git_sha'),
                             'calls': len(data.get('scenarios', []))})
        sessions = []
        if trace_dir.is_dir():
            for path in sorted(trace_dir.glob('*.jsonl'), reverse=True):
                if SESSION.fullmatch(path.stem) and path.resolve().is_relative_to(trace_dir):
                    sessions.append(path.stem)
        return {'runs': runs, 'sessions': sessions}

    @router.get('/api/proof/runs/{label}')
    def run(request: Request, label: str):
        local_only(request)
        if not LABEL.fullmatch(label):
            raise HTTPException(status_code=404)
        path = safe_file(results_dir, results_dir / label / 'results.json')
        return json.loads(path.read_text(encoding='utf-8'))

    @router.get('/api/proof/sessions/{session_id}')
    def session(request: Request, session_id: str):
        local_only(request)
        if not SESSION.fullmatch(session_id):
            raise HTTPException(status_code=404)
        path = safe_file(trace_dir, trace_dir / f'{session_id}.jsonl')
        with path.open(encoding='utf-8') as f:
            return [json.loads(line) for line in f if line.strip()]

    return router
