import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HOOK = ROOT / '.cursor' / 'hooks' / 'record_agent_edit.py'


def test_hook_records_paths_and_metadata(tmp_path):
    payload = {'event': 'afterFileEdit', 'toolName': 'Write',
               'files': [{'path': 'scripts/example.py'}],
               'path': 'docs/example.md'}
    log = tmp_path / 'agent_change_log.md'
    env = dict(__import__('os').environ, AGENT_CHANGE_LOG_PATH=str(log))
    proc = subprocess.run([sys.executable, str(HOOK)], input=json.dumps(payload),
                          text=True, cwd=tmp_path, env=env, capture_output=True)
    assert proc.returncode == 0
    text = log.read_text(encoding='utf-8')
    assert 'afterFileEdit' in text
    assert 'scripts/example.py' in text
    assert 'docs/example.md' in text


def test_hook_fail_open_on_invalid_input(tmp_path):
    proc = subprocess.run([sys.executable, str(HOOK)], input='{bad json',
                          text=True, cwd=ROOT, capture_output=True,
                          env=dict(__import__('os').environ,
                                   AGENT_CHANGE_LOG_PATH=str(tmp_path / 'audit.md')))
    assert proc.returncode == 0
