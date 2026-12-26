import os
import shutil
import subprocess
from pathlib import Path


def test_the_log_named_in_the_message_exists(tmp_path):
    script = Path(__file__).parents[1] / "scripts/run_pilot.sh"
    (tmp_path / "scripts").mkdir()
    shutil.copy(script, tmp_path / "scripts")
    for name, body in {".venv/bin/python": "echo stage output; exit 3", "bin/notify-send": "exit 0"}.items():
        stub = tmp_path / name
        stub.parent.mkdir(parents=True)
        stub.write_text(f"#!/bin/sh\n{body}\n")
        stub.chmod(0o755)
    path = f"{tmp_path / 'bin'}:{os.environ['PATH']}"
    run = subprocess.run(["sh", "scripts/run_pilot.sh"], cwd=tmp_path, env={**os.environ, "PATH": path},
                         capture_output=True, text=True, timeout=20, check=False)
    log = (tmp_path / "runs/pilot.log").read_text()
    assert run.returncode == 1
    assert "stage output" in log
    assert "Training stopped at stage 'start'. See runs/pilot.log" in log
    assert "runs/pilot.log" in run.stdout
