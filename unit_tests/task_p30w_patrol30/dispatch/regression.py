"""Run unmodified worktree tests with this checkout's external interpreter in a sandbox."""
import os,shutil,subprocess,tempfile
from pathlib import Path
project=Path(__file__).resolve().parents[3]
venv=(Path.home() / 'Workspace/RoboDog/Tools/patrol_agent/.venv')
with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
    tmp=Path(folder)
    code=tmp/'Tools/patrol_agent'
    tests=tmp/'unit_tests/task_patrol_agent'
    for target in (code,tests):
        shutil.copytree(project/target.relative_to(tmp),target,ignore=shutil.ignore_patterns('.venv','__pycache__'))
    (code/'.venv').symlink_to(venv,target_is_directory=True)
    env=dict(os.environ,PYTHONPATH=str(code),LANGCHAIN_TRACING_V2='false',LANGSMITH_TRACING='false',PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([str(code/'.venv/bin/python'),'-B','-m','unittest','discover','-v','-s',str(tests)],cwd=tmp,env=env,check=True)
