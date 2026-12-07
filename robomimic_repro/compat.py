"""Narrow robomimic 0.3 compatibility patch for robosuite's official MuJoCo binding.

robosuite 1.4.1 uses `mujoco`, but robomimic 0.3 imports the unused old binding
unconditionally solely to expose its exception class. No physics/reset code changes.
"""
import hashlib
import importlib.metadata as metadata
from pathlib import Path
from runtime import ROOT, atomic_json

assert metadata.version('robosuite')=='1.4.1'
assert metadata.version('robomimic')=='0.3.0'
assert metadata.version('mujoco')=='2.3.7'
path=Path(metadata.distribution('robomimic').locate_file('robomimic/envs/env_robosuite.py'))
source=path.read_text()
if 'import mujoco_py\n' in source:
    assert source.count('mujoco_py')==2
    original=ROOT/'results/robomimic_env_original.py'
    if not original.exists():original.write_text(source)
    modified=source.replace('import mujoco_py\n','import mujoco\n').replace(
        'return (mujoco_py.builder.MujocoException)','return (mujoco.FatalError,)')
    assert 'mujoco_py' not in modified
    path.write_text(modified)
    atomic_json(ROOT/'results/compatibility_patch.json',dict(path=str(path),
       original_sha256=hashlib.sha256(source.encode()).hexdigest(),
       patched_sha256=hashlib.sha256(modified.encode()).hexdigest(),
       reason='Unused legacy binding import and exception class only; robosuite already uses mujoco 2.3.7'))
else:
    assert 'import mujoco\n' in source and 'return (mujoco.FatalError,)' in source
print('robomimic compatibility patch verified')
