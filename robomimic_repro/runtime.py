"""Paths and audited configuration shared by preparation, training and evaluation."""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get('WORK', Path(__file__).resolve().parent))
DSRL = ROOT / 'vendor/dsrl'
sys.path.insert(0, str(DSRL / 'dppo'))
sys.path.insert(0, str(DSRL))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def config(task, device='cuda:0'):
    from omegaconf import OmegaConf
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    cfg = OmegaConf.load(DSRL / f'cfg/robomimic/dsrl_{task}.yaml')
    cfg.device = device
    cfg.base_policy_path = str(ROOT / f'assets/{task}/diffusion.pt')
    cfg.normalization_path = str(ROOT / f'assets/{task}/normalization.npz')
    cfg.dppo_path = str(DSRL / 'dppo')
    cfg.algorithm = 'dsrl_sac'
    cfg.use_wandb = False
    cfg.model.final_action_clip_value = 1.0
    return cfg


def protocol():
    return json.loads(Path(os.environ.get('PSS_PROTOCOL_PATH', ROOT / 'protocol.json')).read_text())


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)
