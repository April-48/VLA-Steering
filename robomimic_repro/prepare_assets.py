"""Download only required public DSRL weights and DPPO MH datasets; record hashes."""
import hashlib
import json
import os
from pathlib import Path
import gdown
import numpy as np
from omegaconf import OmegaConf

ROOT = Path(os.environ.get('WORK', Path(__file__).resolve().parent))
DATA_FOLDERS = {'lift': '1lbXgMKBTAiFdJqPZqWXpwjEyrVW16MBu',
                'can': '1J1qSvsDEf40jnMZY9W0r6ww--E3MdmK3',
                'square': '1mVVNOJ6wt2EXoapF7PKkcqxbsB9gvK-B'}
COUNTS = {'lift': 31127, 'can': 62756, 'square': 80731}


def fetch(file_id, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.is_file():
        temp = str(destination) + '.partial'
        if not gdown.download(id=file_id, output=temp, quiet=False):
            raise RuntimeError(f'Download failed: {file_id}')
        Path(temp).replace(destination)
    return {'path': str(destination), 'google_drive_id': file_id,
            'sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
            'bytes': destination.stat().st_size}


if __name__ == '__main__':
    manifest = {}
    files = gdown.download_folder(id='1kzC49RRFOE7aTnJh_7OvJ1K5XaDmtuh1',
                                 skip_download=True, quiet=True)
    if not files:
        raise RuntimeError('Cannot list official DSRL checkpoint release')
    for task in DATA_FOLDERS:
        cfg = OmegaConf.load(ROOT / f'vendor/dsrl/cfg/robomimic/dsrl_{task}.yaml')
        suffix = cfg.base_policy_path.split('/dppo/log/')[-1]
        matches = [f for f in files if f.path.endswith(suffix)]
        if len(matches) != 1:
            raise RuntimeError(f'Expected one exact {task} checkpoint: {suffix}; found {matches}')
        weight = fetch(matches[0].id, ROOT / 'assets' / task / 'diffusion.pt')
        dataset_files = gdown.download_folder(id=DATA_FOLDERS[task], skip_download=True, quiet=True)
        records = {}
        for name in ('train.npz', 'normalization.npz'):
            matches = [f for f in dataset_files if Path(f.path).name == name]
            if len(matches) != 1:
                raise RuntimeError(f'Expected unique {task}/{name}')
            records[name] = fetch(matches[0].id, ROOT / 'assets' / task / name)
        data = np.load(records['train.npz']['path'])
        assert len(data['traj_lengths']) == 300
        assert int(data['traj_lengths'].sum()) == COUNTS[task]
        assert data['states'].shape == (COUNTS[task], 19 if task == 'lift' else 23)
        assert data['actions'].shape == (COUNTS[task], 7)
        assert np.isfinite(data['states']).all() and np.isfinite(data['actions']).all()
        manifest[task] = dict(diffusion=weight, data=records, transitions=COUNTS[task])
        (ROOT / 'results/assets.json').write_text(json.dumps(manifest, indent=2)+'\n')
        print(f'Validated {task}: 300 MH demos, {COUNTS[task]} transitions', flush=True)
