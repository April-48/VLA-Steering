"""RoboMimic state environment with explicit seeding, action counts and success."""
from pathlib import Path
import json
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import imageio.v2 as imageio
from runtime import ROOT, DSRL


class ChunkEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 20}

    def __init__(self, task, video_dir=None, video_limit=0):
        import multiprocessing
        import signal
        if multiprocessing.current_process().name != 'MainProcess':
            signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        import robomimic.utils.env_utils as EnvUtils
        import robomimic.utils.obs_utils as ObsUtils
        self.keys = ['robot0_eef_pos','robot0_eef_quat','robot0_gripper_qpos','object']
        ObsUtils.initialize_obs_modality_mapping_from_dict({'low_dim': self.keys})
        meta = json.loads((DSRL / f'dppo/cfg/robomimic/env_meta/{task}.json').read_text())
        meta['env_kwargs']['reward_shaping'] = False
        self.sim = EnvUtils.create_env_from_metadata(meta, render=False,
                         render_offscreen=bool(video_dir), use_image_obs=False)
        self.sim.env.hard_reset = False
        self.norm = dict(np.load(ROOT / f'assets/{task}/normalization.npz'))
        self.horizon = 400 if task == 'square' else 300
        self.obs_dim = 19 if task == 'lift' else 23
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.obs_dim,), np.float32)
        self.action_space = spaces.Box(-1, 1, (28,), np.float32)
        self.video_dir = Path(video_dir) if video_dir else None
        if self.video_dir:
            self.video_dir.mkdir(parents=True, exist_ok=True)
        self.video_limit, self.episode_index, self.writer = video_limit, -1, None
        self.render_mode = 'rgb_array' if video_dir else None

    def observation(self, obs):
        value = np.concatenate([obs[key] for key in self.keys])
        value = 2*(value-self.norm['obs_min'])/(self.norm['obs_max']-self.norm['obs_min']+1e-6)-1
        assert value.shape == (self.obs_dim,) and np.isfinite(value).all()
        return value.astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)
        if self.writer:
            self.writer.close()
            self.writer = None
        self.count, self.success, self.legacy_success = 0, False, False
        self.episode_index += 1
        obs = self.sim.reset()
        if self.video_dir and self.episode_index < self.video_limit:
            self.video_path = self.video_dir / f'episode_{self.episode_index:04d}.mp4'
            self.writer = imageio.get_writer(str(self.video_path), fps=20)
            self.writer.append_data(self.render())
        return self.observation(obs), {}

    def step(self, action):
        actions = np.asarray(action, dtype=np.float32).reshape(4,7)
        if not np.isfinite(actions).all():
            raise FloatingPointError('Nonfinite physical actions')
        actions = np.clip(actions, -1, 1)
        raw = (actions+1)/2*(self.norm['action_max']-self.norm['action_min'])+self.norm['action_min']
        reward, executed = 0., 0
        for act in raw:
            obs, r, _, info = self.sim.step(act)
            self.count += 1
            executed += 1
            reward += float(r)-1.0
            self.success |= bool(self.sim.is_success()['task'])
            if self.writer:
                self.writer.append_data(self.render())
            if self.count >= self.horizon:
                break
        self.legacy_success |= reward > -1.0
        done = self.count >= self.horizon
        info.update(low_level_steps=executed, is_success=self.success,
                    legacy_success=self.legacy_success)
        if done and self.writer:
            self.writer.close()
            self.writer = None
            labeled = self.video_path.with_name(self.video_path.stem+
                       f'_success_{self.legacy_success}_simulator_{self.success}.mp4')
            self.video_path.replace(labeled)
        # Match the public DSRL fixed-horizon terminal treatment, explicitly recorded.
        return self.observation(obs), reward, done, False, info

    def render(self):
        return self.sim.render(mode='rgb_array', height=256, width=256, camera_name='agentview')

    def evaluation_window(self, path, video_limit=1):
        self.video_dir = Path(path)
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.video_limit = video_limit
        self.episode_index = -1

    def close(self):
        if self.writer:
            self.writer.close()
            self.writer = None
        self.sim.env.close()


from stable_baselines3.common.vec_env import VecEnvWrapper
import torch
from pss import reconstruct, select_basis


class SteeringEnv(VecEnvWrapper):
    def __init__(self, venv, decoder, method, basis=None, bound=1.5, seed=1, pss_dim=8):
        if method not in ('full', 'pss'):
            raise ValueError(f'Unknown steering method: {method}')
        if not np.isfinite(bound) or bound <= 0:
            raise ValueError('Control bound must be positive and finite')
        self.decoder, self.method = decoder, method
        self.device = decoder.device
        self.basis = None
        if method == 'pss':
            if basis is None or basis.shape != (28, 28):
                raise ValueError('RoboMimic PSS requires a full (28, 28) basis')
            self.basis = select_basis(basis).to(device=self.device, dtype=torch.float32)
            if not isinstance(pss_dim, int) or not 1 <= pss_dim <= len(basis):
                raise ValueError('pss_dim must be an integer between 1 and 28')
        dim = pss_dim if method == 'pss' else 28
        self.control_dim = dim
        super().__init__(venv, action_space=spaces.Box(-bound, bound, (dim,), np.float32))
        self.rng = torch.Generator(device=self.device).manual_seed(seed)
        self.obs = None

    def reset(self):
        self.obs = self.venv.reset()
        return self.obs

    @torch.no_grad()
    def step_async(self, actions):
        if self.obs is None:
            raise RuntimeError('Reset the steering environment before stepping')
        control = torch.as_tensor(actions, device=self.device, dtype=torch.float32)
        if control.shape != (self.num_envs, self.control_dim) or not torch.isfinite(control).all():
            raise ValueError('Steering actions must be finite with shape (num_envs, control_dim)')
        if self.method == 'pss':
            eps = torch.randn((len(control), len(self.basis) - self.control_dim),
                              generator=self.rng, device=self.device)
            noise = reconstruct(control, self.basis, eps)
        else:
            noise = control
        physical = self.decoder(self.obs, noise).cpu().numpy().reshape(-1,28)
        self.venv.step_async(physical)

    def step_wait(self):
        self.obs, rewards, dones, infos = self.venv.step_wait()
        return self.obs, rewards, dones, infos
