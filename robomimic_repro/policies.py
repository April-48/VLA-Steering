"""Frozen DDIM from DSRL and independently implemented conditional flow matching."""
from runtime import ROOT, config, protocol
import hydra
import torch


class Generator:
    def __init__(self, task, family, device='cuda:0'):
        self.task, self.family, self.device = task, family, device
        cfg = config(task, device)
        if family == 'diffusion':
            self.checkpoint = ROOT / f'assets/{task}/diffusion.pt'
            self.model = hydra.utils.instantiate(cfg.model).eval()
        elif family == 'flow':
            epoch = protocol()['flow_checkpoint_epochs'][task]
            self.checkpoint = ROOT / f'assets/{task}/flow_epoch{epoch}.pt'
            saved = torch.load(self.checkpoint, map_location=device, weights_only=True)
            assert saved['task'] == task and saved['epoch'] == epoch
            self.model = hydra.utils.instantiate(cfg.model.network).to(device).eval()
            self.model.load_state_dict(saved['ema'], strict=True)
        else:
            raise ValueError(family)
        self.model.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, states, noise):
        states = torch.as_tensor(states, device=self.device, dtype=torch.float32)
        noise = torch.as_tensor(noise, device=self.device, dtype=torch.float32).reshape(-1, 4, 7)
        if self.family == 'diffusion':
            actions = self.model(cond={'state': states, 'noise_action': noise}, deterministic=True).trajectories
        else:
            actions = noise.clone()
            for i in range(8):
                time = torch.full((len(states),), i/8, device=self.device)
                actions = actions + self.model(actions, time, cond={'state': states})/8
        if not torch.isfinite(actions).all():
            raise FloatingPointError('Frozen generator returned nonfinite actions')
        return actions.clamp(-1, 1)
