"""FFN coefficient interventions for the LLaMA backbone used by OpenVLA.

CTRL-STEER, arXiv:2606.00269, intervenes on selected coefficients BEFORE the
FFN value projection, rather than perturbing an arbitrary residual output.
`replace` implements coefficient assignment; `add` is the explicitly named
delta-coordinate extension used to combine this interface with PSS/LQR.
"""
from contextlib import contextmanager

import numpy as np
import torch


# Published height cluster from the mechanistic-steering paper cited by
# CTRL-STEER. These are NOT claimed to be CTRL-STEER's unpublished exact IDs.
UP_CLUSTER = [237682, 302720, 205792, 302565, 274043,
              229524, 246382, 263704, 246526, 285347]
CLUSTER_SOURCE = {
    'url': 'https://github.com/Physical-AI-Safety-Institute/mechanistic-steering-vlas/blob/main/openvla/libero_experiments/configs/interventions/dictionaries.yaml',
    'blob_sha': 'c22c639a8cb7be64c7260914a4fa199744d33727',
    'cluster': 'up_10',
    'limitation': 'Published seed cluster from the cited predecessor; audit on the actual suite checkpoint, not a reproduction of CTRL-STEER neuron selection',
}


def neuron_locations(model, indices):
    """Resolve layer-major flattened intermediate-FFN indices without guessing width."""
    layers = model.language_model.model.layers
    result, offset = {}, 0
    indices = [int(index) for index in indices]
    if len(set(indices)) != len(indices) or min(indices, default=-1) < 0:
        raise ValueError('Neuron indices must be unique and nonnegative')
    for layer_id, layer in enumerate(layers):
        width = layer.mlp.down_proj.in_features
        for slot, index in enumerate(indices):
            if offset <= index < offset+width:
                result[slot] = (layer_id, index-offset, layer.mlp.down_proj)
        offset += width
    if len(result) != len(indices):
        raise ValueError('Selected neurons do not fit the actual model architecture')
    return result


class FFNCoefficientIntervention:
    """Change selected FFN intermediate coefficients, leaving weights frozen.

    The basis has shape (selected_neurons, control_coordinates). Interventions
    are applied to all token positions at every forward invocation. This token
    convention is explicit because the paper does not publish its exact hooks.
    """
    def __init__(self, model, indices, basis=None):
        self.indices = list(indices)
        self.locations = neuron_locations(model, indices)
        self.basis = torch.eye(len(indices)) if basis is None else torch.as_tensor(basis).detach().clone()
        if self.basis.ndim != 2 or self.basis.shape[0] != len(indices) or self.basis.shape[1] == 0:
            raise ValueError('Basis must map control coordinates to selected neurons')
        if not torch.isfinite(self.basis).all():
            raise ValueError('Basis must be finite')
        self.active, self.hook_calls = False, 0

    @contextmanager
    def apply(self, control, mode='add'):
        if self.active or mode not in ('add', 'replace'):
            raise ValueError('Invalid mode or nested intervention')
        coordinates = torch.as_tensor(control).detach()
        if coordinates.ndim == 1:
            coordinates = coordinates[None]
        if coordinates.ndim != 2 or coordinates.shape[1] != self.basis.shape[1] or not torch.isfinite(coordinates).all():
            raise ValueError('Control must have shape (batch, control_coordinates)')
        grouped = {}
        for slot, (layer_id, neuron, layer) in self.locations.items():
            grouped.setdefault(layer_id, (layer, [], []))[1].append(slot)
            grouped[layer_id][2].append(neuron)
        handles, applied = [], 0

        def make_hook(slots, neurons):
            def hook(layer, inputs):
                nonlocal applied
                if len(inputs) != 1 or not isinstance(inputs[0], torch.Tensor):
                    raise ValueError('Expected one tensor input to the FFN down projection')
                value = inputs[0]
                if value.ndim not in (2, 3) or value.shape[0] != len(coordinates):
                    raise ValueError('FFN batch/token dimensions do not match controls')
                coefficients = coordinates.to(value) @ self.basis.to(value).T
                selected = coefficients[:, slots]
                if value.ndim == 3:
                    selected = selected[:, None, :]
                modified = value.clone()
                if mode == 'add':
                    modified[..., neurons] = value[..., neurons] + selected
                else:
                    modified[..., neurons] = selected
                self.hook_calls += 1
                applied += 1
                return (modified,)
            return hook

        self.active = True
        try:
            for layer, slots, neurons in grouped.values():
                handles.append(layer.register_forward_pre_hook(make_hook(slots, neurons)))
            yield
            if applied == 0:
                raise RuntimeError('No selected FFN layer was invoked')
        finally:
            for handle in handles:
                handle.remove()
            self.active = False


@torch.no_grad()
def audit_neurons(model, tokenizer, indices, top_k=20):
    """Record actual checkpoint token projections for the selected seed cluster."""
    locations = neuron_locations(model, indices)
    head = model.language_model.get_output_embeddings().weight
    embeddings = model.language_model.get_input_embeddings().weight
    vocabulary = min(int(tokenizer.vocab_size), len(head))
    if not 1 <= top_k <= vocabulary:
        raise ValueError('Invalid top_k')
    features = ('up', 'down', 'left', 'right', 'forward', 'backward')
    concepts = {}
    for word in features:
        ids = tokenizer.encode(word, add_special_tokens=False)
        concepts[word] = embeddings[ids].float().mean(0)
    records = []
    for slot, index in enumerate(indices):
        layer_id, neuron, layer = locations[slot]
        vector = layer.weight[:, neuron].float()
        logits = head[:vocabulary].float() @ vector
        probabilities = torch.softmax(logits, dim=0)
        weights, tokens = probabilities.topk(top_k)
        semantic = (weights[:, None] * embeddings[tokens].float()).sum(0)
        scores = {word: float(torch.nn.functional.cosine_similarity(semantic[None], value[None]))
                  for word, value in concepts.items()}
        records.append(dict(flat_index=index, layer=layer_id, neuron=neuron,
            top_tokens=[tokenizer.convert_ids_to_tokens(int(token)) for token in tokens],
            probabilities=weights.cpu().tolist(), concept_cosine=scores))
    return records


class HeightPID:
    """Paper gains and [0,20] output bounds; one shared signal for all neurons."""
    def __init__(self, target, kp=4., ki=0.5, kd=1.):
        self.target, self.kp, self.ki, self.kd = target, kp, ki, kd
        self.integral, self.previous = 0., None

    def step(self, height):
        error = float(self.target-height)
        self.integral += error
        derivative = 0. if self.previous is None else error-self.previous
        self.previous = error
        return float(np.clip(self.kp*error + self.ki*self.integral + self.kd*derivative, 0., 20.))
