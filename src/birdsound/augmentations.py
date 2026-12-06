import numpy as np
import torch


SPEC_AUGMENT_CONFIG = {
    'frequency_masks': 2,
    'max_frequency_width': 12,
    'time_masks': 2,
    'max_time_width': 40,
    'fill': 'mean of each input spectrogram',
}
MIXUP_CONFIG = {'alpha': 0.4, 'probability': 0.5}


def axis_mask(batch_size, size, number, max_width, rng):
    mask = np.zeros((batch_size, size), dtype=bool)
    positions = np.arange(size)[None, :]
    for _ in range(number):
        widths = rng.integers(0, min(max_width, size) + 1, size=batch_size)
        starts = rng.integers(0, size - widths + 1)
        mask |= (positions >= starts[:, None]) & (positions < (starts + widths)[:, None])
    return mask


def spec_augment(features, rng):
    batch, _, frequencies, frames = features.shape
    frequency_mask = axis_mask(batch, frequencies, SPEC_AUGMENT_CONFIG['frequency_masks'],
                               SPEC_AUGMENT_CONFIG['max_frequency_width'], rng)
    time_mask = axis_mask(batch, frames, SPEC_AUGMENT_CONFIG['time_masks'],
                          SPEC_AUGMENT_CONFIG['max_time_width'], rng)
    frequency_mask = torch.as_tensor(frequency_mask, device=features.device)[:, None, :, None]
    time_mask = torch.as_tensor(time_mask, device=features.device)[:, None, None, :]
    fill = features.mean(dim=(2, 3), keepdim=True)
    return torch.where(frequency_mask | time_mask, fill, features)


def mixup(features, targets, rng):
    weight = float(rng.beta(MIXUP_CONFIG['alpha'], MIXUP_CONFIG['alpha']))
    permutation = torch.as_tensor(rng.permutation(len(features)), device=features.device)
    mixed_features = weight * features + (1 - weight) * features[permutation]
    mixed_targets = weight * targets + (1 - weight) * targets[permutation]
    return mixed_features, mixed_targets


def augment_batch(features, targets, rng):
    features = spec_augment(features, rng)
    if rng.random() < MIXUP_CONFIG['probability']:
        features, targets = mixup(features, targets, rng)
    return features, targets
