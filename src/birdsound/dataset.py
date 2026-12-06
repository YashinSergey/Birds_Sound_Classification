import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from birdsound.audio import SAMPLE_RATE, CLIP_SECONDS, log_mel


CACHE_NAME = 'logmel_32000_1024_320_128_windows_v1'
CLIP_SAMPLES = SAMPLE_RATE * CLIP_SECONDS


def cache_recording(item):
    audio_path, cache_path = item
    with sf.SoundFile(audio_path) as source:
        if source.samplerate != SAMPLE_RATE or source.channels != 1:
            raise ValueError(f'Ожидается mono 32000 Гц: {audio_path}')
        windows = math.ceil(len(source) / CLIP_SAMPLES)
        if cache_path.exists():
            cached = np.load(cache_path, mmap_mode='r')
            if cached.shape == (windows, 128, 497) and cached.dtype == np.float16:
                return windows
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix('.tmp.npy')
        cached = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float16, shape=(windows, 128, 497))
        for start in range(0, windows, 12):
            count = min(12, windows - start)
            waveform = source.read(count * CLIP_SAMPLES, dtype='float32')
            waveform = np.pad(waveform, (0, count * CLIP_SAMPLES - len(waveform)))
            features = log_mel(waveform.reshape(count, CLIP_SAMPLES))
            if not np.isfinite(features).all():
                raise ValueError(f'Неконечные значения log-mel: {audio_path}')
            cached[start:start + count] = features.astype(np.float16)
        cached.flush()
        del cached
        temporary.replace(cache_path)
    return windows


def prepare_cache(records, data_dir, artifacts_dir, workers=4):
    cache_dir = Path(artifacts_dir) / 'cache' / CACHE_NAME
    items = [(Path(data_dir) / 'train_audio' / name, cache_dir / Path(name).with_suffix('.npy')) for name in records['filename']]
    counts = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, count in enumerate(pool.map(cache_recording, items), 1):
            counts.append(count)
            if index % 1000 == 0 or index == len(items):
                print(f'Кэш: {index}/{len(items)} записей', flush=True)
    metadata = records[['filename']].copy()
    metadata['windows'] = counts
    metadata.to_csv(cache_dir / 'index.csv', index=False)
    return cache_dir, np.asarray(counts)


class SpectrogramDataset(Dataset):
    def __init__(self, records, targets, cache_dir, window_counts, training, seed=42):
        self.paths = [Path(cache_dir) / Path(name).with_suffix('.npy') for name in records['filename']]
        self.targets = targets
        self.window_counts = np.asarray(window_counts)
        self.training = training
        self.seed = seed
        self.epoch = 0
        self.ends = np.cumsum(self.window_counts)

    def __len__(self):
        return len(self.paths) if self.training else int(self.ends[-1])

    def __getitem__(self, index):
        if self.training:
            record = index
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
            window = int(rng.integers(self.window_counts[record]))
        else:
            record = int(np.searchsorted(self.ends, index, side='right'))
            previous = 0 if record == 0 else self.ends[record - 1]
            window = int(index - previous)
        cached = np.load(self.paths[record], mmap_mode='r')
        features = np.array(cached[window], dtype=np.float32)
        features = (np.clip(features, -80, 20) + 30) / 30
        return torch.from_numpy(features[None]), torch.from_numpy(self.targets[record]), record
