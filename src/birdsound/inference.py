import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from birdsound.audio import CLIP_SECONDS, SAMPLE_RATE, log_mel
from birdsound.model import BirdCNN
from birdsound.pretrained import ImageNetResNet18
from birdsound.training import select_device, synchronize


def validate_submission(submission, template):
    if submission.shape != (792, 235) or not submission.columns.equals(template.columns):
        raise ValueError('Ожидаются 792 строки и столбцы sample_submission')
    if not submission['row_id'].equals(template['row_id']) or submission['row_id'].duplicated().any():
        raise ValueError('Порядок или состав row_id отличается от sample_submission')
    probabilities = submission.iloc[:, 1:].to_numpy()
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError('Вероятности должны быть конечными числами от 0 до 1')


@torch.inference_mode()
def create_submissions(data_dir, artifacts_dir, checkpoint_dir=None, experiments=('baseline', 'pretrained')):
    data_dir, artifacts_dir = Path(data_dir), Path(artifacts_dir)
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else artifacts_dir / 'checkpoints'
    template = pd.read_csv(data_dir / 'sample_submission.csv')
    labels = template.columns[1:].tolist()
    files = sorted((data_dir / 'test_soundscapes').glob('*.ogg'))
    if len(files) != 66:
        raise ValueError('Ожидаются 66 тестовых записей')
    torch.set_num_threads(4)
    device = select_device()
    models, summaries = {}, {}
    for experiment in experiments:
        path = checkpoint_dir / experiment / 'best.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if checkpoint['labels'] != labels:
            raise ValueError(f'Порядок видов checkpoint не совпадает с шаблоном: {experiment}')
        model_class = {'BirdCNN': BirdCNN, 'ImageNetResNet18': ImageNetResNet18}[checkpoint['config']['model']]
        model = model_class(len(labels), pretrained=False) if model_class is ImageNetResNet18 else model_class(len(labels))
        model.load_state_dict(checkpoint['model'])
        models[experiment] = model.to(device).eval()
        summaries[experiment] = {
            'model': experiment, 'epoch': checkpoint['epoch'], 'device': str(device),
            'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'prediction_seconds': 0.0,
        }
    primary_labels = set(pd.read_csv(data_dir / 'train.csv', dtype={'primary_label': str})['primary_label'])
    untrained = np.asarray([label not in primary_labels for label in labels])
    if int(untrained.sum()) != 28:
        raise ValueError('Ожидаются 28 видов без обучающих записей')
    rows = []
    predictions = {name: [] for name in models}
    preprocessing_seconds = 0.0
    audio_digest = hashlib.sha256()
    for index, path in enumerate(files, 1):
        started = time.perf_counter()
        waveform, sample_rate = sf.read(path, dtype='float32')
        if sample_rate != SAMPLE_RATE or waveform.shape != (60 * SAMPLE_RATE,):
            raise ValueError(f'Ожидается минутная mono запись 32000 Гц: {path.name}')
        windows = waveform.reshape(12, CLIP_SECONDS * SAMPLE_RATE)
        features = log_mel(windows).astype(np.float16).astype(np.float32)
        features = (np.clip(features, -80, 20) + 30) / 30
        inputs = torch.from_numpy(features[:, None]).to(device)
        synchronize(device)
        preprocessing_seconds += time.perf_counter() - started
        audio_digest.update(path.name.encode())
        audio_digest.update(path.read_bytes())
        rows.extend(f'{path.stem}_{end}' for end in range(5, 61, 5))
        for name, model in models.items():
            started = time.perf_counter()
            probabilities = model(inputs).sigmoid().cpu().numpy()
            synchronize(device)
            summaries[name]['prediction_seconds'] += time.perf_counter() - started
            probabilities[:, untrained] = 0
            predictions[name].append(probabilities)
        if index % 10 == 0 or index == len(files):
            print(f'Предсказания: {index}/{len(files)} записей', flush=True)
    if set(rows) != set(template['row_id']):
        raise ValueError('Концы тестовых окон не совпадают с row_id шаблона')
    output_dir = artifacts_dir / 'submissions'
    result_dir = artifacts_dir / 'results/submissions'
    output_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)
    for name in models:
        submission = pd.DataFrame(np.concatenate(predictions[name]), index=rows, columns=labels)
        submission = submission.loc[template['row_id']].rename_axis('row_id').reset_index()
        output_path = output_dir / f'{name}.csv'
        submission.to_csv(output_path, index=False)
        validate_submission(pd.read_csv(output_path), template)
        summaries[name].update({
            'rows': len(submission), 'species': len(labels), 'zero_columns': int(untrained.sum()),
            'preprocessing_seconds_shared': preprocessing_seconds,
            'test_audio_sha256': audio_digest.hexdigest(),
            'submission_sha256': hashlib.sha256(output_path.read_bytes()).hexdigest(),
            'file': output_path.name,
        })
    summary_path = result_dir / 'inference.json'
    recorded = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    recorded.update(summaries)
    summary_path.write_text(json.dumps(recorded, indent=2, ensure_ascii=False) + '\n')
    return pd.DataFrame(summaries.values())
