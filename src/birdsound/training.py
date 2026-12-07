import argparse
import ast
import hashlib
import json
import random
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from birdsound.augmentations import SPEC_AUGMENT_CONFIG, MIXUP_CONFIG, augment_batch
from birdsound.dataset import SpectrogramDataset, prepare_cache
from birdsound.metrics import macro_roc_auc, species_roc_auc
from birdsound.model import BirdCNN
from birdsound.pretrained import ImageNetResNet18
from birdsound.targets import make_targets


def select_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def synchronize(device):
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize()


def train_epoch(model, loader, optimizer, criterion, device, augmentation_rng=None):
    model.train()
    total_loss = 0.0
    total = 0
    for batch_index, (features, targets, _) in enumerate(loader, 1):
        features, targets = features.to(device), targets.to(device)
        if augmentation_rng is not None:
            features, targets = augment_batch(features, targets, augmentation_rng)
        optimizer.zero_grad(set_to_none=True)
        logits = model(features)
        loss = criterion(logits, targets)
        if not torch.isfinite(loss):
            raise ValueError('Неконечный training loss')
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(features)
        total += len(features)
        if batch_index % 200 == 0:
            print(f'Train batches: {batch_index}/{len(loader)}', flush=True)
    return total_loss / total


@torch.inference_mode()
def evaluate(model, loader, targets, criterion, device):
    model.eval()
    sums = np.zeros_like(targets, dtype=np.float64)
    counts = np.zeros(len(targets), dtype=np.int64)
    total_loss = 0.0
    total = 0
    for batch_index, (features, window_targets, records) in enumerate(loader, 1):
        logits = model(features.to(device))
        loss = criterion(logits, window_targets.to(device))
        probabilities = logits.sigmoid().cpu().numpy()
        np.add.at(sums, records.numpy(), probabilities)
        np.add.at(counts, records.numpy(), 1)
        total_loss += loss.item() * len(features)
        total += len(features)
        if batch_index % 300 == 0:
            print(f'Validation batches: {batch_index}/{len(loader)}', flush=True)
    if (counts == 0).any():
        raise ValueError('Некоторые записи не получили предсказаний')
    predictions = (sums / counts[:, None]).astype(np.float32)
    return total_loss / total, predictions


def run_experiment(data_dir, artifacts_dir, split_path, epochs=12, batch_size=64, workers=4, seed=42, experiment='baseline'):
    if experiment not in {'baseline', 'augmented', 'pretrained'}:
        raise ValueError('Неизвестный эксперимент')
    data_dir, artifacts_dir, split_path = Path(data_dir), Path(artifacts_dir), Path(split_path)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    device = select_device()
    records = pd.read_csv(data_dir / 'train.csv', dtype={'primary_label': str})
    records['secondary_labels'] = records['secondary_labels'].map(ast.literal_eval)
    manifest = pd.read_csv(split_path)
    records = records.merge(manifest, on='filename', validate='one_to_one')
    assert len(records) == len(manifest) == 35549
    labels = pd.read_csv(data_dir / 'sample_submission.csv', nrows=0).columns[1:].tolist()
    train_mask = records['split'].eq('train').to_numpy()
    validation_mask = records['split'].eq('validation').to_numpy()
    assert np.all(train_mask | validation_mask)
    train_authors = set(records.loc[train_mask, 'author'].str.strip().str.casefold())
    validation_authors = set(records.loc[validation_mask, 'author'].str.strip().str.casefold())
    assert train_authors.isdisjoint(validation_authors)
    targets = make_targets(records, labels)
    train_targets, validation_targets = targets[train_mask], targets[validation_mask]
    result_dir = artifacts_dir / 'results' / experiment
    checkpoint_dir = artifacts_dir / 'checkpoints' / experiment
    prediction_dir = artifacts_dir / 'predictions'
    for directory in [result_dir, checkpoint_dir, prediction_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    config = {
        'model': 'BirdCNN', 'epochs': epochs, 'batch_size': batch_size, 'seed': seed,
        'learning_rate': 0.001, 'weight_decay': 0.0001, 'workers': workers,
        'train_records': int(train_mask.sum()), 'validation_records': int(validation_mask.sum()),
        'split_sha256': hashlib.sha256(split_path.read_bytes()).hexdigest(),
        'metadata_sha256': hashlib.sha256((data_dir / 'train.csv').read_bytes()).hexdigest(),
        'torch_version': str(torch.__version__), 'device': str(device),
        'train_sampling': 'one random nonoverlapping 5-second window per recording per epoch',
        'validation_aggregation': 'mean probability over all nonoverlapping 5-second windows',
        'normalization': 'clip log-mel dB to [-80, 20], then (x + 30) / 30',
        'loss': 'BCEWithLogitsLoss without class weights',
        'augmentations': [] if experiment != 'augmented' else [
            {'name': 'SpecAugment', **SPEC_AUGMENT_CONFIG},
            {'name': 'mixup', **MIXUP_CONFIG},
        ],
    }
    if experiment == 'pretrained':
        config.update({
            'model': 'ImageNetResNet18',
            'pretrained_weights': 'ResNet18_Weights.IMAGENET1K_V1',
            'weights_url': 'https://download.pytorch.org/models/resnet18-f37072fd.pth',
            'torchvision_version': version('torchvision'),
            'encoder_training': 'full fine-tuning',
            'input_shape': [3, 224, 224],
            'normalization': 'clip log-mel dB to [-80, 20], map to [0, 1], repeat 3 channels, ImageNet mean and std',
            'resize': 'bilinear 224x224 with antialias, no crop',
            'image_mean': [0.485, 0.456, 0.406],
            'image_std': [0.229, 0.224, 0.225],
        })
    config_path = result_dir / 'config.json'
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError('Конфигурация отличается от сохранённой, используйте отдельную папку эксперимента')
        summary_path = result_dir / 'summary.json'
        if summary_path.exists():
            if (checkpoint_dir / 'best.pt').exists() and (prediction_dir / f'{experiment}_validation.npz').exists():
                return json.loads(summary_path.read_text())
            summary_path.unlink()
            print('Веса или предсказания отсутствуют, обучение будет выполнено повторно', flush=True)
    config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False) + '\n')
    cache_start = time.perf_counter()
    cache_dir, window_counts = prepare_cache(records, data_dir, artifacts_dir, workers=workers)
    cache_seconds = time.perf_counter() - cache_start
    train_data = SpectrogramDataset(records.loc[train_mask], train_targets, cache_dir, window_counts[train_mask], True, seed)
    validation_data = SpectrogramDataset(records.loc[validation_mask], validation_targets, cache_dir, window_counts[validation_mask], False, seed)
    validation_loader = DataLoader(validation_data, batch_size=batch_size, shuffle=False, num_workers=workers)
    if experiment == 'pretrained':
        torch.hub.set_dir(str(artifacts_dir / 'cache/torch'))
        model = ImageNetResNet18(len(labels)).to(device)
    else:
        model = BirdCNN(len(labels)).to(device)
    with torch.no_grad():
        prevalence = torch.from_numpy(train_targets.mean(axis=0)).clamp(0.0001, 0.9999)
        model.classifier.bias.copy_(torch.logit(prevalence).to(device))
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0001)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    best_auc = -np.inf
    best_epoch = 0
    history = []
    last_path = checkpoint_dir / 'last.pt'
    if last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        history = state['history']
        best_auc, best_epoch = state['best_auc'], state['best_epoch']
    print(f'Device: {device}, parameters: {parameters}, validation windows: {len(validation_data)}', flush=True)
    for epoch in range(len(history), epochs):
        train_data.epoch = epoch
        generator = torch.Generator().manual_seed(seed + epoch)
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=workers, generator=generator)
        synchronize(device)
        started = time.perf_counter()
        learning_rate = optimizer.param_groups[0]['lr']
        augmentation_rng = np.random.default_rng(seed + 10000 + epoch) if experiment == 'augmented' else None
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, augmentation_rng)
        synchronize(device)
        train_seconds = time.perf_counter() - started
        started = time.perf_counter()
        validation_loss, predictions = evaluate(model, validation_loader, validation_targets, criterion, device)
        auc = macro_roc_auc(validation_targets, predictions, labels)
        synchronize(device)
        validation_seconds = time.perf_counter() - started
        history.append({
            'epoch': epoch + 1, 'train_loss': train_loss, 'validation_loss': validation_loss,
            'validation_roc_auc': auc, 'learning_rate': learning_rate,
            'train_seconds': train_seconds, 'validation_seconds': validation_seconds,
        })
        if auc > best_auc:
            best_auc, best_epoch = auc, epoch + 1
            torch.save({'model': model.state_dict(), 'labels': labels, 'config': config, 'epoch': best_epoch}, checkpoint_dir / 'best.pt')
            np.savez_compressed(prediction_dir / f'{experiment}_validation.npz',
                filenames=records.loc[validation_mask, 'filename'].to_numpy(dtype=str),
                labels=np.asarray(labels), targets=validation_targets, probabilities=predictions)
            species_roc_auc(validation_targets, predictions, labels).rename_axis('primary_label').to_csv(result_dir / 'species_auc.csv')
        pd.DataFrame(history).to_csv(result_dir / 'history.csv', index=False)
        scheduler.step()
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'history': history,
            'best_auc': best_auc, 'best_epoch': best_epoch}, last_path)
        print(f'Epoch {epoch + 1}/{epochs}: train_loss={train_loss:.5f}, val_loss={validation_loss:.5f}, val_auc={auc:.6f}, train={train_seconds:.1f}s, val={validation_seconds:.1f}s', flush=True)
    summary = {
        'model': experiment, 'parameters': parameters, 'epochs': epochs, 'best_epoch': best_epoch,
        'validation_roc_auc': best_auc, 'train_seconds': sum(row['train_seconds'] for row in history),
        'validation_seconds': sum(row['validation_seconds'] for row in history),
        'cache_seconds': cache_seconds, 'train_records': len(train_data),
        'validation_records': len(validation_targets), 'validation_windows': len(validation_data),
        'evaluated_species': int((validation_targets.sum(axis=0) > 0).sum()), 'device': str(device),
    }
    (result_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    last_path.unlink()
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def run_baseline(data_dir, artifacts_dir, split_path, epochs=12, batch_size=64, workers=4, seed=42):
    return run_experiment(data_dir, artifacts_dir, split_path, epochs, batch_size, workers, seed, 'baseline')


def run_augmented(data_dir, artifacts_dir, split_path, epochs=12, batch_size=64, workers=4, seed=42):
    return run_experiment(data_dir, artifacts_dir, split_path, epochs, batch_size, workers, seed, 'augmented')


def run_pretrained(data_dir, artifacts_dir, split_path, epochs=12, batch_size=64, workers=4, seed=42):
    return run_experiment(data_dir, artifacts_dir, split_path, epochs, batch_size, workers, seed, 'pretrained')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', choices=['baseline', 'augmented', 'pretrained'], default='baseline')
    arguments = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    run_experiment(project / 'data', project / 'artifacts', project / 'artifacts/splits/train_validation.csv',
                   experiment=arguments.experiment)
