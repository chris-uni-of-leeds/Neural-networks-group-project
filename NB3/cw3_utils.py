"""Training code shared with NB3, copied from NB2 (NB2_experiment.ipynb and its supplements).

NB3 imports this module only to run the small live example, or to regenerate every
result when QUICK = False. The data split, subsets, network, optimiser and training
loop are the same as in NB2. Regenerated files end in `_reproduced.csv`, so the
cached results are never overwritten.
"""
import os
import pathlib

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torchvision import datasets, transforms

SEEDS = [17, 29, 41]
TUNE_SEED = 17
LR_CANDIDATES = [0.0003, 0.001]
BATCH_SIZE = 64
IMG_SIZE = 128
DATA_FRACS = [0.1, 0.2, 0.4, 0.8]

device = ('cuda' if torch.cuda.is_available() else
          'mps' if torch.backends.mps.is_available() else 'cpu')
if device == 'cuda':
    torch.backends.cudnn.benchmark = True   # as in NB2 (speed; not bit-reproducible)


def _find_data_root():
    roots = [os.environ.get('IMAGENETTE_ROOT'), 'data', '../data', 'NB2/data', '../NB2/data']
    for r in filter(None, roots):
        p = pathlib.Path(r)
        if (p / 'imagenette2').is_dir() or (p / f'imagenette2_{IMG_SIZE}_train.pt').is_file():
            return p
    return pathlib.Path(os.environ.get('IMAGENETTE_ROOT') or 'data')


DATA_ROOT = _find_data_root()


def data_available():
    return ((DATA_ROOT / 'imagenette2').is_dir()
            or (DATA_ROOT / f'imagenette2_{IMG_SIZE}_train.pt').is_file())


def _file_list(split):
    folders = DATA_ROOT / 'imagenette2'
    wnids = sorted(p.name for p in (folders / 'train').iterdir() if p.is_dir())
    return [(f, c) for c, w in enumerate(wnids)
            for f in sorted((folders / split / w).glob('*.JPEG'))]


def _decode(files):
    tf = transforms.Compose([transforms.Resize(IMG_SIZE), transforms.CenterCrop(IMG_SIZE),
                             transforms.PILToTensor()])
    X = torch.empty(len(files), 3, IMG_SIZE, IMG_SIZE, dtype=torch.uint8)
    for i, (f, _) in enumerate(files):
        X[i] = tf(Image.open(f).convert('RGB'))
    return X


def load_images(split):
    """All images of a split ('train' or 'val'), cached as a .pt file."""
    cache = DATA_ROOT / f'imagenette2_{IMG_SIZE}_{split}.pt'
    if cache.exists():
        d = torch.load(cache)
        return d['X'], d['y']
    if not (DATA_ROOT / 'imagenette2').exists():
        datasets.Imagenette(DATA_ROOT, split='train', size='full', download=True)
    files = _file_list(split)
    X, y = _decode(files), torch.tensor([c for _, c in files])
    torch.save({'X': X, 'y': y}, cache)
    return X, y


def split_indices(labels):
    """Stratified 90/10 pool/validation split and nested subsets of the pool.

    Returns (validation indices, {fraction: indices}), both into the official
    training split. The generators are fixed, so the seeds of the training runs
    do not change which images are in a subset.
    """
    rnp = np.random.default_rng(0)
    train_idx, val_idx = [], []
    for class_id in range(10):
        ci = np.where(labels == class_id)[0]
        sh = rnp.permutation(ci)
        n_val = int(len(ci) * 0.1)
        val_idx.extend(sh[:n_val].tolist())
        train_idx.extend(sh[n_val:].tolist())
    train_idx = np.array(train_idx)
    pool_labels = labels[train_idx]

    rng = np.random.default_rng(123)
    sub = {f: [] for f in DATA_FRACS}
    for class_id in range(10):
        ci = np.where(pool_labels == class_id)[0]
        sh = rng.permutation(ci)
        for f in DATA_FRACS:
            sub[f].extend(sh[:int(len(sh) * f)])
    return val_idx, {f: train_idx[sub[f]].tolist() for f in DATA_FRACS}


def _normaliser(X):
    """Channel mean and sd from the 10% subset only, as in NB2."""
    s = torch.zeros(3, dtype=torch.float64)
    s2 = torch.zeros(3, dtype=torch.float64)
    for i in range(0, len(X), 1000):
        xb = X[i:i + 1000].double() / 255
        s += xb.sum(dim=(0, 2, 3))
        s2 += (xb ** 2).sum(dim=(0, 2, 3))
    n = len(X) * IMG_SIZE * IMG_SIZE
    mean = (s / n).float().view(1, 3, 1, 1).to(device)
    std = ((s2 / n - (s / n) ** 2).clamp_min(1e-12).sqrt()).float().view(1, 3, 1, 1).to(device)
    return lambda xb: (xb.to(device).float() / 255 - mean) / std


_FULL = None


def ensure_data():
    """Full data for the experiments (prepared once)."""
    global _FULL
    if _FULL is None:
        images, labels = load_images('train')
        X_test, y_test = load_images('val')
        val_idx, sub = split_indices(labels.numpy())
        _FULL = dict(
            subsets={f: (images[i].to(device), labels[i].to(device)) for f, i in sub.items()},
            val=(images[val_idx].to(device), labels[val_idx].to(device)),
            test=(X_test.to(device), y_test.to(device)),
            to_input=_normaliser(images[sub[0.1]]))
    return _FULL


def small_data(frac=0.1):
    """Only the images needed for the live example (subset `frac` and validation).

    Never downloads. Uses the same split and normalisation as the experiments.
    """
    cache = DATA_ROOT / f'imagenette2_{IMG_SIZE}_train.pt'
    if cache.is_file():
        d = torch.load(cache)
        val_idx, sub = split_indices(d['y'].numpy())
        take = lambda idx: (d['X'][idx], d['y'][idx])
    else:
        files = _file_list('train')
        labels = np.array([c for _, c in files])
        val_idx, sub = split_indices(labels)
        take = lambda idx: (_decode([files[i] for i in idx]), torch.tensor(labels[idx]))
    train_set, val_set = take(sub[frac]), take(val_idx)
    norm = train_set[0] if frac == 0.1 else take(sub[0.1])[0]
    return train_set, val_set, _normaliser(norm)


class ConvNet(nn.Module):
    def __init__(self, config, in_ch=3, n_classes=10):
        super().__init__()
        layers, c = [], in_ch
        for b in config:
            layers += [nn.Conv2d(c, b['out'], b['k'], b['s'], b['p']), nn.ReLU()]
            if b.get('pool', 1) > 1:
                layers.append(nn.MaxPool2d(b['pool']))
            c = b['out']
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


CNN4 = [
    dict(out=32,  k=7, s=2, p=3, pool=2),
    dict(out=64,  k=3, s=1, p=1, pool=2),
    dict(out=128, k=3, s=1, p=1, pool=2),
    dict(out=256, k=3, s=1, p=1, pool=2),
]


@torch.no_grad()
def evaluate(model, X, y, to_input, bs=256):
    """Accuracy and mean cross-entropy loss."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction='sum')
    total, correct = 0.0, 0
    for i in range(0, len(X), bs):
        scores = model(to_input(X[i:i + bs]))
        yb = y[i:i + bs].to(device)
        total += loss_fn(scores, yb).item()
        correct += (scores.argmax(1) == yb).sum().item()
    return correct / len(X), total / len(X)


def train(X, y, to_input, weight_decay, lr, seed, max_steps=None, epochs=None):
    """Train CNN4 with AdamW for `max_steps` updates, or else for `epochs` epochs."""
    torch.manual_seed(seed)                       # initialisation and data order
    model = ConvNet(CNN4).to(device)
    # The only line that differs between the conditions is the weight_decay value.
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    steps, epoch = 0, 0
    while (steps < max_steps) if max_steps is not None else (epoch < epochs):
        model.train()
        order = torch.randperm(len(X))
        for i in range(0, len(order), BATCH_SIZE):
            idx = order[i:i + BATCH_SIZE]
            loss = loss_fn(model(to_input(X[idx])), y[idx].to(device))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            steps += 1
            if max_steps is not None and steps >= max_steps:
                break
        epoch += 1
    return model, steps, epoch


def run_grid(weight_decays, lrs, seeds, max_steps=None, epochs=None, test=False):
    """One row per (data size, weight decay, seed). `lrs` maps (frac, wd) to a learning rate."""
    data = ensure_data()
    to_input = data['to_input']
    rows = []
    for frac in DATA_FRACS:
        X, y = data['subsets'][frac]
        for wd in weight_decays:
            lr = lrs[(frac, wd)]
            for seed in seeds:
                model, steps, n_epochs = train(X, y, to_input, wd, lr, seed, max_steps, epochs)
                tr_acc, tr_loss = evaluate(model, X, y, to_input)
                va_acc, va_loss = evaluate(model, *data['val'], to_input)
                row = dict(data_frac=frac, train_size=len(X), weight_decay=wd, lr=lr,
                           seed=seed, max_steps=max_steps, train_acc=tr_acc, val_acc=va_acc,
                           train_loss=tr_loss, val_loss=va_loss, gen_gap=tr_acc - va_acc,
                           optimizer_steps=steps, epochs_run=n_epochs)
                if test:
                    row['test_acc'], row['test_loss'] = evaluate(model, *data['test'], to_input)
                rows.append(row)
                print(f'{int(frac * 100):>2}%  wd {wd:<5}  lr {lr}  seed {seed}  '
                      f'val acc {va_acc:.3f}')
    return pd.DataFrame(rows)


def tune(weight_decays, steps=500):
    """Best learning rate per condition on validation accuracy (seed 17, ties to the smaller)."""
    runs = pd.concat([run_grid(weight_decays, {(f, w): lr for f in DATA_FRACS for w in weight_decays},
                               [TUNE_SEED], max_steps=steps) for lr in LR_CANDIDATES])
    best = {}
    for key, g in runs.groupby(['data_frac', 'weight_decay']):
        best[key] = float(g.sort_values(['val_acc', 'lr'], ascending=[False, True]).iloc[0]['lr'])
    return runs, best


def reproduce_all(out_dir='.'):
    """Regenerate every result file that NB3 loads. Needs a GPU to finish in reasonable time."""
    out = pathlib.Path(out_dir)
    paths = {}

    def save(key, name, df):
        paths[key] = out / f'{name}_reproduced.csv'
        df.to_csv(paths[key], index=False)

    runs, lrs = tune([0.0, 0.001])
    save('tuning', 'CW3_nb2_tuning', runs)
    save('main', 'CW3_nb2_main', run_grid([0.0, 0.001], lrs, SEEDS, max_steps=500, test=True))
    save('sens', 'CW3_nb2_sensitivity', run_grid([0.0, 0.001], lrs, SEEDS, max_steps=1000, test=True))

    runs, lrs01 = tune([0.01])
    save('wd01_tuning', 'CW3_nb2_wd_0p01_tuning', runs)
    save('wd01', 'CW3_nb2_wd_0p01_main_500', run_grid([0.01], lrs01, SEEDS, max_steps=500, test=True))

    strong = [0.1, 0.5, 0.9]
    runs, lrs_strong = tune(strong)
    save('strong_tuning', 'CW3_nb2_strong_wd_tuning', runs)
    save('strong', 'CW3_nb2_strong_wd_all36_500', run_grid(strong, lrs_strong, SEEDS, max_steps=500))

    # 20-epoch check: learning rate fixed at 0.001 (not tuned), as in the cached runs.
    wds = [0.0] + strong
    fixed = {(f, w): 0.001 for f in DATA_FRACS for w in wds}
    save('epochs20', 'CW3_nb2_20epochs_combined', run_grid(wds, fixed, SEEDS, epochs=20))

    # A second run of the 500-step baseline (wd 0), used to measure rerun variation.
    save('baseline', 'CW3_baseline_results', run_grid([0.0], fixed, SEEDS, max_steps=500))
    return paths
