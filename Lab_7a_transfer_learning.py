#%%
# Lab 7a — Transfer learning: scratch, frozen features, and fine-tuning
# Run as notebook cells or as a script. Requires torch, torchvision, numpy,
# matplotlib, ipywidgets. First run downloads CIFAR-10 and ResNet18 weights.
# Default is a SHORT DEMONSTRATION, not an accuracy benchmark. Runtime depends
# on hardware. Pre-download data/weights before class. ImageNet normalization
# and 224x224 inputs are retained to teach standard pretrained preprocessing.
# SmallCNN uses 32x32 inputs, a different architecture and preprocessing:
# differences in accuracy cannot be attributed to pretraining alone.
# Set LONG_RUN=True and RUN_FINETUNE=True for the optional longer comparison.
# Official CIFAR-10 test data are loaded ONLY by final_test_selected(), after
# architecture, epoch and hyperparameter choices have been fixed on validation.

from pathlib import Path
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
import matplotlib.pyplot as plt
import numpy as np
from ipywidgets import interact, IntSlider, Dropdown
import os

#%% Configuration
LONG_RUN = False
USE_SUBSET = True            # False uses 45,000 train / 5,000 validation
RUN_FINETUNE = False         # optional expensive Mode C
RUN_FINAL_TEST = False      # enable only AFTER all choices are fixed
ENABLE_WIDGETS = True
SUBSET_TRAIN = 500 if not LONG_RUN else 5_000
SUBSET_VAL = 200 if not LONG_RUN else 1_000
EPOCHS_FAST = 1 if not LONG_RUN else 5
EPOCHS_FINETUNE = 1 if not LONG_RUN else 5
BATCH_SIZE = 16              # bounds 224x224 activation memory
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
device = ('cuda' if torch.cuda.is_available() else
          'mps' if torch.backends.mps.is_available() else 'cpu')
BASE_DIR = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
rootfolder = f"{BASE_DIR}{os.sep}..{os.sep}data{os.sep}bigdata"
os.makedirs(rootfolder, exist_ok=True)

print('Device:', device, '| Short demo:', not LONG_RUN)

#%% Part 1 — Disjoint, stratified training/validation indices
# Each class contributes equally. Every model uses the SAME example indices.
# Validation has deterministic preprocessing, never training augmentation.
def split_indices(targets, n_train, n_val, seed=42):
    labels = np.asarray(targets)
    classes = np.unique(labels)
    if min(n_train, n_val) <= 0 or n_train % len(classes) or n_val % len(classes):
        raise ValueError('Positive train/validation sizes must be multiples of class count.')
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in classes:
        ids = rng.permutation(np.flatnonzero(labels == c))
        nt, nv = n_train // len(classes), n_val // len(classes)
        if nt + nv > len(ids):
            raise ValueError('Requested split exceeds available examples for a class.')
        train_idx.extend(ids[:nt].tolist())
        val_idx.extend(ids[nt:nt + nv].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    assert set(train_idx).isdisjoint(val_idx)
    return train_idx, val_idx

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
transform_train = transforms.Compose([
    transforms.Resize(224), transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(224, padding=16), transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
transform_eval = transforms.Compose([
    transforms.Resize(224), transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
transform_small_train = transforms.Compose([
    transforms.RandomHorizontalFlip(), transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(), transforms.Normalize((.5,)*3, (.5,)*3)])
transform_small_eval = transforms.Compose([
    transforms.ToTensor(), transforms.Normalize((.5,)*3, (.5,)*3)])
full_train = datasets.CIFAR10(rootfolder, train=True, download=True, transform=transform_train)
full_eval = datasets.CIFAR10(rootfolder, train=True, download=False, transform=transform_eval)
full_train_small = datasets.CIFAR10(rootfolder, train=True, download=False, transform=transform_small_train)
full_eval_small = datasets.CIFAR10(rootfolder, train=True, download=False, transform=transform_small_eval)
classes = full_train.classes
shared_train_idx, shared_val_idx = split_indices(
    full_train.targets, SUBSET_TRAIN if USE_SUBSET else 45_000,
    SUBSET_VAL if USE_SUBSET else 5_000, SEED)
trainset, valset = Subset(full_train, shared_train_idx), Subset(full_eval, shared_val_idx)
trainset_small = Subset(full_train_small, shared_train_idx)
valset_small = Subset(full_eval_small, shared_val_idx)
def loader(dataset, shuffle=False):
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(SEED))
print(f'Train: {len(trainset):,}; validation: {len(valset):,}; official test: held out')

#%% Part 2 — Original ResNet18 architecture summary and model factories
# Count by module type so projection/downsample convolutions are included.
# No pretrained download is needed for counting: weights do not affect shapes.
# ResNet18 convs here have bias=False: Kh*Kw*Cin*Cout (groups=1).
# Its FC head has bias=True: Cin*Cout + Cout. Bias is configurable in general.
def architecture_counts(model):
    return {
        'total': sum(p.numel() for p in model.parameters()),
        'conv': sum(p.numel() for module in model.modules()
                    if isinstance(module, nn.Conv2d)
                    for p in module.parameters(recurse=False)),
        'batchnorm': sum(p.numel() for module in model.modules()
                         if isinstance(module, nn.BatchNorm2d)
                         for p in module.parameters(recurse=False)),
        'fc': sum(p.numel() for p in model.fc.parameters()),
    }
original_resnet = models.resnet18(weights=None)
original_counts = architecture_counts(original_resnet)
print('Original ResNet18 (1000-class head):')
print(f"  Total ResNet18: {original_counts['total']:,}")
print(f"  Conv layers only: {original_counts['conv']:,}")
print(f"  BatchNorm affine parameters: {original_counts['batchnorm']:,}")
print(f"  Final FC (original, 1000 classes): {original_counts['fc']:,}")
print(f"  Replacement FC (512->10, with bias): {512*10+10:,}")
del original_resnet

# Week 6 baseline. Unlike torchvision ResNet18, this CNN retains conv biases.
class SmallCNN(nn.Module):
    """Same architecture as Lab 6e's CNN_withBN — our week 6 baseline."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128, 3, padding=1), nn.BatchNorm2d(128),nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*8*8, 256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, 10)
        )
    def forward(self, x): return self.classifier(self.features(x))


def make_resnet_feature_extractor():
    """Mode B: freeze all backbone layers, replace FC head for 10 classes."""
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.requires_grad_(False)              # freeze everything
    m.fc = nn.Linear(512, 10)           # new head — requires_grad=True by default
    return m

def make_resnet_finetune():
    """Mode C: unfreeze layer3 + layer4 + FC; use differential LR later."""
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    m.requires_grad_(False)              # start frozen
    for name in ['layer3', 'layer4']:   # unfreeze last two ResNet blocks
        getattr(m, name).requires_grad_(True)
    m.fc = nn.Linear(512, 10)           # new head
    return m


#%% Part 3 — Parameter counts before training
# A residual block adds an identity/projection shortcut to its learned branch.
# Mode B freezes the backbone, including BatchNorm running statistics.
# Mode C unfreezes layer3 + layer4 + FC, with a lower backbone learning rate.
for name, model in [('A: SmallCNN', SmallCNN()),
                    ('B: frozen ResNet18', make_resnet_feature_extractor()),
                    ('C: fine-tuned ResNet18', make_resnet_finetune())]:
    print(f'{name}: total={sum(p.numel() for p in model.parameters()):,}, '
          f'trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
del model  # discard parameter-count examples

#%% Part 4 — Training uses validation only; restore best validation checkpoint
@torch.no_grad()
def accuracy(model, data_loader):
    model.eval()
    correct = total = 0
    for imgs, labels in data_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        correct += (model(imgs).argmax(1) == labels).sum().item()
        total += labels.numel()
    return 100 * correct / total

def run_training(model, loader_tr, loader_val, optimizer, epochs, label):
    criterion = nn.CrossEntropyLoss()
    train_accs, val_accs, losses = [], [], []
    best_acc, best_state = -1, None
    start = time.perf_counter()
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        model.train()
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm) and not any(
                    p.requires_grad for p in module.parameters()):
                module.eval()  # requires_grad alone does not freeze BN statistics
        correct = total = running = 0
        for imgs, labels in loader_tr:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running += loss.item() * labels.numel()
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.numel()
        val_acc = accuracy(model, loader_val)
        train_accs.append(100 * correct / total)
        val_accs.append(val_acc)
        losses.append(running / total)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f'{label} epoch {epoch+1}/{epochs}: train={train_accs[-1]:.1f}% '
              f'validation={val_acc:.1f}% loss={losses[-1]:.3f} '
              f'epoch_time={time.perf_counter()-epoch_start:.1f}s (train + validation)')
    model.load_state_dict(best_state)
    model.eval()
    best_epoch = val_accs.index(max(val_accs)) + 1
    print(f'{label}: {time.perf_counter()-start:.1f}s; restored epoch {best_epoch}, '
          f'best validation accuracy={max(val_accs):.1f}%')
    return model, train_accs, val_accs, losses

#%% Part 5 — Short runs; longer training/fine-tuning is opt-in
# Prediction exercise: which mode is fastest, and which has best validation
# accuracy under this budget? One epoch is not enough to rank methods generally.
results = {}
def train_mode(key, factory, train_data, val_data, epochs):
    torch.manual_seed(SEED)
    model = factory().to(device)  # move BEFORE creating optimizer
    if key == 'C':
        opt = optim.Adam([
            {'params': model.layer3.parameters(), 'lr': 1e-4},
            {'params': model.layer4.parameters(), 'lr': 1e-4},
            {'params': model.fc.parameters(), 'lr': 1e-3}])
    else:
        opt = optim.Adam((p for p in model.parameters() if p.requires_grad), lr=1e-3)
    results[key] = run_training(model, loader(train_data, True), loader(val_data), opt, epochs, key)
    return results[key][0]
model_a = train_mode('A', SmallCNN, trainset_small, valset_small, EPOCHS_FAST)
model_b = train_mode('B', make_resnet_feature_extractor, trainset, valset, EPOCHS_FAST)
model_c = None
if RUN_FINETUNE:
    model_c = train_mode('C', make_resnet_finetune, trainset, valset, EPOCHS_FINETUNE)
else:
    print('Mode C skipped. Set RUN_FINETUNE=True to compare differential learning rates.')

#%% Part 6 — Learning curves and validation-based choice
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for key, (_, train_accs, val_accs, losses) in results.items():
    epochs = range(1, len(val_accs) + 1)
    axes[0].plot(epochs, val_accs, 'o-', label=key)
    axes[1].plot(epochs, losses, 'o-', label=key)
axes[0].set(title='Validation accuracy', xlabel='Epoch', ylabel='Accuracy (%)')
axes[1].set(title='Training loss', xlabel='Epoch', ylabel='Cross entropy')
for ax in axes:
    ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.show()
print('\nMode summary (restored BEST validation checkpoints):')
print(f"{'Mode':<6} {'Trainable params':>18} {'Best val acc':>14} {'Best epoch':>12} {'Epochs run':>12}")
for key, (model, _, val_accs, _) in results.items():
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    best_epoch = val_accs.index(max(val_accs)) + 1
    print(f'{key:<6} {trainable:>18,} {max(val_accs):>13.1f}% {best_epoch:>12} {len(val_accs):>12}')
if not RUN_FINETUNE:
    print('C: not run; use an instructor-prepared run or enable RUN_FINETUNE.')
print('Timing includes training and validation; frozen-backbone forward passes still cost compute.')
selected_key = max(results, key=lambda key: max(results[key][2]))
print('Selected using best validation accuracy:', selected_key)
print('Small demo results have substantial sampling/training uncertainty.')

#%% Part 7 — Explore VALIDATION images; do not inspect the official test set
feature_model = model_c if model_c is not None else model_b
def show_resnet_features(val_index=0, resnet_layer='layer1'):
    model = feature_model
    model.eval()
    img, label = valset[val_index]
    activation = {}
    hook = getattr(model, resnet_layer).register_forward_hook(
        lambda module, inp, output: activation.update(out=output.detach().cpu()))
    try:
        with torch.no_grad():
            model(img.unsqueeze(0).to(device))
    finally:
        hook.remove()
    feat = activation['out'][0]
    fig, axes = plt.subplots(2, 8, figsize=(14, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(feat[i].numpy(), cmap='viridis'); ax.axis('off'); ax.set_title(f'ch {i}')
    plt.suptitle(f'Validation #{val_index}: {classes[label]}, {resnet_layer}, shape={tuple(feat.shape)}')
    plt.tight_layout(); plt.show()

#%% Part 8 — Compare predictions with paired validation examples
@torch.no_grad()
def compare_predictions(val_index=0):
    img_small, label = valset_small[val_index]
    img_resnet, _ = valset[val_index]
    fig, axes = plt.subplots(1, len(results) + 1, figsize=(4*(len(results)+1), 4))
    axes[0].imshow(np.clip(img_small.permute(1, 2, 0).numpy()*.5+.5, 0, 1))
    axes[0].set_title(f'Validation: {classes[label]}'); axes[0].axis('off')
    for ax, (key, result) in zip(axes[1:], results.items()):
        model = result[0]; model.eval()
        img = img_small if key == 'A' else img_resnet
        probs = model(img.unsqueeze(0).to(device)).softmax(1)[0].cpu().numpy()
        ax.bar(range(10), probs)
        ax.set_xticks(range(10), classes, rotation=45, ha='right', fontsize=7)
        ax.set_ylim(0, 1); ax.set_title(f'{key}: {classes[probs.argmax()]}')
    plt.tight_layout(); plt.show()
if ENABLE_WIDGETS:
    interact(show_resnet_features,
             val_index=IntSlider(min=0, max=len(valset)-1, continuous_update=False),
             resnet_layer=Dropdown(options=['layer1', 'layer2', 'layer3', 'layer4']))
    interact(compare_predictions,
             val_index=IntSlider(min=0, max=len(valset)-1, continuous_update=False))
else:
    show_resnet_features(); compare_predictions()

#%% Final evaluation — run once after all decisions, on the FULL official test set
# Keep this flag off while experimenting. After seeing this result, further
# tuning would require a new untouched evaluation set for an unbiased estimate.
def final_test_selected():
    transform = transform_small_eval if selected_key == 'A' else transform_eval
    official_test = datasets.CIFAR10(rootfolder, train=False, download=True, transform=transform)
    score = accuracy(results[selected_key][0], loader(official_test))
    print(f'Final official test accuracy, selected mode {selected_key}: {score:.2f}% '
          f'(n={len(official_test):,})')
    return score
if RUN_FINAL_TEST:
    final_test_selected()
else:
    print('Official test evaluation skipped; call final_test_selected() after fixing all choices.')
