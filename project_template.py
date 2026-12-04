# %% [markdown]
# # When does partial fine-tuning help?
# DATA 37000 · Oxford-IIIT Pet breed classification
#
# Run the cells from top to bottom. The first data cell downloads the dataset
# if needed. Edit the settings before running it. Later cells provide space
# to implement the experiments from Labs 7a and 7b.

# %% Imports
import argparse
import builtins
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import OxfordIIITPet
from torchvision.models import ResNet18_Weights, resnet18

# %% 
# Study settings
root = Path("data")
seed = 370
download = True
manifest_path = Path("split_manifest.json")
batch_size = 32

BREEDS = ("Abyssinian", "Bengal", "Persian", "Beagle", "Pug", "Samoyed")
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


# Terminal runs accept flags. Interactive kernels use the settings above.
if __name__ == "__main__" and "get_ipython" not in globals() and "get_ipython" not in vars(builtins):
    parser = argparse.ArgumentParser(description="Prepare the six-breed development split.")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=370)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--manifest", type=Path, default=Path("split_manifest.json"))
    args = parser.parse_args()
    root, seed = args.root, args.seed
    download, manifest_path = args.download, args.manifest


# %% 
# Method for Stratified development split
def prepare_development(root, seed, download=False):
    """Return a deterministic, within-breed split in original dataset indices."""
    dataset = OxfordIIITPet(root, split="trainval", target_types="category",
                           download=download)
    canonical = {name.casefold(): i for i, name in enumerate(dataset.classes)}
    source_to_target = {canonical[name.casefold()]: i for i, name in enumerate(BREEDS)}
    groups = [[] for _ in BREEDS]
    # Read the official annotations in dataset order without decoding every image.
    # Verify that each filename agrees with the class name for its numeric label.
    annotations = Path(root) / "oxford-iiit-pet" / "annotations" / "trainval.txt"
    rows = annotations.read_text().splitlines()
    if len(rows) != len(dataset):
        raise ValueError("Development annotations and dataset lengths differ.")
    for index, row in enumerate(rows):
        stem, class_id, *_ = row.split()
        source = int(class_id) - 1
        expected = dataset.classes[source].replace(" ", "_").casefold()
        if stem.rsplit("_", 1)[0].casefold() != expected:
            raise ValueError(f"Breed label mismatch for {stem}")
        if source in source_to_target:
            groups[source_to_target[source]].append(index)

    rng = random.Random(seed)
    train, validation, counts = [], [], {}
    for breed, indices in zip(BREEDS, groups):
        rng.shuffle(indices)
        cut = round(0.8 * len(indices))
        if not 0 < cut < len(indices):
            raise ValueError(f"Insufficient development images for {breed}")
        train.extend(indices[:cut])
        validation.extend(indices[cut:])
        counts[breed] = {"train": cut, "validation": len(indices) - cut}
    return dict(seed=seed, classes=list(BREEDS), source_to_target=source_to_target,
                train=train, validation=validation, counts=counts)


# %% 
# Method for Image preprocessing and data loaders
def development_loaders(root, manifest, batch_size=32):
    """Call afresh with the same manifest for each branch to replay shuffling."""
    mapping = {int(k): v for k, v in manifest["source_to_target"].items()}
    preprocess = WEIGHTS.transforms()
    loaders = []
    for split in ("train", "validation"):
        dataset = OxfordIIITPet(root, split="trainval", target_types="category",
                               transform=preprocess, target_transform=mapping.__getitem__)
        subset = torch.utils.data.Subset(dataset, manifest[split])
        loaders.append(DataLoader(subset, batch_size=batch_size, shuffle=split == "train",
                                  generator=torch.Generator().manual_seed(manifest["seed"])))
    return tuple(loaders)


# %% 
# Prepare data and inspect breed counts
if __name__ == "__main__":
    manifest = prepare_development(root, seed, download)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    train_loader, validation_loader = development_loaders(root, manifest, batch_size)
    print(json.dumps(manifest["counts"], indent=2))


# %% 
# ResNet18 and trainable parameters
def configure_model(model, tune_layer4=False, head_lr=1e-3, layer_lr=1e-4):
    """Set trainability and create a fresh optimizer at the start of a phase."""
    model.requires_grad_(False)
    model.fc.requires_grad_(True)
    groups = [{"params": model.fc.parameters(), "lr": head_lr}]
    if tune_layer4:
        if not 0 < layer_lr < head_lr:
            raise ValueError("Use a smaller positive learning rate for layer4.")
        model.layer4.requires_grad_(True)
        groups.append({"params": model.layer4.parameters(), "lr": layer_lr})
    return torch.optim.Adam(groups)


def training_mode(model):
    """Call at the beginning of every training epoch, including warm-up."""
    model.train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not module.weight.requires_grad:
            module.eval()


def new_model():
    model = resnet18(weights=WEIGHTS)
    model.fc = nn.Linear(model.fc.in_features, len(BREEDS))
    return model


# %% 
# Paired Grad-CAM method
@torch.enable_grad()
def grad_cam(model, image, target):
    """Return one raw rectified layer4 map for a normalized single-image batch."""
    model.eval()
    activation = []
    hook = model.layer4.register_forward_hook(lambda m, args, out: activation.append(out))
    try:
        logits = model(image.detach().requires_grad_(True))
        features = activation[0]
        gradient, = torch.autograd.grad(logits[0, target], features)
        weights = gradient.mean(dim=(2, 3), keepdim=True)
        return (features * weights).sum(dim=1).relu().detach()[0]
    finally:
        hook.remove()


# %% 
# Shared warm-up
if __name__ == "__main__":
    random.seed(seed)
    torch.manual_seed(seed)
    model = new_model()
    optimizer = configure_model(model)
# Train the head for one epoch using cross-entropy and save the checkpoint.

# %% 
# Frozen and fine-tuned branches
# TODO: Restore the warm-up weights twice. Use configure_model() for each branch,
# enabling tune_layer4 only for fine-tuning. Recreate the loaders for each run.
# Call training_mode() each epoch. Validate in eval() mode with gradients off.
# Record device, elapsed time, trainable counts, loss and validation accuracy.
# Train both for the same number of additional epochs. After at least five,
# stop when both have gone two epochs without improving their best accuracy.
# Save each branch's earliest best checkpoint and plot validation curves.

# %% Extension and validation-based selection
# TODO: Specify one controlled extension. For training extensions compare settings
# on validation data. Lock checkpoints, primary model and test comparisons here.

# %% Final test evaluation and error analysis
# TODO: Evaluate both checkpoints on identical official test images using the
# saved label mapping. Record image IDs, labels, probabilities, accuracy and
# six-class macro-F1. Plot the selected model's confusion matrix and analyze
# three errors, supplementing with low-confidence correct cases if necessary.

# %% Paired Grad-CAM results
# TODO: Select two examples, including an error and a disagreement if available.
# If both models are error-free, include a low-confidence correct case.
# For each crop, use grad_cam() on both checkpoints with the same target class.
# Show the crop, both predictions and both maps with identical display settings.
