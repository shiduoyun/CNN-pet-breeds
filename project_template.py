# %% [markdown]
# # When does partial fine-tuning help?
# DATA 37000 · Oxford-IIIT Pet breed classification
#
# Run the cells from top to bottom. The first data cell downloads the dataset
# if needed. Edit the settings before running it. Sections I through VI
# implement the experiments from Labs 7a and 7b.

# %% Imports
import argparse
import builtins
import hashlib
import json
import random
from pathlib import Path
from time import perf_counter
from PIL import Image
from torchvision.transforms.functional import to_pil_image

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


# %% I. Shared warm-up

if __name__ == "__main__":
    random.seed(seed)
    torch.manual_seed(seed)
    device = ("cuda" if torch.cuda.is_available() else
              "mps" if torch.backends.mps.is_available() else "cpu")
    model = new_model().to(device)
    optimizer = configure_model(model)
    criterion = nn.CrossEntropyLoss()
    warmup_start = perf_counter()
    training_mode(model)
    for images, labels in train_loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(images.to(device))
        loss = criterion(logits, labels.to(device))
        loss.backward()
        optimizer.step()

    warmup_path = Path("state/shared_warmup.pt")
    warmup_path.parent.mkdir(parents=True, exist_ok=True)
    loss.item()  # Wait for the last batch before reading the clock.
    warmup_seconds = perf_counter() - warmup_start
    torch.save(model.state_dict(), warmup_path)
    warmup_path.with_suffix(".json").write_text(json.dumps({"seconds": warmup_seconds}))
    print(f"Saved one-epoch warm-up checkpoint to {warmup_path}")

# %% II. Set up the frozen and fine-tuned models
def prepare_branches(root, manifest, batch_size, warmup_path, device):
    weights = torch.load(warmup_path, map_location="cpu", weights_only=True)
    runs, results = {}, {}
    for name in ("frozen", "fine_tuned"):
        model = resnet18(weights=None, num_classes=len(BREEDS))
        model.load_state_dict(weights)
        model.to(device)
        optimizer = configure_model(model, tune_layer4=(name == "fine_tuned"))
        loaders = development_loaders(root, manifest, batch_size)
        runs[name] = (model, optimizer, loaders)
        results[name] = dict(trainable_parameters=sum(p.numel() for p in model.parameters()
                                                       if p.requires_grad),
                             learning_rates=[g["lr"] for g in optimizer.param_groups],
                             best_epoch=0, epochs=[])
    return runs, results


if __name__ == "__main__":
    runs, results = prepare_branches(root, manifest, batch_size, warmup_path, device)


# %% III. Train both models fairly and select checkpoints on validation accuracy

def branch_epoch(model, optimizer, loaders, device):
    from time import perf_counter

    start = perf_counter()
    train, validation = loaders
    criterion = nn.CrossEntropyLoss()
    training_mode(model)
    train_loss = 0.0
    for images, labels in train:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images.to(device)), labels.to(device))
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * len(labels)

    model.eval()
    validation_loss = 0.0
    correct = 0
    with torch.no_grad():
        for images, labels in validation:
            labels = labels.to(device)
            logits = model(images.to(device))
            validation_loss += criterion(logits, labels).item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
    return dict(train_loss=train_loss / len(train.dataset),
                validation_loss=validation_loss / len(validation.dataset),
                validation_accuracy=correct / len(validation.dataset),
                elapsed_seconds=perf_counter() - start)


def train_paired_epochs(runs, results, warmup_path, device):
    epoch = 0
    while True:
        epoch += 1
        for name, (model, optimizer, loaders) in runs.items():
            result = results[name]
            metrics = branch_epoch(model, optimizer, loaders, device)
            result["epochs"].append(dict(epoch=epoch, **metrics))
            accuracy = metrics["validation_accuracy"]
            if accuracy > result.get("best_accuracy", -1):
                result.update(best_accuracy=accuracy, best_epoch=epoch)
                torch.save(model.state_dict(), warmup_path.with_name(f"{name}_best.pt"))
            print(f"{name} epoch {epoch}: validation accuracy {accuracy:.1%}", flush=True)
        if epoch >= 5 and all(epoch - r["best_epoch"] >= 2 for r in results.values()):
            break


if __name__ == "__main__":
    train_paired_epochs(runs, results, warmup_path, device)


def lock_selection(results, folder):
    """Fix the comparison using only development data."""
    primary = max(("frozen", "fine_tuned"), key=lambda name: results[name]["best_accuracy"])
    choices = {"primary": primary, "criterion": "Highest best validation accuracy; frozen wins a tie.",
               "test_comparison": "Both earliest best checkpoints on every eligible official test image.",
               "extension": "Color versus luminance-only validation crops. Compare accuracy and true-class probability by breed for both fixed models. No extension test comparison.", "checkpoints": {}}
    for name, run in results.items():
        path = folder / f"{name}_best.pt"
        choices["checkpoints"][name] = dict(epoch=run["best_epoch"], file=path.name,
                                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (folder / "selection.json").write_text(json.dumps(choices, indent=2) + "\n")
    return choices


# %% IV. Report validation curves, final test scores and errors
def save_branch_results(results, manifest, batch_size, warmup_path, device):
    import plotly.graph_objects as go

    figure = go.Figure()
    for name, result in results.items():
        history = result["epochs"]
        result["elapsed_seconds"] = sum(row["elapsed_seconds"] for row in history)
        figure.add_scatter(x=[row["epoch"] for row in history],
                           y=[100 * row["validation_accuracy"] for row in history],
                           mode="lines+markers", name=name.replace("_", " ").capitalize())
    figure.update_layout(xaxis_title="Epoch after warm-up", yaxis_title="Validation accuracy (%)")
    figure.write_html(warmup_path.with_name("validation_curves.html"))
    report = dict(device=str(device), seed=manifest["seed"], batch_size=batch_size,
                  branches=results)
    warmup_path.with_name("branch_metrics.json").write_text(json.dumps(report, indent=2) + "\n")


def train_branches(root, manifest, batch_size, warmup_path, device):
    """Run the paired experiment when calling the template from another script."""
    runs, results = prepare_branches(root, manifest, batch_size, warmup_path, device)
    train_paired_epochs(runs, results, warmup_path, device)
    save_branch_results(results, manifest, batch_size, warmup_path, device)


if __name__ == "__main__":
    save_branch_results(results, manifest, batch_size, warmup_path, device)


# Final test evaluation and error analysis
def load_selected(folder, choices, device):
    models = {}
    for name, info in choices["checkpoints"].items():
        path = folder / info["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"Checkpoint differs from selection: {name}")
        model = resnet18(weights=None, num_classes=len(BREEDS))
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.requires_grad_(False)
        models[name] = model.to(device).eval()
    return models


@torch.no_grad()
def evaluate_test(root, manifest, models, device, folder):
    dataset = OxfordIIITPet(root, split="test", transform=WEIGHTS.transforms())
    mapping = {int(k): v for k, v in manifest["source_to_target"].items()}
    annotations = root / "oxford-iiit-pet" / "annotations" / "test.txt"
    rows = []
    for index, line in enumerate(annotations.read_text().splitlines()):
        stem, class_id, *_ = line.split()
        source = int(class_id) - 1
        if source in mapping:
            rows.append(dict(index=index, image=stem, true=mapping[source]))
    loader = DataLoader(torch.utils.data.Subset(dataset, [r["index"] for r in rows]),
                        batch_size=batch_size)
    offset = 0
    for images, labels in loader:
        batch = rows[offset:offset + len(labels)]
        assert [mapping[y] for y in labels.tolist()] == [r["true"] for r in batch]
        images = images.to(device)
        for name, model in models.items():
            probabilities = model(images).softmax(1).cpu()
            for row, probs in zip(batch, probabilities):
                row[name] = dict(pred=int(probs.argmax()), probabilities=probs.tolist())
        offset += len(labels)
    (folder / "test_predictions.json").write_text(json.dumps(rows))
    return rows


# %% V. Paired Grad-CAM comparison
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


def select_cases(rows, primary):
    errors = [r for r in rows if r[primary]["pred"] != r["true"]]
    correct = sorted((r for r in rows if r[primary]["pred"] == r["true"]),
                     key=lambda r: max(r[primary]["probabilities"]))
    review = (errors + correct)[:3]
    disagreements = [r for r in rows if r["frozen"]["pred"] != r["fine_tuned"]["pred"]]
    any_error = [r for r in rows if any(r[n]["pred"] != r["true"] for n in ("frozen", "fine_tuned"))]
    paired = []
    for row in disagreements[:1] + any_error + correct:
        if row not in paired:
            paired.append(row)
        if len(paired) == 2:
            break
    return review, paired


def save_case_images(root, rows, models, primary, device, folder):
    review, paired = select_cases(rows, primary)
    directory = root / "oxford-iiit-pet" / "images"
    prep = WEIGHTS.transforms()
    for row in review + [r for r in paired if r not in review]:
        stem = row["image"]
        with Image.open(directory / f"{stem}.jpg") as source:
            x = prep(source.convert("RGB")).unsqueeze(0).to(device)
        crop = to_pil_image((x[0].cpu() * torch.tensor(prep.std)[:, None, None]
                             + torch.tensor(prep.mean)[:, None, None]).clamp(0, 1))
        crop.save(folder / f"{stem}_crop.png")
        if row in paired:
            maps = {name: grad_cam(model, x, row["true"]) for name, model in models.items()}
            maximum = max(m.max().item() for m in maps.values())
            for name, cam in maps.items():
                heat = nn.functional.interpolate(cam[None, None], size=x.shape[-2:],
                                                 mode="bilinear", align_corners=False)[0, 0]
                alpha = to_pil_image((0.75 * heat.cpu() / max(maximum, 1e-12)).clamp(0, 1))
                overlay = Image.composite(Image.new("RGB", crop.size, "red"), crop, alpha)
                overlay.save(folder / f"{stem}_{name}.png")
    cases = {"review": [r["image"] for r in review], "paired": [r["image"] for r in paired]}
    (folder / "cases.json").write_text(json.dumps(cases, indent=2))


# %% VI. Run one controlled extension
@torch.no_grad()
def evaluate_color(validation, indices, models, device, folder):
    """Remove chroma from each validation crop before ImageNet normalization."""
    prep = WEIGHTS.transforms()
    mean = torch.tensor(prep.mean).view(1, 3, 1, 1)
    std = torch.tensor(prep.std).view(1, 3, 1, 1)
    luminance = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    rows = []
    for color, labels in validation:
        rgb = color * std + mean
        gray = ((rgb * luminance).sum(dim=1, keepdim=True) - mean) / std
        batch = [dict(index=indices[len(rows) + i], true=y) for i, y in enumerate(labels.tolist())]
        for name, model in models.items():
            for condition, images in (("color", color), ("gray", gray)):
                probs = model(images.to(device)).softmax(1).cpu()
                for row, scores in zip(batch, probs):
                    row[f"{name}_{condition}"] = dict(pred=int(scores.argmax()),
                                                      true_probability=float(scores[row["true"]]))
        rows.extend(batch)
    (folder / "color_validation.json").write_text(json.dumps(rows))


def finish_experiment(root, manifest, results, folder, device):
    choices = lock_selection(results, folder)
    models = load_selected(folder, choices, device)
    _, validation = development_loaders(root, manifest, batch_size)
    evaluate_color(validation, manifest["validation"], models, device, folder)
    rows = evaluate_test(root, manifest, models, device, folder)
    save_case_images(root, rows, models, choices["primary"], device, folder)


if __name__ == "__main__":
    finish_experiment(root, manifest, results, warmup_path.parent, device)
