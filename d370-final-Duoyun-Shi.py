# %% [markdown]
# # When does partial fine-tuning help?
# DATA 37000 · Oxford-IIIT Pet breed classification
#
# Terminal: python3 d370-final-Duoyun-Shi.py --root data --download --seed 370 --device cpu
# Interactive: run the cells from top to bottom after editing the settings below.
# Sections I through VI implement the experiments from Labs 7a and 7b.
# Section VI also records the occlusion checks of Abyssinian_212 and a BatchNorm check (see the report).
# The Results cells at the end rebuild every table and figure in the report from the files this run saves.

# %% Imports
import argparse
import builtins
import hashlib
import json
import random
from math import comb
from pathlib import Path
from time import perf_counter
from tempfile import mkdtemp
from PIL import Image
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import OxfordIIITPet
from torchvision.models import ResNet18_Weights, resnet18

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

INTERACTIVE = "get_ipython" in globals() or "get_ipython" in vars(builtins)
if INTERACTIVE:
    from IPython.display import display, Image as ShowImage
else:
    def display(table):
        print(table.to_string() if hasattr(table, "to_string") else table, "\n")

# %%
# Study settings
root = Path("data")
seed = 370
download = True
runs_dir = Path("runs")
manifest_export = None
device_choice = "cpu"  # The archived comparison used CPU. None picks CUDA, then MPS, then CPU.
batch_size = 16

BREEDS = ("Abyssinian", "Bengal", "Persian", "Beagle", "Pug", "Samoyed")
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


# Terminal runs accept flags. Interactive kernels use the settings above.
if __name__ == "__main__" and not INTERACTIVE:
    parser = argparse.ArgumentParser(description="Train and evaluate the six-breed comparison.")
    parser.add_argument("--root", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=370)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--runs-dir", type=Path, default=runs_dir, help="Parent directory for new runs.")
    parser.add_argument("--manifest", type=Path, help="Also export the split to a new file.")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"),
                        help="Force a device. The archived comparison used cpu.")
    args = parser.parse_args()
    root, seed, device_choice = args.root, args.seed, args.device
    download, runs_dir, manifest_export = args.download, args.runs_dir, args.manifest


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
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pet_transform(training=False):
    steps = [transforms.Resize(224)]
    if training:
        steps.extend([transforms.RandomHorizontalFlip(), transforms.RandomCrop(224, padding=16)])
    else:
        steps.append(transforms.CenterCrop(224))
    return transforms.Compose([*steps, transforms.ToTensor(),
                               transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def development_loaders(root, manifest, batch_size=16):
    """Call afresh with the same manifest for each branch to replay shuffling."""
    mapping = {int(k): v for k, v in manifest["source_to_target"].items()}
    loaders = []
    for split in ("train", "validation"):
        dataset = OxfordIIITPet(root, split="trainval", target_types="category",
                               transform=pet_transform(training=split == "train"), target_transform=mapping.__getitem__)
        subset = torch.utils.data.Subset(dataset, manifest[split])
        loaders.append(DataLoader(subset, batch_size=batch_size, shuffle=split == "train",
                                  generator=torch.Generator().manual_seed(manifest["seed"])))
    return tuple(loaders)


# %% 
# Prepare data and inspect breed counts
if __name__ == "__main__":
    manifest = prepare_development(root, seed, download)
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix=f"seed-{seed}-", dir=runs_dir))
    print(f"Run directory: {run_dir.resolve()}", flush=True)
    split_json = json.dumps(manifest, indent=2) + "\n"
    (run_dir / "split_manifest.json").write_text(split_json)
    if manifest_export is not None:
        manifest_export.parent.mkdir(parents=True, exist_ok=True)
        with manifest_export.open("x") as output:
            output.write(split_json)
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
    device = device_choice or ("cuda" if torch.cuda.is_available() else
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

    warmup_path = run_dir / "state" / "shared_warmup.pt"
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
            # Replay the same random flips and crops for both branches each epoch.
            torch.manual_seed(loaders[0].generator.initial_seed() + epoch)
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
               "checkpoints": {}}
    for name, run in results.items():
        path = folder / f"{name}_best.pt"
        choices["checkpoints"][name] = dict(epoch=run["best_epoch"], file=path.name,
                                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (folder / "selection.json").write_text(json.dumps(choices, indent=2) + "\n")
    return choices


# %% IV. Report validation curves, final test scores and errors
def save_branch_results(results, manifest, batch_size, warmup_path, device):
    for result in results.values():
        result["elapsed_seconds"] = sum(row["elapsed_seconds"] for row in result["epochs"])
    report = dict(device=str(device), seed=manifest["seed"], batch_size=batch_size,
                  training_transform=str(pet_transform(training=True)),
                  evaluation_transform=str(pet_transform()), branches=results)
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
def evaluate_test(root, manifest, models, device, folder, batch_size=16):
    dataset = OxfordIIITPet(root, split="test", transform=pet_transform())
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
    prep = pet_transform()
    for row in review + [r for r in paired if r not in review]:
        stem = row["image"]
        with Image.open(directory / f"{stem}.jpg") as source:
            x = prep(source.convert("RGB")).unsqueeze(0).to(device)
        crop = to_pil_image((x[0].cpu() * torch.tensor(IMAGENET_STD)[:, None, None]
                             + torch.tensor(IMAGENET_MEAN)[:, None, None]).clamp(0, 1))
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


# %% VI. Extension: does the spotted fabric in Abyssinian_212 matter?
def inspect_test_cases(root, models, folder, device):
    """Record post-hoc image diagnostics using the locked checkpoints."""
    directory = root / "oxford-iiit-pet" / "images"
    paired = json.loads((folder / "cases.json").read_text())["paired"]
    maps = {}
    for stem in paired:
        with Image.open(directory / f"{stem}.jpg") as source:
            x = pet_transform()(source.convert("RGB")).unsqueeze(0).to(device)
        breed = [name.casefold() for name in BREEDS].index(stem.rsplit("_", 1)[0].casefold())
        maps[stem] = {name: grad_cam(model, x, breed).cpu().tolist()
                      for name, model in models.items()}

    # Coordinates are on the 224-pixel evaluation crop, with the upper left as origin.
    with Image.open(directory / "Abyssinian_212.jpg") as source:
        original = pet_transform()(source.convert("RGB")).to(device)
    conditions = {"original": original}
    for region, left in (("fabric", 8), ("floor", 152)):
        masked = original.clone()
        masked[:, 200:224, left:left + 64] = 0
        conditions[region] = masked
    logits = {}
    with torch.no_grad():
        for name, model in models.items():
            scores = model(torch.stack(list(conditions.values()))).cpu().tolist()
            logits[name] = dict(zip(conditions, scores))
    (folder / "case_diagnostics.json").write_text(json.dumps(
        {"paired_maps": maps, "occlusion_212_logits": logits}, indent=2))


def occlusion_sweep_212(root, models, folder, device, patch=32):
    """Grad-CAM for Bengal and a 7 x 7 occlusion sweep on Abyssinian_212.

    Each 32 x 32 patch matches one layer4 cell. Setting normalized pixels to 0
    fills the patch with the ImageNet mean color.
    """
    with Image.open(root / "oxford-iiit-pet" / "images" / "Abyssinian_212.jpg") as source:
        x = pet_transform()(source.convert("RGB")).to(device)
    abyssinian, bengal = BREEDS.index("Abyssinian"), BREEDS.index("Bengal")
    grid = x.shape[-1] // patch
    batch = [x]
    for row in range(grid):
        for col in range(grid):
            masked = x.clone()
            masked[:, row * patch:(row + 1) * patch, col * patch:(col + 1) * patch] = 0
            batch.append(masked)
    batch = torch.stack(batch)
    sweep = {}
    for name, model in models.items():
        with torch.no_grad():
            logits = model(batch).cpu()
        margin = logits[:, abyssinian] - logits[:, bengal]
        sweep[name] = dict(original_margin=margin[0].item(),
                           margin_change=(margin[1:] - margin[0]).view(grid, grid).tolist(),
                           predictions=logits[1:].argmax(1).view(grid, grid).tolist(),
                           bengal_cam=grad_cam(model, x[None], bengal).cpu().tolist(),
                           abyssinian_cam=grad_cam(model, x[None], abyssinian).cpu().tolist())
    (folder / "occlusion_212_sweep.json").write_text(json.dumps(
        {"patch": patch, "fill": "ImageNet mean (0 after normalization)", "models": sweep}, indent=2))


def check_frozen_batchnorm(folder):
    """Compare BatchNorm running statistics in each checkpoint with the ImageNet weights."""
    reference = resnet18(weights=WEIGHTS).state_dict()
    layers = sorted({k.rsplit(".", 1)[0] for k in reference if k.endswith("running_mean")})
    report = {"batchnorm_layers": len(layers), "checkpoints": {}}
    for name in ("shared_warmup", "frozen_best", "fine_tuned_best"):
        weights = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True)
        differences = {layer: max((weights[f"{layer}.{s}"] - reference[f"{layer}.{s}"]).abs().max().item()
                                  for s in ("running_mean", "running_var")) for layer in layers}
        report["checkpoints"][name] = dict(
            changed_layers=[layer for layer, d in differences.items() if d > 0],
            max_difference_outside_layer4=max(d for layer, d in differences.items()
                                              if not layer.startswith("layer4")),
            max_difference_in_layer4=max(d for layer, d in differences.items()
                                         if layer.startswith("layer4")))
    (folder / "batchnorm_check.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def finish_experiment(root, manifest, results, folder, device, batch_size=16):
    choices = lock_selection(results, folder)
    models = load_selected(folder, choices, device)
    rows = evaluate_test(root, manifest, models, device, folder, batch_size)
    save_case_images(root, rows, models, choices["primary"], device, folder)
    inspect_test_cases(root, models, folder, device)
    occlusion_sweep_212(root, models, folder, device)
    check_frozen_batchnorm(folder)


if __name__ == "__main__":
    finish_experiment(root, manifest, results, warmup_path.parent, device, batch_size)


# %% [markdown]
# # Results
# The cells below read the files this run just saved under `run_dir` and rebuild the
# tables and the figures used in the report. Figures are written to `run_dir / "figures"`.

# %% Results setup
def read_state(name):
    return json.loads((run_dir / "state" / name).read_text())


def show(fig, name):
    path = run_dir / "figures" / name
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    if INTERACTIVE:
        display(ShowImage(filename=str(path), width=760))
    else:
        print(f"Saved {path}")


if __name__ == "__main__":
    breeds = manifest["classes"]
    metrics = read_state("branch_metrics.json")
    branches = metrics["branches"]
    model_names = list(branches)
    names = {"frozen": "Frozen head-only", "fine_tuned": "Fine-tuned layer4"}
    colors = ["#185987", "#b54e20"]
    primary = read_state("selection.json")["primary"]

# %% [markdown]
# ## Results I. Protocol: data and shared warm-up
# The warm-up and both training branches use Lab 7a's random horizontal flips and padded
# random crops. Both branches replay the same augmentation draws each epoch. Validation,
# test and Grad-CAM use deterministic center crops.

# %%
if __name__ == "__main__":
    assert set(manifest["train"]).isdisjoint(manifest["validation"])
    display(pd.DataFrame(manifest["counts"]).T)
    print("Split seed:", manifest["seed"])
    print("Device:", metrics["device"], "| Batch size:", metrics["batch_size"])
    print("Training preprocessing:", metrics["training_transform"])
    print("Evaluation preprocessing:", metrics["evaluation_transform"])

# %% [markdown]
# ## Results II. Protocol: frozen and fine-tuned branches

# %%
if __name__ == "__main__":
    display(pd.DataFrame([{"Model": names[n], "Trainable parameters": branches[n]["trainable_parameters"],
                           "Learning rates": str(branches[n]["learning_rates"])} for n in model_names]))

# %%
# Were the frozen BatchNorm statistics actually unchanged?
# Each checkpoint's running mean and variance are compared with the ImageNet weights.
if __name__ == "__main__":
    bn = read_state("batchnorm_check.json")
    display(pd.DataFrame([{"Checkpoint": k, "BatchNorm layers changed": len(v["changed_layers"]),
                           "Max |difference| outside layer4": v["max_difference_outside_layer4"],
                           "Max |difference| in layer4": v["max_difference_in_layer4"]}
                          for k, v in bn["checkpoints"].items()]))
    print("BatchNorm layers in ResNet-18:", bn["batchnorm_layers"])

# %% [markdown]
# ## Results III. Protocol: validation curves and checkpoint selection

# %%
if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(6.8, 3))
    for n, color, style in zip(model_names, colors, ["o-", "s--"]):
        run = branches[n]
        epochs = run["epochs"]
        ax.plot([e["epoch"] for e in epochs], [100*e["validation_accuracy"] for e in epochs],
                style, color=color, label=names[n])
        ax.scatter(run["best_epoch"], 100*run["best_accuracy"], facecolors="none",
                   edgecolors="black", s=145, zorder=5)
    ax.set(xlabel="Additional epoch after warm-up", ylabel="Validation accuracy (%)",
           title="Earliest best checkpoint circled for each branch")
    ax.legend()
    show(fig, "validation.png")
    print("Primary model selected on validation:", names[primary])

# %% [markdown]
# ## Results IV. Results and error analysis on the test set

# %%
if __name__ == "__main__":
    rows = read_state("test_predictions.json")
    y = np.array([r["true"] for r in rows])
    assert len({r["image"] for r in rows}) == len(y)
    cms, correct, table = {}, {}, []
    for n in model_names:
        pred = np.array([r[n]["pred"] for r in rows])
        cm = np.zeros((len(breeds), len(breeds)), dtype=int)
        np.add.at(cm, (y, pred), 1)
        cms[n] = cm
        correct[n] = pred == y
        f1 = 2*cm.diagonal()/(cm.sum(axis=0)+cm.sum(axis=1))
        table.append({"Model": names[n], "Test correct": int((pred==y).sum()),
                      "Test n": len(y), "Accuracy (%)": 100*(pred==y).mean(),
                      "Macro-F1": f1.mean(), "Seconds after warm-up": branches[n]["elapsed_seconds"]})
    display(pd.DataFrame(table).round(4))
    print("Fine-tuning corrected", int((~correct["frozen"] & correct["fine_tuned"]).sum()),
          "and introduced", int((correct["frozen"] & ~correct["fine_tuned"]).sum()), "errors.")

# %%
# Paired significance and per-breed scores
if __name__ == "__main__":
    fixed = int((~correct["frozen"] & correct["fine_tuned"]).sum())
    broken = int((correct["frozen"] & ~correct["fine_tuned"]).sum())
    discordant = fixed + broken
    p_mcnemar = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(fixed, broken) + 1)) / 2**discordant)
    print(f"Fine-tuning fixed {fixed} and broke {broken} photos. Exact McNemar two-sided p = {p_mcnemar:.2f}")
    per_breed = {names[n]: 2*cms[n].diagonal()/(cms[n].sum(axis=0)+cms[n].sum(axis=1)) for n in model_names}
    display(pd.DataFrame(per_breed, index=breeds).round(3))

# %%
# All errors of each model by true and predicted breed
if __name__ == "__main__":
    table = []
    for n in model_names:
        for r in rows:
            if r[n]["pred"] != r["true"]:
                table.append({"Model": names[n], "True": breeds[r["true"]], "Predicted": breeds[r[n]["pred"]]})
    errors_by_pair = pd.DataFrame(table).value_counts().rename("Errors").reset_index()
    display(errors_by_pair.pivot_table(index=["True", "Predicted"], columns="Model", values="Errors", fill_value=0))

# %%
if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    cm = cms[primary]
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", color="white" if v>cm.max()/2 else "black")
    ax.set(xticks=range(6), xticklabels=breeds, yticks=range(6), yticklabels=breeds,
           xlabel="Predicted breed", ylabel="True breed", title="Official test images · counts")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    show(fig, "confusion.png")

# %%
if __name__ == "__main__":
    lookup = {r["image"]: r for r in rows}
    cases = read_state("cases.json")
    fig, axes = plt.subplots(1, 3, figsize=(8, 3))
    for ax, stem in zip(axes, cases["review"]):
        r = lookup[stem]
        ax.imshow(plt.imread(run_dir / "state" / f"{stem}_crop.png"))
        ax.set_title(f"{stem}\n{breeds[r['true']]} → {breeds[r[primary]['pred']]}", fontsize=9)
        ax.axis("off")
    show(fig, "errors.png")

# %%
# Confidence behind the three reviewed errors
if __name__ == "__main__":
    table = []
    for stem in cases["review"]:
        r = lookup[stem]
        for n in model_names:
            p = r[n]["probabilities"]
            table.append({"Image": stem, "Model": names[n], "Predicts": breeds[r[n]["pred"]],
                          "P(predicted)": p[r[n]["pred"]], "P(true breed)": p[r["true"]]})
    display(pd.DataFrame(table).round(3))

# %% [markdown]
# ## Results V. Error analysis: paired Grad-CAM
# Red marks stronger positive evidence for the labeled breed. Both overlays in a row share a scale.

# %%
if __name__ == "__main__":
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.4))
    for i, stem in enumerate(cases["paired"]):
        r = lookup[stem]
        for j, key in enumerate(["crop"] + model_names):
            ax = axes[i, j]
            ax.imshow(plt.imread(run_dir / "state" / f"{stem}_{key}.png"))
            title = (f"{stem}\nTrue/target: {breeds[r['true']]}" if j == 0 else
                     f"{names[key]}\nPredicts {breeds[r[key]['pred']]}")
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    show(fig, "gradcam.png")

# %%
# Per-map normalization and simple statistics for the paired Grad-CAMs
if __name__ == "__main__":
    diag = read_state("case_diagnostics.json")
    stats = []
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.4))
    for i, stem in enumerate(cases["paired"]):
        maps = {n: np.array(diag["paired_maps"][stem][n]) for n in model_names}
        crop = plt.imread(run_dir / "state" / f"{stem}_crop.png")
        axes[i, 0].imshow(crop)
        axes[i, 0].set_title(f"{stem}\nTrue/target: {breeds[lookup[stem]['true']]}", fontsize=9)
        for j, n in enumerate(model_names, 1):
            axes[i, j].imshow(crop)
            axes[i, j].imshow(maps[n] / maps[n].max(), extent=(0, 224, 224, 0), cmap="Reds",
                              alpha=0.55, interpolation="bilinear", vmin=0, vmax=1)
            axes[i, j].set_title(f"{names[n]}\n(own maximum = {maps[n].max():.2f})", fontsize=9)
        for ax in axes[i]:
            ax.axis("off")
        f, t = maps["frozen"], maps["fine_tuned"]
        stats.append({"Image": stem,
                      "Peak cell frozen": tuple(int(v) for v in np.unravel_index(f.argmax(), f.shape)),
                      "Peak cell fine-tuned": tuple(int(v) for v in np.unravel_index(t.argmax(), t.shape)),
                      "Peak value frozen": f.max(), "Peak value fine-tuned": t.max(),
                      "Correlation of maps": np.corrcoef(f.ravel(), t.ravel())[0, 1],
                      "Outer-ring share frozen": 1 - f[1:-1, 1:-1].sum() / f.sum(),
                      "Outer-ring share fine-tuned": 1 - t[1:-1, 1:-1].sum() / t.sum()})
    fig.tight_layout()
    show(fig, "gradcam_own_scale.png")
    display(pd.DataFrame(stats).round(2))

# %% [markdown]
# ## Results VI. Extension: does the spotted fabric in Abyssinian_212 matter?
#
# Both models call this Abyssinian a Bengal, and a spotted fabric runs along the bottom of the crop.
# I covered a 64 × 24 pixel region over the left end of the fabric, and as a control a region of the
# same size over the floor, with the ImageNet mean color (zero after normalization). Most of the fabric
# stays visible. No retraining was involved. Both checkpoints and the crop stayed fixed. This
# single-image check was chosen after viewing test errors, so it is exploratory.

# %%
if __name__ == "__main__":
    occ = diag["occlusion_212_logits"]
    table = []
    for n in model_names:
        for cond, key in (("original", "original"), ("fabric covered", "fabric"), ("floor covered (control)", "floor")):
            s = occ[n][key]
            table.append({"Model": names[n], "Condition": cond, "Abyssinian score": s[0], "Bengal score": s[1],
                          "Abyssinian minus Bengal": s[0] - s[1], "Predicts": breeds[int(np.argmax(s))]})
    display(pd.DataFrame(table).round(2))
    crop = plt.imread(run_dir / "state" / "Abyssinian_212_crop.png")[..., :3]
    fill = np.array(IMAGENET_MEAN)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, (title, cols) in zip(axes, (("original", None), ("fabric covered", (8, 72)),
                                        ("floor covered (control)", (152, 216)))):
        img = crop.copy()
        if cols:
            img[200:224, cols[0]:cols[1]] = fill
        ax.imshow(img)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    show(fig, "occlusion_212.png")

# %% [markdown]
# ### Grad-CAM for Bengal and a 7 × 7 occlusion sweep on Abyssinian_212
# Each 32 × 32 patch corresponds to one cell of layer4's 7 × 7 grid and is filled with the ImageNet
# mean color. Red cells are patches whose removal moved the score toward Abyssinian, so they had
# supported Bengal. The color scale is shared by both rows. Crosses mark patches whose removal alone
# changed the prediction to Abyssinian. The black box in the first column is the 64 × 24 fabric patch
# from the table above. Cells are numbered (row, column) from the upper left, starting at 0.

# %%
if __name__ == "__main__":
    sweep = read_state("occlusion_212_sweep.json")
    patch = sweep["patch"]
    diverging = LinearSegmentedColormap.from_list("blue_gray_red", ["#185987", "#efefef", "#b54e20"])
    limit = max(np.abs(np.array(v["margin_change"])).max() for v in sweep["models"].values())
    fig, axes = plt.subplots(2, 3, figsize=(8.2, 5.4), layout="constrained")
    summary = []
    for i, n in enumerate(model_names):
        s = sweep["models"][n]
        cam, change = np.array(s["bengal_cam"]), np.array(s["margin_change"])
        flips = np.array(s["predictions"]) == breeds.index("Abyssinian")
        axes[i, 0].imshow(crop)
        axes[i, 0].add_patch(plt.Rectangle((8, 200), 64, 24, fill=False, edgecolor="black", lw=1.2))
        axes[i, 0].set_title(f"{names[n]}\nPredicts Bengal (margin {s['original_margin']:.2f})", fontsize=9)
        axes[i, 1].imshow(crop)
        axes[i, 1].imshow(cam / cam.max(), extent=(0, 224, 224, 0), cmap="Reds", alpha=0.55,
                          interpolation="bilinear", vmin=0, vmax=1)
        axes[i, 1].set_title("Grad-CAM, target Bengal\n(own maximum)", fontsize=9)
        axes[i, 2].imshow(crop)
        shown = axes[i, 2].imshow(change, extent=(0, 224, 224, 0), cmap=diverging, alpha=0.75,
                                  interpolation="nearest", norm=TwoSlopeNorm(0, -limit, limit))
        for r, c in np.argwhere(flips):
            axes[i, 2].text((c + .5) * patch, (r + .5) * patch, "×", ha="center", va="center", fontsize=11)
        axes[i, 2].set_title("Occlusion: change in\nAbyssinian − Bengal margin", fontsize=9)
        for ax in axes[i]:
            ax.axis("off")
        order = np.argsort(change.ravel())[::-1]
        summary.append({"Model": names[n], "Original margin": s["original_margin"],
                        "Bengal Grad-CAM peak cell": tuple(int(v) for v in np.unravel_index(cam.argmax(), cam.shape)),
                        "Largest occlusion effects (cell: change)": ", ".join(
                            f"{tuple(int(v) for v in np.unravel_index(k, change.shape))}: {change.ravel()[k]:+.2f}"
                            for k in order[:3]),
                        "Bottom-row share of positive effects": np.clip(change, 0, None)[-1].sum()
                                                                / np.clip(change, 0, None).sum(),
                        "Single patches that flip to Abyssinian": int(flips.sum()),
                        "Correlation of Bengal Grad-CAM with occlusion change":
                            np.corrcoef(cam.ravel(), change.ravel())[0, 1]})
    fig.colorbar(shown, ax=axes[:, 2], shrink=0.7, pad=0.02, label="Margin change when covered")
    show(fig, "occlusion_sweep_212.png")
    display(pd.DataFrame(summary).round(2).T)
