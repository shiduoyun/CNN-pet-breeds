# When does partial fine-tuning help?

The experiment compares training a six-class ResNet18 head with updating both the head and the final residual stage. Sections I–VI of `project_template.py` follow the assignment numbering.

## Reproduce the development comparison

Run the following from the project directory. The first run downloads Oxford-IIIT Pet and the Torchvision ImageNet weights. Keep the two data directories in the layout created by Torchvision.

```sh
python3 project_template.py --root data --download --seed 370
```

For subsequent runs with local data, omit `--download`. Running the script again writes a new split manifest, checkpoints and training log in the working directory. The recorded branches ran on Apple MPS. The script also supports CUDA and CPU. Accuracy can vary across devices, and elapsed time depends on the machine.

The local Python environment used for checkpoint verification is Python 3.12.1 (arm64), PyTorch 2.15.0, Torchvision 0.29.2, NumPy 2.5.4, Pillow 10.2.0 and Plotly 6.5.0.

## Inspect the evidence

- `split_manifest.json` gives the class order, original label mapping, indices and counts. Indices refer to the official trainval dataset in annotation-file order.
- `state/branch_metrics.json` records settings, epoch-level training and validation loss, validation accuracy, elapsed seconds, trainable counts and best epochs.
- `figures/validation.png` is included in the ZIP. Running the training script also creates `state/validation_curves.html` for interactive viewing. The horizontal axis counts additional epochs after the shared warm-up.
- `state/shared_warmup.pt`, `state/frozen_best.pt` and `state/fine_tuned_best.pt` are generated locally. Dataset archives and large weights are excluded from the course submission.

## Reproduce the final results

The same script also records the validation-based selection before comparing color versus grayscale on validation and evaluating both models on the official test images. It saves per-image predictions, selected crops and paired Grad-CAM overlays in `state/`. The archived training run used MPS; its saved checkpoints were subsequently evaluated on CPU. A fresh end-to-end run uses the selected training device throughout.

Open `results.ipynb` and run all cells from the project directory. With the supplied small result files, this works without downloading images or training. The notebook uses Python, NumPy, pandas, Matplotlib, IPython and Jupyter. It recomputes the per-model confusion matrices, accuracy, six-class macro-F1, paired wins/losses and grayscale summaries. Running the notebook also recreates the PNGs in `figures/`. The executed outputs can be read offline.

The selection file records the primary branch and checkpoint hashes. Predictions store original test indices, image names, remapped true labels, predicted labels and all six probabilities. The grayscale table uses the development indices in manifest order. In the review figures, red represents positive evidence for the labeled breed. Both maps in a row share a maximum.
