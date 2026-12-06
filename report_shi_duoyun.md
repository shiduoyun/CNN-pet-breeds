# What does fine-tuning buy for six pet breeds?

Duoyun Shi · DATA 37000 · Autumn 2026

Updating the last residual stage of ResNet18 gave three more correct answers on 598 official test photos. It also took about nine extra seconds. The two models disagreed on eleven photos, so the small difference in their totals hides several changes in both directions.

## I. Data and shared warm-up

The question was whether updating more of a pretrained network would improve breed recognition enough to justify the extra training. The Oxford-IIIT Pet development split supplied 100 images per selected breed. Within each breed, a seeded shuffle (370) assigned 80 images to training and 20 to validation. Both models saw the same 480 training images in the same order and the same 120 validation images. The saved manifest lists the original indices and the label mapping.

| Output label | Breed | Train | Validation | Official test |
|---:|---|---:|---:|---:|
| 0 | Abyssinian | 80 | 20 | 98 |
| 1 | Bengal | 80 | 20 | 100 |
| 2 | Persian | 80 | 20 | 100 |
| 3 | Beagle | 80 | 20 | 100 |
| 4 | Pug | 80 | 20 | 100 |
| 5 | Samoyed | 80 | 20 | 100 |

Torchvision's ImageNet weights determine the preprocessing: resize the shorter side to 256 pixels, center-crop to 224 × 224, and normalize each RGB channel. A new linear head maps 512 features to six breed scores. For one epoch, only that head trained, using cross-entropy, Adam, batches of 32 and a learning rate of 0.001. Both branches started from the resulting checkpoint.

## II. What changed between branches?

The frozen branch continued training the head. The fine-tuned branch also updated the last residual stage, layer4, at a learning rate of 0.0001. Both used fresh Adam optimizers and kept the head learning rate at 0.001. Frozen BatchNorm layers stayed in evaluation mode during training so their running statistics could not change. The models used evaluation mode with gradients off for validation.

## III. Checkpoint selection

Both branches trained for at least five additional epochs and stopped together once both had gone two epochs without a new best validation accuracy. The first epoch achieving each branch's maximum supplied its checkpoint. Both ran six epochs. The frozen branch reached 119/120 at epoch four. The fine-tuned branch reached 118/120 at epoch two and stayed there. The frozen model therefore became the primary model for the confusion matrix and error review. The saved selection file identifies both checkpoints by hash and specifies a paired comparison on the full six-breed test set. The color extension used only validation images.

![Validation accuracy](figures/validation.png)

## IV. Held-out results and error analysis

| Condition | Trainable parameters | Best validation | Test correct | Test accuracy | Test macro-F1 | Branch time |
|---|---:|---:|---:|---:|---:|---:|
| Frozen backbone | 3,078 | 99.17% | 584/598 | 97.66% | 0.9766 | 40.36 s |
| Fine-tuned layer4 | 8,396,806 | 98.33% | 587/598 | 98.16% | 0.9816 | 49.26 s |

Each branch time sums training and validation passes on Apple MPS, including data loading. The shared warm-up, model setup and file writes are outside that timer. The original run did not record a separate warm-up time. Both selected checkpoints were evaluated on CPU on identical test crops. Macro-F1 gives each breed equal weight by averaging the six class F1 scores.

Fine-tuning corrected seven frozen-model errors and introduced four, a net gain of 0.50 percentage points in accuracy and 0.0050 in macro-F1 for 8.91 extra seconds (22%). The validation and test sets ranked the models differently. Only one validation image separated them, and one image there is worth 0.83 percentage points.

![Frozen-model confusion matrix](figures/confusion.png)

Ten of the frozen model's fourteen errors were swaps between Abyssinian and Bengal: four in one direction and six in the other. The first three errors in annotation order are pictured below. All are labeled Abyssinian and predicted Bengal. This ordering illustrates one recurring confusion and overrepresents it relative to the whole test set.

![Three frozen-model errors, in annotation order](figures/errors.png)

- **Abyssinian_207.** The cat lies sideways with its face at the lower right and a white toy beside it. The pose leaves relatively little of the face visible. Fine-tuning corrected this case.
- **Abyssinian_215.** The face is upside down and brightly lit, while dark stripes are visible on a leg. The markings offer one plausible cue for the Bengal prediction. Both models made the same error.
- **Abyssinian_221.** The face is sharp, centered and fills the crop. Poor framing alone cannot account for all three errors. The darker forehead markings could be a shared visual cue. Only the frozen model missed this one.

## V. What changed in the heatmaps?

![Paired test Grad-CAMs](figures/gradcam.png)

Both rows target the true Abyssinian score, including when a model predicted Bengal. A forward hook captures layer4 activations. Following Lab 7b, spatially averaged gradients weight the channels, and a ReLU retains positive contributions. The input requires gradients even with frozen weights. Both models stay in evaluation mode. Within each row, both maps use the same maximum, bilinear upsampling and red overlay strength.

On **206**, both maps cover the face, although the fine-tuned overlay extends more strongly across the left cheek and muzzle. Those similar locations accompany opposite predictions. On **207**, the frozen overlay is faint on the shared scale. The fine-tuned map extends over the torso toward the head, and this time the fine-tuned prediction is correct. These maps describe contributions to one class score. They cannot establish which feature caused Bengal to outrank Abyssinian, and upsampling the coarse map cannot resolve individual coat markings.

## VI. Does color help identify the breed?

Each fixed model saw all 120 validation crops twice. For the second pass, luminance (0.299R + 0.587G + 0.114B) replaced each RGB channel before the same ImageNet normalization. Crop, checkpoint, class order and image order stayed fixed. This tests sensitivity to removing color at inference.

| Model | Color correct | Grayscale correct | Color mean probability of true breed | Grayscale mean |
|---|---:|---:|---:|---:|
| Frozen | 119/120 | 116/120 | 0.927 | 0.914 |
| Fine-tuned | 118/120 | 117/120 | 0.965 | 0.935 |

The frozen model lost two net correct Bengals (19 to 17 of 20) and one Persian (20 to 19). The fine-tuned model lost one net correct Persian. Its 20 Beagle predictions stayed correct even as mean true-breed probability fell from 0.991 to 0.924. Confidence and accuracy therefore give different views of the same change. Grayscale also changes backgrounds, so this comparison cannot isolate fur color. Only 20 validation photos represent each breed.

A next experiment would repeat the paired training with several predetermined development seeds and report the variation in the accuracy difference. That would show whether a three-image advantage is typical for this training procedure.

## Sources and assistance

- Parkhi et al., [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), for the images, annotations and official splits.
- He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), and [Torchvision ResNet18](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), for the architecture, IMAGENET1K_V1 weights and preprocessing.
- DATA 37000 Lab 7a, *Transfer Learning*, and Lab 7b, *Interpretability*, for head replacement, selective freezing and gradient-weighted activation maps. The comparison adapts these methods to six breeds, a shared warm-up and paired targets. See also Selvaraju et al., [Grad-CAM](https://arxiv.org/abs/1610.02391).
- OpenAI Codex assisted with code, experimental options, running the comparisons, notebook figures and report drafting. The student selected the color question. The checkpoint validation scores were reproduced by reloading both models, and the results notebook recalculates the test metrics from saved per-image predictions.
