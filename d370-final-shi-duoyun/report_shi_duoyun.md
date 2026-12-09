# What does fine-tuning buy for six pet breeds?

Duoyun Shi · DATA 37000 · Autumn 2026

## Abstract

We adapted ResNet-18, an 18-layer neural network for classifying images, to recognize six pet breeds. Both models learned a new output layer that assigns a score to each breed. We tested whether also updating the final group of layers that extracts visual features was worth the extra training time. On 598 official test photos, this partial fine-tuning corrected 7 errors and introduced 4, raising accuracy from 97.66% to 98.16% for about 9 additional seconds of training and validation.

## I. Data and shared warm-up

ResNet-18 uses shortcut connections that carry visual features across groups of layers. Each group learns an adjustment to the features it receives. A model trained on ImageNet can reuse features such as edges and textures when learning to recognize pet breeds. [He et al., 2016](https://arxiv.org/abs/1512.03385)

This report aims to find out whether updating more of a pretrained network improves breed recognition enough to justify the extra training.

The Oxford-IIIT Pet development split supplied 100 images per selected breed. Within each breed, a seeded shuffle (370) assigned 80 images to training and 20 to validation. Both models saw the same 480 training images in the same order and the same 120 validation images. The saved manifest lists the original indices and the label mapping.

| Output label | Breed | Train | Validation | Official test |
|---:|---|---:|---:|---:|
| 0 | Abyssinian | 80 | 20 | 98 |
| 1 | Bengal | 80 | 20 | 100 |
| 2 | Persian | 80 | 20 | 100 |
| 3 | Beagle | 80 | 20 | 100 |
| 4 | Pug | 80 | 20 | 100 |
| 5 | Samoyed | 80 | 20 | 100 |

The starting model was Torchvision’s ResNet-18 with the pretrained weights `ResNet18_Weights.IMAGENET1K_V1`. Its original output layer assigned scores to 1,000 ImageNet categories. We replaced that layer with a new linear classifier, called the head, that maps the same 512 features to six breed scores. We used the preprocessing supplied with the weights: resize the shorter side to 256 pixels, center-crop to 224 × 224, and normalize each RGB channel. [Torchvision weight documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

During the warm-up ($E_{\mathrm{warm}}=1$ epoch), Adam updated only the head, with batch size $B=32$ and learning rate $\eta_{\mathrm{head}}=10^{-3}$. For a batch of $b$ photos, the cross-entropy loss was

$$
\mathcal{L}=-\frac{1}{b}\sum_{i=1}^{b}\log p_{i,y_i},
$$

where $y_i$ is the labeled breed of photo $i$ and $p_{i,y_i}$ is the probability the model assigned to that breed. Both branches started from the resulting checkpoint.

## II. What changed between branches?

The frozen branch continued training the head. The fine-tuned branch also updated the last residual stage, layer4, with learning rate $\eta_{\mathrm{layer4}}=10^{-4}$. Both used fresh Adam optimizers and kept the head learning rate at 0.001. Frozen BatchNorm layers stayed in evaluation mode during training so their running statistics could not change. The models used evaluation mode with gradients off for validation.

**Table 1. Trainable parameters and learning rates after the shared warm-up** (results notebook, Section II).

| Model | Trainable parameters | Head learning rate | Layer4 learning rate |
|---|---:|---:|---:|
| Frozen head-only | 3,078 | 0.001 | Frozen |
| Fine-tuned layer4 | 8,396,806 | 0.001 | 0.0001 |

The 3,078 trainable parameters in the frozen model are the 512 weights and 1 bias for each of 6 breed scores. As Table 1 shows, unfreezing layer4 adds 8,393,728 trainable parameters. The smaller learning rate lets these pretrained features adjust more gradually than the new head.

## III. Checkpoint selection

Once we had defined which weights each branch could update, we needed a common rule for choosing which epoch to evaluate. Selecting checkpoints by validation accuracy let us compare the strongest observed version of each branch while reserving the official test set for the final comparison.

Both branches trained for at least five additional epochs and stopped together once both had gone two epochs without a new best validation accuracy. The first epoch achieving each branch's maximum supplied its checkpoint. Both ran six epochs. The frozen branch reached 119/120 at epoch four. The fine-tuned branch reached 118/120 at epoch two and stayed there. The frozen model therefore became the primary model for the confusion matrix and error review. The saved selection file identifies both checkpoints by hash and specifies a paired comparison on the full six-breed test set. The later shelter-tagging analysis used only validation images.

![Validation accuracy](figures/validation.png)

## IV. Held-out results and error analysis

With both checkpoints fixed, we evaluated them on the same 598 official test photos to see whether the validation ranking carried over and which predictions changed.

| Condition | Trainable parameters | Best validation | Test correct | Test accuracy | Test macro-F1 | Branch time |
|---|---:|---:|---:|---:|---:|---:|
| Frozen backbone | 3,078 | 99.17% | 584/598 | 97.66% | 0.9766 | 40.36 s |
| Fine-tuned layer4 | 8,396,806 | 98.33% | 587/598 | 98.16% | 0.9816 | 49.26 s |

Each branch time sums training and validation passes on Apple MPS, including data loading. The shared warm-up, model setup and file writes are outside that timer. The original run did not record a separate warm-up time. Both selected checkpoints were evaluated on CPU on identical test crops. Macro-F1 gives each breed equal weight by averaging the 6 class F1 scores.

Fine-tuning corrected 7 frozen-model errors and introduced 4, a net gain of 0.50 percentage points in accuracy and 0.0050 in macro-F1 for 8.91 extra seconds (22%). The validation and test sets ranked the models differently. Only 1 validation image separated them, and 1 image there is worth 0.83 percentage points.

![Frozen-model confusion matrix](figures/confusion.png)

Of the frozen model’s 14 errors, 10 were Abyssinian–Bengal swaps. One way to tell the two breeds apart is to look at the cat’s sides. Bengals often have leopard-like spots or marbled markings, while an Abyssinian’s coat looks more uniform from a distance.

The model called 4 Abyssinians Bengal and 6 Bengals Abyssinian. To make case selection reproducible and avoid choosing photos for their appearance, we took the first 3 frozen-model errors in official annotation order. All 3 are Abyssinians predicted as Bengal. They show how the same confusion can arise across different poses, although this ordering overrepresents that breed pair.

![3 frozen-model errors, in annotation order](figures/errors.png)

- **Abyssinian_207.** The cat lies sideways with its face at the lower right and a white toy beside it. The pose leaves relatively little of the face visible. Fine-tuning corrected this case.
- **Abyssinian_215.** The face is upside down and brightly lit, while dark stripes are visible on a leg. The markings offer a plausible cue for the Bengal prediction. Both models made the same error.
- **Abyssinian_221.** The face is sharp, centered and fills the crop. Poor framing alone cannot account for all 3 errors. The darker forehead markings could be a shared visual cue. Only the frozen model missed this photo.

**What happened to the 6 Bengals called Abyssinian?** The frozen model ranked Bengal second on all 6. Fine-tuning moved Bengal into first place for 2 photos. On **Bengal_89**, a frontal close-up with dark forehead stripes, the frozen model was nearly split between Abyssinian (52%) and Bengal (47%). After fine-tuning, its Bengal score rose to 99%. On **Bengal_84**, the frozen model favored Abyssinian much more strongly (81%), yet fine-tuning also corrected it (64% Bengal). The other 4 photos (**Bengal_9, 34, 68, and 87**) remained Abyssinian predictions. They include a close side view outdoors (34) and a wider indoor view showing the cat’s striped front legs (87). The same error persisted across different views, and the predictions alone cannot tell us which markings the models used.

## V. What changed in the heatmaps?

![Paired test Grad-CAMs](figures/gradcam.png)

Both rows target the true Abyssinian score, including when a model predicted Bengal. A forward hook captures layer4 activations. Following Lab 7b, spatially averaged gradients weight the channels, and a ReLU retains positive contributions. The input requires gradients even with frozen weights. Both models stay in evaluation mode. Within each row, both maps use the same maximum, bilinear upsampling and red overlay strength.

On **206**, both maps cover the face, although the fine-tuned overlay extends more strongly across the left cheek and muzzle. Those similar locations accompany opposite predictions. On **207**, the frozen overlay is faint on the shared scale. The fine-tuned map extends over the torso toward the head, and this time the fine-tuned prediction is correct. These maps describe contributions to one class score. They cannot establish which feature caused Bengal to outrank Abyssinian, and upsampling the coarse map cannot resolve individual coat markings.

## VI. Would showing a photo under two breeds help someone find it?

Imagine searching a shelter website for “Bengal.” One of our validation photos shows a Bengal that both models guessed was Abyssinian first and Bengal second. If the shelter lists each photo under the first guess only, that cat is missing from the Bengal results. If the shelter lists it under both guesses, the same cat shows up in both searches. How many missing pets would that second guess bring into the right breed search, and how many unrelated photos would someone have to browse?

After observing the Abyssinian–Bengal confusion on the test set, I compared these two search rules on all 120 validation photos. Each photo had one known breed. The images, models and ranked guesses stayed fixed. Only the number of guesses used by the search filter changed.

| Out of 120 photos, how many appeared in a search for their true breed? | Search uses first guess | Search uses either guess |
|---|---:|---:|
| Frozen model | 119 | 120 |
| Fine-tuned model | 118 | 120 |

For the fine-tuned model, 118 photos were already in the right search. Adding a second breed kept them there and also listed each under an unrelated breed. The remaining 2 photos were Bengals. Both became findable under Bengal for the first time. The frozen model recovered 1 Bengal the same way. Neither model needed the second guess to find any pets from the other 5 breeds.

![Bengal search results among 120 validation photos. Using both guesses returns all 20 Bengals and 19 other pets with either model.](figures/second_tags.png)

The figure shows what a person would actually see in **one Bengal search**. With the fine-tuned model and one guess, all 18 results were Bengals. Using both guesses found the 2 missing Bengals, but the results page grew to 39 photos: 20 Bengals and 19 other pets. Both models produced the same counts under the two-guess rule. For this search, the choice of tagging rule made a bigger difference to what the owner had to browse than the choice of model.

These results apply to six known breeds and to the validation images used for checkpoint selection. A shelter could try offering a second tag only on uncertain photos and measure how many extra listings an owner must browse for each additional correct match. Identifying an individual animal would require a separate evaluation.

## When would I fine-tune?

My choice depends on what the model is supposed to do. For sorting photos by breed, nine extra seconds of training would be worth spending if the gain held up across runs. Here, fine-tuning fixed seven mistakes and introduced four. For someone searching for a lost dog, a correct breed label only narrows the search. I would measure how often the owner's actual dog appears among the first five suggested matches. That would require photos labeled by individual dog, which this experiment did not evaluate.

A clinical trial illustrates the same principle. Before testing a diabetic eye disease screening system, Abràmoff and colleagues set separate targets for detecting disease and for correctly clearing people without it. A missed case and an unnecessary referral have different consequences. For the lost-dog example, I would likewise decide what counts as a useful match before comparing training methods. [Abràmoff et al., 2018](https://doi.org/10.1038/s41746-018-0040-6)

A next experiment would repeat the paired training with several predetermined development seeds and report the variation in the accuracy difference. That would show whether a three-image advantage is typical for this training procedure.

## Sources and assistance

- Parkhi et al., [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), for the images, annotations and official splits.
- He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), and [Torchvision ResNet18](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), for the architecture, IMAGENET1K_V1 weights and preprocessing.
- DATA 37000 Lab 7a, *Transfer Learning*, and Lab 7b, *Interpretability*, for head replacement, selective freezing and gradient-weighted activation maps. The comparison adapts these methods to six breeds, a shared warm-up and paired targets. See also Selvaraju et al., [Grad-CAM](https://arxiv.org/abs/1610.02391).
- OpenAI Codex helped me organize the project files, write code, and outline the report. I formulated the research question, refined the code, wrote the report, and drew the final conclusions. 
