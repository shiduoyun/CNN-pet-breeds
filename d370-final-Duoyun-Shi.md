# Frozen Features versus Partial Fine-Tuning of ResNet-18 on Six Oxford-IIIT Pet Breeds

Duoyun Shi · DATA 37000 · Autumn 2026

## Question and summary

An ImageNet-pretrained ResNet-18 already extracts features that can distinguish pet breeds. **Is it worth updating its last group of layers when a new output layer can learn from those features alone?** On 598 test photos, fine-tuning corrected nine errors and introduced seven. It took 47 more seconds of training and validation to classify two additional photos correctly. That difference is well within chance (exact McNemar p = 0.80). Most of the remaining errors in the selected model involved the same pair of breeds, Abyssinian and Bengal, and over half of all its errors were calls of Bengal. In one misclassified Abyssinian, Grad-CAM for the Bengal class peaked on a spotted fabric at the bottom of the photo. Covering only the left end of that fabric flipped both models to the correct breed. A 7 × 7 occlusion sweep confirmed the fabric as one source of Bengal evidence, but it found the cat’s own eyes and muzzle to be a second source of similar size, so the background is not the whole explanation.

## I. Protocol: data and shared warm-up

To measure what fine-tuning added, I gave both models the same photos and the same starting weights. The Oxford-IIIT Pet development split supplied 100 photos per breed. Using seed 370, I assigned 80 per breed to training and 20 to validation. Both branches saw the same 480 training photos in the same order and were evaluated on the same 120 validation photos. The saved split manifest records the original image indices and the six output labels.

| Output label | Breed | Train | Validation | Official test |
|---:|---|---:|---:|---:|
| 0 | Abyssinian | 80 | 20 | 98 |
| 1 | Bengal | 80 | 20 | 100 |
| 2 | Persian | 80 | 20 | 100 |
| 3 | Beagle | 80 | 20 | 100 |
| 4 | Pug | 80 | 20 | 100 |
| 5 | Samoyed | 80 | 20 | 100 |

For training, I followed Lab 7a. I resized each photo’s shorter side to 224 pixels, randomly flipped the image horizontally with probability 0.5, added 16 pixels of zero padding, and took a random 224 × 224 crop. I then converted the crop to a tensor and normalized the channels using ImageNet statistics. Both branches received the same random flips and crops in each epoch. Validation, testing and Grad-CAM used a fixed center crop after resizing, so both models saw exactly the same view of each animal.

Both branches also needed a common six-breed classifier. I started with Torchvision’s ResNet-18 and its `IMAGENET1K_V1` weights. I replaced the original 1,000-category output layer with a linear head that maps the same 512 features to six breed scores. [He et al., 2016](https://arxiv.org/abs/1512.03385) · [Torchvision weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

During the warm-up ($E_{\mathrm{warm}}=1$ epoch), Adam updated only the head, with batch size $B=16$ and learning rate $\eta_{\mathrm{head}}=10^{-3}$. For a batch of $b$ photos, the cross-entropy loss was

$$
\mathcal{L}=-\frac{1}{b}\sum_{i=1}^{b}\log p_{i,y_i},
$$

where $y_i$ is the labeled breed of photo $i$ and $p_{i,y_i}$ is the probability the model assigned to that breed. Both branches started from the resulting checkpoint.

**Table 0. Settings shared by both branches.** Everything below was identical across branches except the trainable layers in Section II.

| Setting | Value |
|---|---|
| Seed, split and shuffling | 370 (`random`, `torch`, and the per-epoch replay `seed + epoch`) |
| Optimizer, batch size | Adam, 16 |
| Loss | Cross-entropy |
| Head learning rate | 0.001 (both branches) |
| Stopping rule | At least 5 epochs after warm-up, stop when both branches have gone 2 epochs without a new best validation accuracy (9 epochs in this run) |
| Device | CPU for training and evaluation |
| Software | Python 3.12.1 (arm64), PyTorch 2.15.0, Torchvision 0.29.2 |

## II. Protocol: frozen and fine-tuned branches

The frozen branch continued training the head. The fine-tuned branch also updated the last residual stage, layer4, with learning rate $\eta_{\mathrm{layer4}}=10^{-4}$. Both used fresh Adam optimizers and kept the head learning rate at 0.001. Frozen BatchNorm layers stayed in evaluation mode during training so their running statistics could not change. I checked this in the saved checkpoints. Compared with the ImageNet weights, the running means and variances of all 20 BatchNorm layers are identical in the warm-up and frozen checkpoints. In the fine-tuned checkpoint, only layer4’s five BatchNorm layers differ (largest absolute change 0.37). The models used evaluation mode with gradients off for validation. One consequence is that the branches differ in more than layer4’s weights: in the fine-tuned branch, layer4’s own BatchNorm layers are trainable and their running statistics update on the training photos, while every BatchNorm layer is fixed in the frozen branch. The comparison therefore measures “unfreeze layer4, including its normalization”, which is the condition the assignment defines, and I cannot separate the two effects.

**Table 1. Trainable parameters and learning rates after the shared warm-up** (results notebook, Section II).

| Model | Trainable parameters | Head learning rate | Layer4 learning rate |
|---|---:|---:|---:|
| Frozen head-only | 3,078 | 0.001 | Frozen |
| Fine-tuned layer4 | 8,396,806 | 0.001 | 0.0001 |

The 3,078 trainable parameters in the frozen model are the 512 weights and 1 bias for each of 6 breed scores. As Table 1 shows, unfreezing layer4 adds 8,393,728 trainable parameters. The smaller learning rate lets these pretrained features adjust more gradually than the new head.

## III. Protocol: validation curves and checkpoint selection

With the training images, starting weights and head learning rate held constant, I used the same rule to choose a checkpoint for each branch. Both trained for at least five additional epochs and stopped together once each had gone two epochs without a new best validation accuracy. I kept the first checkpoint to reach each branch’s maximum.

The frozen branch peaked first, with 118 of 120 validation photos correct at epoch four. The fine-tuned branch reached 120 of 120 at epoch seven. Training stopped after epoch nine. I selected the fine-tuned model for the error analysis and locked both checkpoints for the paired test comparison. The selection file records their hashes. Validation loss gives a warning that accuracy hides. The fine-tuned model’s training loss fell to 0.013–0.018 by epochs 7–9, but its validation loss rose from 0.016 at epoch 7 to 0.080 at epoch 9, while the frozen model’s two losses stayed close (0.051 and 0.056 at epoch 9). With 8.4 million trainable parameters and 480 training photos, the fine-tuned model was starting to overfit, and the plateau rule stopped it one epoch after its best validation accuracy.

![Validation accuracy](figures/validation.png)

## IV. Results and error analysis on the test set

Did the fine-tuned model’s two-photo validation lead carry over to the official test set? I scored both checkpoints on the same 598 test photos, which were held out from training and checkpoint selection.

| Condition | Trainable parameters | Best validation | Test correct | Test accuracy | Test macro-F1 | Branch time |
|---|---:|---:|---:|---:|---:|---:|
| Frozen backbone | 3,078 | 98.33% | 575/598 | 96.15% | 0.9616 | 211.13 s |
| Fine-tuned layer4 | 8,396,806 | 100.00% | 577/598 | 96.49% | 0.9649 | 257.67 s |

The fine-tuned model also finished two photos ahead on the test set. Comparing predictions photo by photo shows that fine-tuning corrected nine frozen-model errors and introduced seven. That raised accuracy by 0.33 percentage points (before rounding) and macro-F1 by 0.0033, with each breed weighted equally. The two models disagreed on 16 photos, and the exact two-sided McNemar test on those 16 gives p = 0.80, so the gap is indistinguishable from chance. One validation photo is worth 0.83 percentage points and one test photo 0.17, so differences of this size are within the noise of a single split. The gain cost 46.54 seconds, about 22% of the frozen branch’s runtime. Both times include data loading, training and validation on CPU and exclude the shared 19.25-second warm-up.

Per-breed F1 shows where the change happened. Fine-tuning raised Abyssinian from 0.911 to 0.928 and Bengal from 0.905 to 0.922, left Persian and Pug unchanged (0.964 and 0.995), and lowered Beagle (0.995 to 0.985) and Samoyed (1.000 to 0.995) slightly. That small net gain leaves a practical question. Which breeds would still be difficult to distinguish if I used the selected model?

![Selected fine-tuned model confusion matrix](figures/confusion.png)

The confusion matrix points to one breed pair. Of the fine-tuned model’s 21 errors, seven were Abyssinians called Bengal and four were Bengals called Abyssinian. The other ten show two further patterns. Bengal attracts errors from outside the pair as well: four Persians were called Bengal, so 11 of the 21 errors are wrong Bengal predictions. The model rarely confused cats with dogs or dogs with each other, but the three errors it did make in that direction (Bengal_20, pug_74 and samoyed_91) were all predicted as Beagle. The remaining three were confusions between Persian and Abyssinian. The frozen model shows the same structure: 10 Abyssinian→Bengal, 5 Bengal→Abyssinian, 5 Persian→Bengal, 2 Persian–Abyssinian confusions and 1 Pug→Beagle. A person looking at these photos could check the cat’s sides for the Bengal’s spots or marbled markings. An Abyssinian’s coat looks more uniform from a distance. How much of that cue is visible depends on the photo.

To examine the errors without choosing especially striking photos, I took the first three in official annotation order. All three are Abyssinians that both models called Bengal, so they illustrate the largest error type, not the range of errors described above. The probabilities show how confident each call was.

| Image | Frozen: P(Bengal), P(Abyssinian) | Fine-tuned: P(Bengal), P(Abyssinian) |
|---|---:|---:|
| Abyssinian_205 | 0.457, 0.438 | 0.595, 0.302 |
| Abyssinian_212 | 0.831, 0.135 | 0.602, 0.374 |
| Abyssinian_215 | 0.426, 0.249 | 0.685, 0.053 |

The frozen model was nearly undecided on 205 (0.457 versus 0.438) and the fine-tuned model was confidently wrong on 215. In 205 and 215 the gap is small enough that the other four breeds, or a slightly different crop, could change the call.

![First three errors of the selected fine-tuned model](figures/errors.png)

- **Abyssinian_205.** A red flower partly covers the cat’s muzzle, and the vase and flowers occupy much of the right side. The cat’s body is visible on the left. This image lets us compare the model’s response to a cluttered scene with the simpler background in 212.
- **Abyssinian_212.** The gray cat faces the camera with both eyes and ears visible, against a wooden floor. The same error occurs even with an unobstructed face. Along the bottom of the crop, however, a spotted or leopard-print fabric is visible, which is the kind of pattern a Bengal’s coat has. Section VI tests whether that fabric matters.
- **Abyssinian_215.** The face is upside down and brightly lit, and dark stripes are visible on a leg. The pose changes which markings are easiest to see.

## V. Error analysis: paired Grad-CAM

The clutter in photo 205 offers one possible explanation for its error, but the photo alone cannot tell us which regions contributed to the model’s score. I compared Grad-CAM maps for 205, which both models missed, and 206, which only the fine-tuned model got right. Using the true Abyssinian class as the target in both images lets me ask whether a stronger response in the cat’s face accompanies a correct prediction.

![Paired test Grad-CAMs](figures/gradcam.png)

A forward hook captures layer4 activations. Following Lab 7b, spatially averaged gradients weight the channels, and a ReLU retains positive contributions. The input requires gradients even with frozen weights. Both models stay in evaluation mode. Within each row, both maps use the same maximum, bilinear upsampling and red overlay strength.

The shared-maximum figure makes the frozen maps look faint, so I also plotted each map against its own maximum and computed simple statistics (7 × 7 maps).

![Same maps, each scaled to its own maximum](figures/gradcam_own_scale.png)

| Image | Peak cell (row, col), frozen / fine-tuned | Peak value, frozen / fine-tuned | Correlation of the two maps | Share of map in outer ring of cells, frozen / fine-tuned |
|---|---|---|---:|---|
| Abyssinian_206 | (5, 2) / (5, 2) | 0.09 / 0.25 | 0.79 | 0.37 / 0.42 |
| Abyssinian_205 | (1, 2) / (1, 2) | 0.05 / 0.16 | 0.77 | 0.42 / 0.42 |

The statistics change my first reading. The two models put their strongest response in the same cell on both images, and the maps correlate at 0.77–0.79. What differs mostly is magnitude: the fine-tuned peak is about three times higher. On 206, both maps cover the ears, eyes and cheeks, and on 205 both cover the head, with the fine-tuned map extending further down the cat’s body. In both models, 37–42% of the map falls on the outer ring of cells, which holds about half the image area, so neither map is concentrated on the face. Only the fine-tuned model predicted Abyssinian on 206, but the Grad-CAM target is the Abyssinian score alone. A stronger response for that class accompanied both a correct and a wrong prediction, because the prediction also depends on the other five scores. Each map is also a 7 × 7 grid, too coarse to resolve coat markings. It shows where the Abyssinian score drew on the image, not why the Bengal score was higher.

## VI. Extension: does the spotted fabric in Abyssinian_212 matter?

The maps in Section V targeted the true class, so they show where the Abyssinian score drew on the image, not where the Bengal evidence came from. For Abyssinian_212, the error with the visible spotted fabric, I first computed Grad-CAM with Bengal as the target, using the same layer4 hook. I then tested what that map suggested with patch occlusion. Patches were filled with the ImageNet mean color (zero after normalization). Both checkpoints, the crop and the preprocessing stayed fixed. The photo was chosen after viewing the test errors, so the analysis is exploratory and covers one photo.

**Targeted patch.** I covered a 64 × 24 pixel patch over the left end of the fabric and, as a control, a patch of the same size over the floor. The fabric runs along most of the bottom edge, so most of it stayed visible.

| Model | Condition | Abyssinian − Bengal score | Prediction |
|---|---|---:|---|
| Frozen | original | −1.81 | Bengal |
| Frozen | left end of fabric covered | +0.22 | Abyssinian |
| Frozen | floor covered (control) | −1.81 | Bengal |
| Fine-tuned | original | −0.48 | Bengal |
| Fine-tuned | left end of fabric covered | +2.72 | Abyssinian |
| Fine-tuned | floor covered (control) | −0.44 | Bengal |

Covering only part of the fabric moved the margin by about 2.0 points for the frozen model and 3.2 points for the fine-tuned model, and both predictions became Abyssinian. Covering the same area of floor changed the margin by 0.04 or less.

**Grad-CAM and a full sweep.** One patch cannot show whether the fabric is the main cue, so I also covered each cell of a 7 × 7 grid in turn. Each 32 × 32 patch lines up with one layer4 cell, and the result can be compared with the Grad-CAM map cell by cell.

![Bengal Grad-CAM and occlusion sweep for Abyssinian_212](figures/occlusion_sweep_212.png)

| | Frozen | Fine-tuned |
|---|---:|---:|
| Bengal Grad-CAM peak cell (row, col) | (5, 1) | (6, 1) |
| Three largest occlusion effects | (3, 3) +1.15, (6, 1) +1.07, (6, 2) +0.95 | (6, 1) +2.18, (3, 3) +2.09, (6, 2) +1.83 |
| Bottom row’s share of all positive effects | 51% | 45% |
| Single patches that flip the prediction | 0 of 49 | 11 of 49 |
| Correlation of Bengal Grad-CAM with occlusion effect | 0.28 | 0.49 |

For both models, Grad-CAM for Bengal peaked at the lower left, on and just above the fabric, and the bottom row of the sweep held about half of all the margin gained by covering a patch. The two methods agree that the fabric supplies Bengal evidence. They also show something the targeted patch missed. Covering cell (3, 3), on the cat’s eye and cheek, moved the margin about as much as covering the fabric. For the fine-tuned model, four of the 11 single patches that flipped the prediction lie on the eyes and muzzle. Cells over the forehead and ears had the opposite effect: covering them pushed both models further toward Bengal, so that region supported Abyssinian. Grad-CAM gave the face only a moderate weight (0.60 and 0.33 of each map’s maximum at cell (3, 3)), which is why the correlation is only 0.28–0.49. A gray patch also adds an edge the model has never seen in that place, so each effect mixes the removal of evidence with the effect of the patch itself.

On this photo, the fabric is one of two sources of Bengal evidence, not the whole explanation. Fine-tuning did not remove the dependence on it. The fine-tuned model’s margin moved more in every bottom-row cell, and because its original margin was smaller, more single patches were enough to flip it.

## Limitations

- **One run.** A single seed fixes the split, the initial head and the augmentation draws. The 9-versus-7 result and the validation ranking could change with another seed. The assignment’s next experiment would be to repeat the paired run for several preset seeds and report the spread of the accuracy difference. I did not do this.
- **Small evaluation sets.** The validation set has 120 photos (0.83 points each) and the test set 598 (0.17 points each). Differences of one or two photos are not evidence.
- **Confounded comparison.** The fine-tuned branch also updates layer4’s BatchNorm statistics, and it overfit toward the end of training (Section III).
- **One learning-rate setting.** I tried only the suggested 0.0001 for layer4 and 0.001 for the head, so the result does not describe fine-tuning in general.
- **Timing.** Branch times are single CPU measurements that include data loading and depend on whatever else the machine was doing, so the 47-second difference is approximate.
- **Interpretability.** Grad-CAM covers three photos and the occlusion analysis one, chosen after seeing the errors. The gray patches are themselves out of distribution. None of this generalizes beyond these photos.

## When would I fine-tune?

For breed classification, the extra 47 seconds is cheap, but this run does not show it buys anything: nine corrections and seven new errors (p = 0.80) give me no basis for predicting that the gain would repeat. I would choose several seeds in advance, repeat the paired experiment for each, and check how often fine-tuning comes out ahead and by how many photos. I would also check the fabric result on additional Abyssinian photos with patterned backgrounds.

For a lost-dog search, I would first change what I measure. A search rule that catches more true matches can also make an owner browse many more photos. Abràmoff and colleagues faced a related choice in diabetic eye screening, where missed cases and unnecessary referrals have different consequences. For a shelter, I would ask how often an owner’s actual dog appears among the first five suggested matches. Answering that question would require photos labeled by individual dog. [Abràmoff et al., 2018](https://doi.org/10.1038/s41746-018-0040-6)

## Sources and assistance

- Parkhi et al., [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/), for the images, annotations and official splits.
- He et al., [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385), and [Torchvision ResNet18](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), for the architecture, IMAGENET1K_V1 weights and preprocessing.
- DATA 37000 Lab 7a, *Transfer Learning*, and Lab 7b, *Interpretability*, for head replacement, selective freezing and gradient-weighted activation maps. The comparison adapts these methods to six breeds, a shared warm-up and paired targets. See also Selvaraju et al., [Grad-CAM](https://arxiv.org/abs/1610.02391).
- The README lists the files and the commands for reproducing the split and every number above.
- OpenAI Codex helped me organize the project files, write code, and outline the report. Claude (Anthropic) helped me revise the report and add the significance test, per-breed scores, Grad-CAM statistics, the error breakdown, the BatchNorm check, the Bengal Grad-CAM for Abyssinian_212 and the 7 × 7 occlusion sweep to the code and results notebook. I formulated the research question, refined the code, wrote the report, checked every number against the saved results, and drew the final conclusions.
