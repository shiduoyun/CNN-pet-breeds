# DATA 37000 — Final project: When does fine-tuning help?
Autumn 2026 · Neural networks final project

**Due:** Dec 9 (Wed)    
**Team size:** Individual or pairs. Pairs must submit one joint zip and include a brief contribution statement in their `.md` report (who did what). Pairs are held to a higher standard.
**Deliverables:** Code `.py` file, results `.ipynb` file, and report `.md` file, all zipped. Rename the zip file as `d370-final-[lastname]-[firstname]-[opt-teammates].zip` and submit on Canvas. 

## Research question

When you adapt an ImageNet-pretrained CNN to identify pet breeds, does partial fine-tuning improve predictions enough to justify its training cost? Use a controlled comparison and explain what you find.

## Dataset and starter path

Use [Oxford-IIIT Pet from the University of Oxford](https://www.robots.ox.ac.uk/~vgg/data/pets/). The download is about 800 MB and includes breed labels. The official development split contains about 100 images per breed before the training/validation split. You can download the image and annotation archives from Oxford or use [Torchvision’s dataset loader](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.OxfordIIITPet.html):

```python
from torchvision.datasets import OxfordIIITPet
import os
# set your rootfolder accordingly
rootfolder = f"..{os.sep}data{os.sep}bigdata"
os.makedirs(rootfolder, exist_ok=True)

development = OxfordIIITPet(
    root=rootfolder, split="trainval", target_types="category", download=True
)
# Instantiate split="test" for final evaluation once choices are locked.
```

Use six breeds by default: Abyssinian, Bengal, Persian, Beagle, Pug, and Samoyed. Confirm their names against the dataset’s class list and remap the selected labels to 0–5 consistently. Use all available images for those breeds in the official development split. Within each breed, split approximately 80% for training and 20% for validation using a fixed seed. Expect roughly 80 training and 20 validation images per breed; report actual counts. Create separate dataset instances for training and validation if their transforms differ, and use the same split indices across models. Save the indices and class mapping. For final evaluation, use all official test images belonging to those same six breeds. If compute is limited, choose a smaller fixed training subset per breed before running the comparison, and keep the validation and test sets intact.

## Required experiment

1. Adapt Lab 7a to a six-class ResNet18. Train only its replacement head for a short warm-up (suggested one epoch). Save the checkpoint after the shared warm-up.
2. Start two runs from that checkpoint. In the **frozen baseline**, continue training only the head. In the **fine-tuning condition**, unfreeze layer4 and use a lower learning rate for it (e.g. 0.0001 for layer4 and 0.001 for the head). Keep frozen BatchNorm statistics fixed in both conditions.
3. Use the same train/validation images, preprocessing, head LR, and number of additional epochs (train until validation accuracy plateaus for 2 consecutive epochs, minimum 5 epochs) in both runs. Record your device, seed, settings, and elapsed time. Choose checkpoints using validation results. Lock your choices before evaluating both selected checkpoints on the official test set.
4. Report validation learning curves and final test accuracy and macro-F1 for each model, along with training time and trainable parameter counts. Include a confusion matrix for your selected model and analyze three errors using labeled validation or final test examples. If fewer than three are available, report that and supplement with low-confidence correct predictions. Compare the models on the same test examples. Discuss one source of uncertainty and one next experiment.
5. Include a **paired Grad-CAM comparison** for two images using the selected frozen and fine-tuned checkpoints. Choose at least one image that either model misclassifies. If the models disagree on any available examples, include one disagreement. If neither model makes an error on the evaluated examples, use a low-confidence correct prediction and report the absence of errors. Show the input crop, true label, both predictions, and both heatmaps. For each image use the **same target class** (for example, the true breed) and the same layer and display settings in both models. Use the Lab 7b method with a hook on ResNet18’s `layer4`. Keep the input differentiable for the frozen model and run both models in evaluation mode with gradients enabled. Describe changes or similarities in the highlighted regions, and explain one limit on what the maps tell you about the errors.
6. Use one small extension to investigate a question. Examples include comparing fixed versus scheduled learning rates, changing training set size, or using patch occlusion to check a pattern suggested by Grad-CAM. For training extensions, use validation data to compare settings and specify any final test comparisons before viewing test results. Explain what changed and what you held fixed.

A well-explained negative or inconclusive result can earn full credit. GPU use and training a CNN from scratch are optional.

## What to submit on Canvas

- A report (suggested 3–5 pages, figures included) covering the question, protocol, results, error analysis, extension, and limitations.
- Runnable code or an executed notebook, plus a README with the download instructions, environment, command or execution order, seed, and how to reproduce the split and metrics. Include result tables and figures. Leave dataset archives and large model weights out of the submission.
- Cite the dataset, pretrained model, borrowed code, and any AI assistance. Explain and verify your own work in accordance with the syllabus.

## Rubric (100 points)

| Criterion | Points |
|---|---:|
| Research question, dataset description, and reproducible splits | 20 |
| Correct implementation and controlled frozen/fine-tuning comparison | 25 |
| Validation-based selection and held-out test evaluation | 20 |
| Error analysis, paired Grad-CAM, extension, and limitations | 25 |
| Clear report and reproducible submission | 10 |
