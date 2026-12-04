# Does fine-tuning the final residual block improve pet-breed classification?

[Author(s)] · DATA 37000 · Autumn 2026

<!-- Aim for 3–5 pages including figures. Replace bracketed prompts with evidence from your run and remove drafting notes. -->

## 1. Research question

We compare two ways to adapt an ImageNet-pretrained ResNet18 to six Oxford-IIIT Pet breeds. After an identical head-only warm-up, does updating the final residual block improve classification enough to justify the additional training time? [State your hypothesis, why you expect this effect, and what size of gain would matter for the observed cost.]

## 2. Data and experimental protocol

We used the official development split to construct a breed-stratified training and validation split with seed [seed]. [Describe the label mapping, preprocessing and split procedure. Identify the saved manifest. If training data were reduced, explain the sampling rule and distinguish available from used counts.]

| Breed | Remapped label | Training, n | Validation, n | Official test, n |
|---|---:|---:|---:|---:|
| Abyssinian | 0 | […] | […] | […] |
| Bengal | 1 | […] | […] | […] |
| Persian | 2 | […] | […] | […] |
| Beagle | 3 | […] | […] | […] |
| Pug | 4 | […] | […] | […] |
| Samoyed | 5 | […] | […] | […] |

[Identify pretrained weights, replacement head, optimizer, loss, batch size, device, and warm-up duration. Specify the shared checkpoint and which parameters and BatchNorm statistics could change in each branch. Give both learning rates, the common epoch budget, the two-epoch plateau rule after at least five additional epochs, and the checkpoint criterion and tie rule.]

[State which model you selected for detailed analysis and why, based on validation alone. Record when you locked the checkpoints and any planned extension test comparisons. Explain how you ensured both models saw the same official test images.]

## 3. Predictive performance and training cost

**Figure 1.** [Insert paired validation accuracy curves. Label both axes, distinguish warm-up from the additional epochs, and mark each selected checkpoint.]

| Condition | Additional epochs run | Selected epoch | Best validation accuracy (%) | Test accuracy (%) | Test macro-F1 (0–1) | Trainable parameters after warm-up | Branch time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen backbone | […] | […] | […] | […] | […] | […] | […] |
| Fine-tuned layer4 | […] | […] | […] | […] | […] | […] | […] |

[Define timing boundaries and give the shared warm-up time separately. Report the fine-tuned minus frozen accuracy difference in percentage points, the macro-F1 difference, and the additional training time. On the same test images, how often did fine-tuning correct a baseline error, and how often did it introduce one? Interpret the trade-off in light of your hypothesis.]

## 4. Errors and paired Grad-CAM analysis

**Figure 2.** [Insert the selected model’s six-class confusion matrix. Label true breeds on rows and predicted breeds on columns. State whether entries are counts or normalized values. Quantify one recurring confusion.]

| Image ID and split | True breed | Selected model prediction | Observation from the crop and plausible explanation |
|---|---|---|---|
| […] | […] | […] | […] |
| […] | […] | […] | […] |
| […] | […] | […] | […] |

[Analyze three labeled errors. If fewer exist, give the actual error count and complete the table with explicitly marked low-confidence correct predictions. Distinguish visible features from hypotheses about why the classifier erred.]

**Figure 3.** [Build a two-row panel, one row per image. Show the input crop, frozen-model overlay, and fine-tuned overlay. Label each row with its image ID, split, true breed, both predictions, and target class. Include a disagreement if available and at least one error if either model makes one. If both are error-free on the evaluated examples, state this and include a low-confidence correct case.]

[Specify the layer4 hook, fixed target class within each pair, evaluation mode, input gradients, and common scaling and overlay settings. For each image identify one region where attention appears similar or different. Explain one limit on inferring the cause of an error from these maps.]

## 5. Controlled extension

**Question.** [Pose one narrow question. For example, does masking a high-activation patch reduce the true-breed score more than masking an equally sized control patch?]

**Design.** [Specify what changed, what stayed fixed, which images or splits were used, the comparison metric, and the expected direction. For a training extension, compare settings on validation and identify any test comparison declared before test evaluation.]

**Finding.** [Give the measured outcome for each setting, the difference, and an interpretation. Explain whether the result supports your proposed mechanism and what else might explain it.]

## 6. Conclusion and limitations

[Answer the research question using the observed performance difference and training cost. Discuss one concrete source of uncertainty and how it affects the conclusion. Propose one next experiment that would reduce that uncertainty.]

## References and contributions

- **Dataset.** [Cite the Oxford-IIIT Pet dataset and its authors.]
- **Model and weights.** [Cite ResNet and the specific Torchvision ImageNet weights used.]
- **Methods and code.** [Cite Grad-CAM, Labs 7a and 7b, and any other adapted code. Identify the adaptations.]
- **AI assistance.** [Describe how these templates and any other AI assistance were used and how you verified the submitted work.]
- **For pairs.** [Name each author and summarize their contributions.]

<!-- Submission: include the completed .py, executed results .ipynb, report .md, tables and figures, and a README covering environment, download, commands, seed, split reproduction and metric reproduction. Exclude dataset archives and large weights. Use the zip filename specified in the assignment. -->
