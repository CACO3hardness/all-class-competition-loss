# All-Class Competition Loss in Lightweight Fine-Grained Point-Cloud Recognition

Xianning Zhao1,*, Haoyuan Tang1, Liang Qiao1

1 School of Information Science and Engineering, Lanzhou University,
Lanzhou 730000, Gansu, China

* Corresponding author: Xianning Zhao, School of Information Science and Engineering, Lanzhou University, Lanzhou 730000, Gansu, China. Email: zhxianning@lzu.edu.cn

## Abstract

Fine-grained point-cloud classifiers can rank sibling classes accurately yet
lose those decisions when all categories compete. We introduce all-class
competition loss, a same-object, same-metric comparison between balanced
accuracy restricted to a diagnostic class pair and full 33-class accuracy, and
use it to construct a reproducible diagnostic benchmark for lightweight
recognition. Across PointNet++ and the Dynamic Graph Convolutional Neural
Network (DGCNN), three seeds, an internal test and an official held-out test,
pair-restricted balanced accuracy ranged from 88.5% to 89.2%, whereas full
33-class pair balanced accuracy ranged from 73.5% to 74.0%. The resulting loss
was 14.7 to 15.4 percentage points. Pairwise AUC of approximately 0.97 shows
that strong evidence was available before the all-class decision. A
class-balanced decomposition attributed 18.3% to 18.9% of pair-object decisions
to classes outside the pair; 80.1% to 81.1% of those decisions recovered the
true class under the restricted decision. The 16 diagnostic pairs produced a
more conservative estimate than approximately 81% to 84% of all 528 pairs. An
independent FG3D Car protocol reproduced a 16.1 to 16.4 point loss across 13
validation-selected directions. Matched-cost controls established ordinary seed
aggregation as the reproducible accuracy reference; random and
confusion-targeted conditional heads did not add stable accuracy. The benchmark
separates missing pairwise evidence from unstable use of available evidence
under all-class competition and provides a concrete evaluation target for
lightweight fine-grained 3D recognition.

**Keywords:** point-cloud recognition; fine-grained 3D classification;
sibling-class confusion; diagnostic benchmark; all-class decision; lightweight
neural networks

## 1. Introduction

Fine-grained point-cloud recognition supports lightweight 3D perception in
robotic manipulation, digital-twin systems and category-level product
inspection. In these settings, reliability depends on semantically close
categories remaining distinguishable across seeds and model families, including
when every class competes in a single output. Sibling confusion compresses the
separation among visually and geometrically related categories and produces
concentrated errors even when the broader object class is recognized correctly
[1-5].

Recent methods address sibling confusion by enriching local representations,
introducing category-aware hierarchies, adding auxiliary objectives or using
prototype-based decisions [4-10]. These designs primarily strengthen the
representation or supervision supplied to the classifier. Their evaluation
usually reports whether the complete design improves a target metric, leaving a
more specific mechanism question open: does the classifier lack pairwise
evidence, or does it fail to use available evidence when all classes compete?
The distinction determines whether a new encoder, auxiliary branch or
decision-layer correction is the appropriate design response. It is especially
important for lightweight models, where every additional branch and forward
pass carries a direct deployment cost.

We answer this question by holding the object set and metric fixed while
changing only the competing class set. Restricted pair balanced accuracy uses
the two diagnostic classes in the decision. Full 33-class pair balanced
accuracy uses the original output over all classes. Their difference defines
all-class competition loss. Threshold-free pair AUC and a classifier-input
probe establish whether pairwise evidence is available before that decision.
The resulting benchmark spans PointNet++, DGCNN, Chair and Car, with
cross-seed confirmation, a held-out false discovery rate (FDR) audit and
matched-cost intervention controls.

The benchmark measures a 14.7 to 15.4 percentage-point competition loss,
despite pairwise AUC near 0.97. Class-balanced decomposition links most of the
loss to decisions assigned outside the diagnostic pair that recover the true
class when the pair becomes the candidate set. The pattern persists across
three seeds, two architectures, internal and official held-out tests, and
reproduces on FG3D Car. This paper makes three contributions:

- all-class competition loss as a same-object, same-metric diagnostic, together
  with a class-balanced decomposition of recoverable and unrecoverable errors;
- a cross-seed, cross-architecture and cross-category benchmark of recurrent
  sibling confusion, supported by held-out FDR and dependence-robust analyses;
- a matched-cost evaluation principle that separates gains from ordinary seed
  aggregation from the effect of a targeted decision structure.

Together, these contributions locate a reproducible decision-level bottleneck
and provide a common test for confusion-aware and calibration-based designs.

## 2. Related Work

### 2.1 Lightweight point-cloud classification

Point-cloud classifiers must represent irregular local geometry while remaining
deployable under strict parameter and inference budgets. PointNet-family
architectures aggregate shared point features through symmetric pooling
[11,12], whereas graph-based models construct
dynamic local neighborhoods and model edge features across multiple stages
[13]. Lightweight variants have improved local aggregation,
sampling, and feature reuse for object classification and segmentation
[14], and residual MLP designs show that competitive recognition can be
obtained without sophisticated local geometric extractors [15]. Surveys of
point-cloud learning place these families within a broader progression from
point-based aggregation to convolution, graph and transformer representations
[2]. These architectures provide
strong general object representations, and the present study treats them as
representative lightweight decision systems rather than as competing
classification backbones.

### 2.2 Sibling confusion and decision structure

Fine-grained 3D recognition introduces additional difficulty when categories
share global shape and differ through local structure. Existing approaches
address sibling confusion by strengthening local representations, introducing
category-aware hierarchies, adding auxiliary classification objectives, or
using prototype-based decisions
[3-5]. Hierarchy-aware objectives further distinguish semantically severe
errors from other mistakes [8], and recent FG3D methods bring transformer
encoding and spatial-feature point interaction into this setting [9,10].
Recent work on
category confusion in fine-grained visual classification explicitly introduces
confusion-aware learning [5]. Prototype-based 3D methods similarly
replace or augment the final linear decision with class-descriptive
representations [6,7].

These methods expand the representation and decision design space. Their
evaluation commonly compares a new structure with a single deterministic
backbone, which answers whether the complete design improves a target metric.
The diagnostic question considered here operates one level earlier: does the
original model already expose sufficient pairwise evidence, and at which stage
does the all-class decision lose it? This question provides a mechanism-level
criterion for choosing among representation, hierarchy, auxiliary, and
prototype-based designs.

### 2.3 Evidence diagnostics and matched-cost evaluation

Linear probing is widely used to measure whether a representation exposes
information relevant to a target variable [16]. In
classification, threshold-free pair AUC and fixed decision accuracy measure
different properties. AUC can establish that pairwise ranking information is
available, but it cannot by itself quantify errors caused by competing classes.
A same-metric comparison therefore restricts the decision to the two classes
and then evaluates the full output on the same objects. Calibration research
shows that accurate ranking does not ensure probability estimates
representative of correctness likelihood [17], while logit adjustment makes the
complete class competition an explicit decision variable [18].

Ensemble evaluation adds a second control requirement. Multi-seed aggregation
can improve performance without introducing a new decision mechanism, and the
gain grows with model count and seed diversity [19].
Consequently, an auxiliary objective or confusion-aware head should be
compared with an ensemble that uses the same number of models and comparable
inference cost. The matched-cost protocol used here separates reproducible
aggregation gains from the contribution of the tested head.

## 3. Methods

### 3.1 Frozen evaluation design

The study uses FG3D Chair with 33 fine-grained classes. The official training
partition is divided once into 7,786 training objects, 1,669 validation
objects, and 1,669 internal test objects using a fixed, stratified,
object-level split. Model selection uses training and validation data only.
The 1,930 official test objects are reserved as a delayed held-out test after
the model checkpoints, probe regularization, and diagnostic criteria are fixed.

PointNet++ single-scale grouping (SSG) and DGCNN are each trained from scratch
with seeds 0, 1, and 2. Both architectures use 1,024 points, the same
augmentation family, cosine learning-rate scheduling, and validation macro-F1
for checkpoint selection. All confusion analyses are defined relative to the
original FG3D labels. The two-backbone design holds the representation families
fixed while varying seeds, partitions, confusion structure, and category, which
isolates the decision behaviour targeted by the diagnostic.

### 3.2 Stable directed confusion

For a true class i, a predicted class j, a training seed s, and the set D_i of
test objects with label i, the directed confusion rate is

\[
r_{i \rightarrow j}^{(s)}
=
\frac{1}{|\mathcal{D}_i|}
\sum_{n \in \mathcal{D}_i}
\mathbf{1}[\hat{y}_n^{(s)}=j].
\]

A direction is retained as internally stable when its true class has at least
20 objects, the three-seed mean rate is at least 5%, every seed reaches 3%,
and at least two seeds reach 5%. Cross-architecture agreement is measured with
Spearman correlation over all eligible directed rates and with the overlap of
the top 20 directions.

Directions meeting the internal criterion are frozen before held-out
confirmation. On the official held-out test, a one-sided binomial test
evaluates the worst seed against the null hypothesis that the directed
confusion rate equals 5%. The worst seed is the seed with the largest observed
rate and therefore the weakest evidence against the null. Benjamini-Hochberg
(BH) correction is applied across the 28 architecture-direction tests. The BH
analysis is the prespecified procedure. Because tests share objects and
training seeds, we also apply Benjamini-Yekutieli (BY) correction, which is
valid under arbitrary dependence, as a conservative sensitivity analysis.
Finally, an object-level max-statistic bootstrap resamples one shared object
set and recomputes all 28 architecture-direction worst-seed rates in each of
5,000 replicates. The maximum statistic across the 28 tests provides a
family-wise adjusted p value that preserves dependence from shared objects and
training seeds.

### 3.3 Pairwise evidence and all-class competition loss

For a class pair with indices i and j, the pairwise margin for object n is
\(z_{n,j}-z_{n,i}\). A positive margin ranks class j above class i, which is
used as the positive score for AUC. AUC is a supporting measurement of whether
the original classifier exposes pairwise ranking information. A balanced
linear probe on the classifier-input feature provides an independent
representation-level measurement. The probe is fitted on training objects, its
regularization is selected on validation objects, and each held-out test is
evaluated once.

All-class competition is measured with the same class-balanced decision metric
under two candidate sets. Restricted pair balanced accuracy uses only the two
classes in the diagnostic pair:

\[
\mathrm{RBA}_{i,j}
=
\frac{1}{2}
\left(
\frac{1}{|\mathcal{D}_i|}
\sum_{n\in\mathcal{D}_i}
\mathbf{1}\left[
\arg\max_{k\in\{i,j\}} z_{n,k}=i
\right]
+
\frac{1}{|\mathcal{D}_j|}
\sum_{n\in\mathcal{D}_j}
\mathbf{1}\left[
\arg\max_{k\in\{i,j\}} z_{n,k}=j
\right]
\right).
\]

Full pair balanced accuracy applies the same expression to the original
argmax over all 33 classes. The seed superscript is omitted because each
endpoint is computed for each seed and then averaged over the three seeds.
All-class competition loss is

\[
\mathrm{CL}_{i,j}
=
\mathrm{RBA}_{i,j}
-
\mathrm{FBA}_{i,j}.
\]

This difference changes only the set of competing classes. We report the
zero-margin pair decision and a pair-specific threshold selected on the
validation split to distinguish threshold effects from all-class competition.
Full pair errors are decomposed with identical class weights into direct
sibling substitution, predictions assigned to one of the other 31 classes that
recover the true class under the restricted decision, and predictions outside
the pair that remain wrong under the restricted decision. We also evaluate
restricted and full decisions for all 528 class pairs.

### 3.4 Matched-cost intervention control

To evaluate whether a conditional decision objective contributes beyond
ordinary seed diversity, we compared six ordinary PointNet++ models with a
six-model mixed ensemble containing three ordinary models and three models
with a fixed random three-class conditional head. The three-class group
contained rex, straight and vertical_back. Each model received the same
training split, augmentation, optimization budget, and checkpoint-selection
rule. Predictions were combined by object-level probability averaging. The
conditional model shared the PointNet++ backbone and added one linear group
head with 7,967 parameters, a 0.48% increase over the ordinary model. The extra
linear projection performs 7,936 multiply-additions and 31 bias additions per
object. The point encoder and its forward computation are unchanged. The group
was fixed in a pre-existing control configuration and was not selected from
held-out outcomes. The original random-draw seed was not retained; the frozen
group configuration and all model outputs are supplied.

We also trained a confusion-targeted conditional head using two class groups
derived from the seven Benjamini-Hochberg directions:
`{armchair, ball, captain, longue, morris, easy}` and
`{dining, ladder_back, straight}`. The remaining 24 classes were singletons.
The targeted head used the same backbone, optimization budget, three seeds and
ensemble rules as the random head. Its 26-group linear head added 6,682
parameters and required 6,656 multiply-additions and 26 bias additions per
object.

The primary performance endpoints are overall accuracy, macro-F1, and balanced
accuracy. Paired object bootstrap resampling estimated the uncertainty of
model-count-matched differences. Fixes counted objects corrected by the mixed
ensemble and harms counted objects that became incorrect. An alternative
seed-subset analysis evaluated whether the effect depended on a particular
ordinary-seed combination. Pair-level restricted and full accuracies were also
computed for the three ensembles.

### 3.5 Reproducibility scope

All model checkpoints, frozen split manifests, prediction files, probe
definitions, bootstrap settings, and figure-generation scripts are retained.
The internal test is used for mechanism analysis; the official held-out test
is evaluated once after protocol freeze. Complete seed-level metrics, pair-level
evidence tables and source data are provided in the Supplemental Material. All figures
were generated using Python 3 and Matplotlib.

### 3.6 FG3D Car cross-category confirmation

We used a separate FG3D Car protocol with 5,958 training objects, 1,052
validation objects and 1,315 official-test objects. PointNet++ and DGCNN were
trained with five seeds under the same learning rate, scheduler, augmentation
and checkpoint-selection rules. Candidate directed confusions were selected on
Car validation using the Chair stability rule. Directions shared by both
architectures were frozen and evaluated once on the Car official test. The same
restricted and full pair balanced accuracies were computed for each direction.

## 4. Results

### 4.1 A controlled split isolates stable model behaviour

We constructed a frozen object-level evaluation protocol from the official
FG3D Chair training partition, comprising 7,786 training objects, 1,669
validation objects, and 1,669 internal test objects. The 1,930 official test
objects were reserved for one delayed held-out evaluation after the models and probe
selection rules had been fixed. PointNet++ SSG and DGCNN were each trained
from scratch with three independent seeds under the same input, augmentation,
optimization, and checkpoint-selection protocol.
The complete frozen protocol and seed-level performance are summarized in
Figure 1 and Tables 1-2.

[[FIG:1]]

[[TABLE:1]]

[[TABLE:2]]

On the internal test set, PointNet++ achieved 78.65% overall accuracy (OA),
0.7185 macro-F1, and 68.96% balanced accuracy. DGCNN achieved 79.49% OA,
0.6999 macro-F1, and 66.54% balanced accuracy. The architectures therefore
provide complementary views of the task: DGCNN improves overall accuracy,
whereas PointNet++ improves class-balanced performance. The held-out evaluation
preserved this complementary pattern, with 77.08% and 77.74% OA,
respectively.

### 4.2 Stable sibling confusion is shared across architectures

Within each architecture, we defined a stable directed confusion as a
class-to-class error that exceeded a fixed rate criterion in at least two of
three seeds. PointNet++ produced 25 stable directions and DGCNN produced
18, with 14 directions shared by both architectures. The architecture-averaged
directional confusion rates were strongly associated
(Spearman's rho = 0.745), and the two architectures shared 15 of their top
20 confusion directions.

The official held-out evaluation provided a further selection criterion. Of
the 28 architecture-direction tests, 12 passed a prespecified
Benjamini-Hochberg FDR threshold, corresponding to seven distinct directions
(Figure 2). The conservative Benjamini-Yekutieli sensitivity analysis retained
six tests and four directions: `ball -> armchair`, `dining -> straight`,
`ladder_back -> dining` and `morris -> armchair`. The object-level
max-statistic analysis, which preserves dependence across all 28 tests,
retained two tests corresponding to one direction, `morris -> armchair`, in
both architectures. The strongest BH-retained direction was
`morris -> armchair`, reaching 35.3% for PointNet++ and 40.7% for DGCNN.
Additional BH-retained directions included `ball -> armchair`,
`captain -> armchair`, `dining -> straight`, `ladder_back -> dining`,
`longue -> armchair`, and `morris -> easy`.

[[FIG:2]]

[[TABLE:3]]

Table 3 links the 16 diagnostic pairs to the original pair criteria, the
14 internally shared directions, architecture-direction tests, held-out class
denominators and worst-seed error counts. The recurrence across seeds and
architectures identifies a concrete confusion structure that is carried into
the category-level confirmation below.

### 4.3 Pairwise evidence is available before the all-class decision

For the 16 diagnostic pairs, a balanced linear probe was fitted to the
classifier-input feature with validation-selected regularization. The
threshold-free AUC of the original pairwise logit margin was evaluated as a
direct measurement of evidence available to the frozen classifier. Across the
internal test, the classifier-input probe reached an average AUC of 0.968 for
PointNet++ and 0.960 for DGCNN; the original margin reached 0.968 and 0.967,
respectively. The held-out test reproduced these levels, with probe AUCs of
0.970 and 0.959 and original-margin AUCs of 0.970 and 0.968.

This measurement provides the positive control for pairwise evidence. Strong
pair ranking and lower fixed-decision accuracy can therefore be separated by
changing the competing class set while holding the metric fixed.

### 4.4 Outside classes cause a measurable all-class competition loss

We next held the class-balanced decision metric and object set fixed while
changing only the candidate classes. Restricted pair balanced accuracy ranged
from 88.55% to 89.23%. Full 33-class pair balanced accuracy ranged from 73.46%
to 74.01%. The resulting competition loss ranged from 14.66 to 15.40
percentage points and excluded zero in every object-level bootstrap interval
(Table 4). A pair-specific threshold selected on validation improved the
restricted decision by 1.39 to 1.55 percentage points. Most of the
14.66 to 15.40 point loss therefore remains after threshold calibration.

The selected diagnostic pairs provide a conservative estimate. Their mean loss
was lower than approximately 81% to 84% of all 528 class pairs. Across all
pairs, mean competition loss was 23.06 to 30.69 percentage points, compared
with 14.66 to 15.40 points for the selected pairs.

[[TABLE:4]]

The same class-balanced weights decompose full pair error. Direct sibling
substitution accounted for 7.21% to 7.82% of pair-object decisions, whereas
predictions assigned to one of the other 31 classes accounted for 18.29% to
18.94%. Of these outside-class predictions, 80.1% to 81.1% recovered the true
class when the decision was restricted to the pair. The recovered fraction
equalled the restricted-minus-full difference, while the unrecovered fraction
combined direct substitution with outside-class predictions that remained
wrong under the restricted decision. Figure 3 presents the restricted and full
decisions together with this decomposition.

[[FIG:3]]

### 4.5 Matched-cost controls establish the intervention reference

We compared six ordinary PointNet++ models with two six-model mixed ensembles.
One mixed ensemble contained three ordinary models and three random-head
models; the other contained three ordinary and three confusion-targeted
models. The comparisons matched model count and inference cost on internal and
held-out evaluation sets.

[[FIG:4]]

[[TABLE:5]]

Ordinary six-model aggregation provided the accuracy reference. The random
mixed ensemble changed overall accuracy by −0.84 percentage points internally
(95% CI −1.50 to −0.18; 9 fixes and 23 harms) and by +0.10 points on the
held-out test (95% CI −0.52 to +0.73; 19 fixes and 17 harms). The targeted
mixed ensemble changed accuracy by −0.84 points internally (95% CI −1.68 to
−0.06; 15 fixes and 29 harms) and by −0.10 points on the held-out test (95% CI
−0.67 to +0.47; 15 fixes and 17 harms).

At pair level, Targeted Mixed 6 produced competition losses of 14.68 and 14.56
points, compared with 13.95 and 14.09 points for Ordinary 6. Errors on the
seven confirmed directions increased from 58 to 62 internally and from 86 to
90 on the held-out test. The targeted head covered all seven directions, so
this matched-cost comparison directly tests a class grouping built from the
documented confusions. Pair-level changes are reported in Supplementary
Table S1, Figure 4 and Table 5.

### 4.6 Class-prior correction separates class balance from competition

A post-hoc logit adjustment added a mean-centred negative log-prior bias to
each class. The scaling factor was selected on validation data and fixed before
both tests. The adjustment increased balanced accuracy by 4.00 to 10.42
percentage points, while full pair balanced accuracy decreased by 2.07 to 4.31
points and competition loss increased by 4.37 to 6.33 points (Table 6).
Macro-F1 decreased in every setting. The class-frequency correction therefore
changes global balance while leaving the pair competition structure in place,
which separates the two mechanisms and identifies the all-class decision as
the relevant design target.

[[TABLE:6]]

### 4.7 Competition loss reproduces on FG3D Car

The Car validation analysis retained 20 stable directions for PointNet++ and
15 for DGCNN, with 13 directions shared by both architectures. The common
directions involved coupe, racer, sedan, jeep, wagon, muscle, sports and SUV.
They were frozen before Car official-test evaluation.

On the Car official test, full pair balanced accuracy was 70.83% for PointNet++
and 69.88% for DGCNN (Table 7). Restricted pair balanced accuracy was 87.18%
and 85.98%, producing competition losses of 16.35 and 16.10 percentage points.
Predictions outside the pair accounted for 18.59% and 18.65% of pair-object
decisions. Of these predictions, 88.3% and 85.8% recovered the true class under
the restricted decision.

The Car result closely matches the 14.66 to 15.40 point losses on Chair. The
effect therefore reproduces across two FG3D categories, different class names,
different class counts and five Car seeds.

[[TABLE:7]]

## 5. Discussion

The central result is a same-metric estimate of all-class competition loss in
lightweight fine-grained point-cloud recognition. Pairwise evidence was strong,
with AUC near 0.97, while changing only the candidate set produced a 14.66 to
15.40 percentage-point loss across PointNet++, DGCNN, internal and official
held-out evaluation. This comparison isolates a decision-level effect that is
not visible in global accuracy or pairwise ranking alone.

The error decomposition explains how that effect arises. Direct sibling
substitution accounted for 7.21% to 7.82% of pair-object decisions, whereas
predictions assigned to one of the other 31 classes accounted for 18.29% to
18.94%. About four fifths of outside-class predictions recovered the true class
when the decision was restricted to the pair. The benchmark therefore
distinguishes evidence availability from its use under the complete label set
and provides a measurable target for decision-layer correction.

The selected pairs were more conservative than the average class pair in the
all-pair analysis, and the measured loss reproduced at 16.35 and 16.10 points
on FG3D Car. This agreement across class names, class counts, seeds and
evaluation partitions supports all-class competition as a transferable
diagnostic dimension within the tested FG3D setting. The stricter
shared-object analysis retains `morris -> armchair` across both architectures,
providing a conservative confirmed direction alongside the broader
Benjamini-Hochberg map.

The matched-cost controls place the benchmark in the broader design space.
Ordinary seed aggregation provides the reproducible accuracy reference. A
random conditional head and a head built from all seven confirmed directions
did not exceed that reference, and the targeted head increased competition
loss and confirmed-direction errors. These comparisons connect the diagnostic
to intervention design by distinguishing a gain from ordinary model
combination from the effect of a new decision structure.

Class-prior correction provides a second design contrast. It raises balanced
accuracy while increasing competition loss and reducing macro-F1, showing that
global class-frequency adjustment and pair-level decision conversion are
different mechanisms. Calibration and logit-adjustment methods likewise model
scores across the complete label set [17,18]; the present decomposition adds a
same-metric test of where that competition changes the final decision.

The benchmark deliberately fixes two established lightweight backbone families
while varying seeds, partitions, confusion structure and category. This design
isolates decision behaviour and yields a reusable evaluation protocol. The next
discriminating test is to apply the same protocol to modern point-cloud
backbones and additional fine-grained categories, where the matched-cost
reference will show whether an intervention changes the representation, the
decision conversion or both.

## 6. Conclusion

This study establishes a reproducible diagnostic benchmark for all-class
competition loss in lightweight fine-grained point-cloud recognition.
Restricting the decision to a diagnostic pair and using the complete 33-class
output produce balanced accuracies that differ by 14.66 to 15.40 percentage
points across PointNet++, DGCNN, internal and official held-out evaluation,
despite pairwise AUC near 0.97. The same pattern reproduces on FG3D Car.

The benchmark links competition loss to class-balanced outside-class decisions,
separates recoverable from unrecoverable errors, and supplies matched-cost
controls for evaluating future interventions. It provides a direct measurement
of how outside classes alter pair decisions and a common target for
confusion-aware and calibration-based designs.

## Acknowledgments

The authors thank the providers of the FG3D dataset.

## Author contributions

Xianning Zhao: Conceptualization, methodology, investigation, formal analysis
and original draft. Haoyuan Tang: Data curation, investigation and
visualization. Liang Qiao: Methodology, validation, review and editing. All
authors read and approved the final manuscript.

## Disclosures

The authors declare no relevant financial or non-financial interests.

## Funding

The authors received no specific funding for this work.

## Data availability

The FG3D dataset is publicly available from its original source. Processed
split manifests, held-out predictions, statistical tables and figure source
data are provided in the Supplemental Material. Additional processed files are
available from the corresponding author on reasonable request.

## Code availability

The analysis code, frozen prediction files and reported summary tables are
publicly available at https://github.com/CACO3hardness/all-class-competition-loss
(version v1.0.0).

## AI use disclosure

AI-assisted tools were used to improve language clarity and manuscript
organization. The authors verified the technical content, analyses, references
and final text and take full responsibility for the manuscript.

## References

[1] X.-S. Wei et al., "Fine-grained image analysis with deep learning: a survey," IEEE Trans. Pattern Anal. Mach. Intell. 44(12), 8927-8948 (2022). https://doi.org/10.1109/TPAMI.2021.3126648
[2] Y. Guo et al., "Deep learning for 3D point clouds: a survey," IEEE Trans. Pattern Anal. Mach. Intell. 43(12), 4338-4364 (2021). https://doi.org/10.1109/TPAMI.2020.3005434
[3] X. Liu et al., "Fine-grained 3D shape classification with hierarchical part-view attention," IEEE Trans. Image Process. 30, 1658-1671 (2021). https://doi.org/10.1109/TIP.2020.3048623
[4] S. Bai et al., "DLS-HCAN: duplex label smoothing based hierarchical context-aware network for fine-grained 3D shape classification," IEEE Trans. Multimedia (2025). https://doi.org/10.1109/TMM.2025.3543077
[5] D. Yu, Z. Fang, and Y. Jiang, "Alleviating category confusion in fine-grained visual classification," Vis. Comput. (2025). https://doi.org/10.1007/s00371-025-03814-y
[6] T. Feng et al., "Interpretable3D: an ad-hoc interpretable classifier for 3D point clouds," Proc. AAAI Conf. Artif. Intell. 38(2), 1373-1381 (2024). https://doi.org/10.1609/aaai.v38i2.27944
[7] S. Ma et al., "Prototype-based multi-view fine-grained 3D classification and ad-hoc interpretability," Pattern Recognit. (2026). https://doi.org/10.1016/j.patcog.2026.113596
[8] L. Bertinetto et al., "Making better mistakes: leveraging class hierarchies with deep networks," Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 12503-12512 (2020). https://doi.org/10.1109/CVPR42600.2020.01252
[9] X. Ma et al., "FG3DFormer: fine-grained 3D shape classification based on vision transformer," Proc. IEEE Int. Conf. Acoust. Speech Signal Process. (ICASSP), 1-5 (2025). https://doi.org/10.1109/ICASSP49660.2025.10889438
[10] H. Sun et al., "SFRP: fine-grained point cloud classification via interaction of spatial and feature representation points," Proc. IEEE Int. Conf. Multimedia Expo (ICME), 1-6 (2025). https://doi.org/10.1109/ICME59968.2025.11210187
[11] C. R. Qi et al., "PointNet: deep learning on point sets for 3D classification and segmentation," Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 77-85 (2017). https://doi.org/10.1109/CVPR.2017.16
[12] C. R. Qi et al., "PointNet++: deep hierarchical feature learning on point sets in a metric space," Adv. Neural Inf. Process. Syst. 30 (2017). arXiv:1706.02413
[13] Y. Wang et al., "Dynamic graph CNN for learning on point clouds," ACM Trans. Graph. 38(5), 146 (2019). https://doi.org/10.1145/3326362
[14] G. Qian et al., "PointNeXt: revisiting PointNet++ with improved training and scaling strategies," Adv. Neural Inf. Process. Syst. 35 (2022). https://doi.org/10.52202/068431-1685
[15] X. Ma et al., "Rethinking network design and local geometry in point cloud: a simple residual MLP framework," Proc. Int. Conf. Learn. Represent. (ICLR) (2022). arXiv:2202.07123
[16] G. Alain and Y. Bengio, "Understanding intermediate layers using linear classifier probes," arXiv:1610.01644 (2016).
[17] C. Guo et al., "On calibration of modern neural networks," Proc. Int. Conf. Mach. Learn. (ICML), PMLR 70, 1321-1330 (2017). arXiv:1706.04599
[18] A. K. Menon et al., "Long-tail learning via logit adjustment," Proc. Int. Conf. Learn. Represent. (ICLR) (2021). arXiv:2007.07314
[19] B. Lakshminarayanan, A. Pritzel, and C. Blundell, "Simple and scalable predictive uncertainty estimation using deep ensembles," Adv. Neural Inf. Process. Syst. 30 (2017). arXiv:1612.01474

## Figure and Table Legends


## Figure 1

**Fig. 1 | Controlled diagnostic workflow for all-class competition loss.**
The evaluation protocol freezes an object-level split of the official FG3D
Chair training partition into 7,786 training, 1,669 validation and 1,669
internal-test objects, while reserving 1,930 official-test objects for a
delayed held-out evaluation. Stable directed confusion is identified across
three seeds and two architectures. Pair balanced accuracy is compared when the
candidate set contains only the diagnostic pair and when it contains all 33
classes. Seven directions pass the Benjamini-Hochberg criterion, and four
survive the more conservative Benjamini-Yekutieli sensitivity analysis.
Matched-cost controls compare ordinary seed aggregation with random and
confusion-targeted conditional heads. Source data are provided with this paper.

## Figure 2

**Fig. 2 | Cross-seed and cross-architecture stability of sibling confusion.**
**a**, Internal directional confusion rates for the 14 directions shared by
PointNet++ and DGCNN. Each point is the mean over three seeds; whiskers span
the observed seed range. Filled points identify directions retained by the
Benjamini-Hochberg held-out criterion in at least one architecture. The dashed
line denotes equal rates. **b**, Held-out confusion rates for the seven
Benjamini-Hochberg directions. Bars show three-seed means and whiskers span the
observed seed range. Both architecture-specific rates are shown for each
retained direction. Source data are provided with this paper.

## Figure 3

**Fig. 3 | All-class competition loss and pair-error decomposition.** **a**,
Restricted two-class pair balanced accuracy and full 33-class pair balanced
accuracy over 16 diagnostic pairs. Values are averaged over three seeds and 16
pairs. Annotations give the restricted-minus-full competition loss. **b**,
Full pair-error decomposition under the same class weights. Direct sibling
substitution, recoverable outside-class predictions and unrecoverable
outside-class predictions sum to the full pair error. The recoverable component
equals the restricted-minus-full accuracy difference. Source data are provided
with this paper.

## Figure 4

**Fig. 4 | Matched-cost evaluation of conditional decision objectives.**
Panels show the random-head control. **a**, Overall accuracy of an ordinary
six-model ensemble, a three-model random-head ensemble and a six-model mixed
ensemble on internal and held-out evaluation. **b**, Overall-accuracy change of
the random mixed ensemble relative to Ordinary 6 for 20 alternative ordinary
three-seed subsets. The targeted-head matched-cost comparison is given in
Table 5. Source data are provided with this paper.

## Table 1

**Table 1 | Frozen data and model protocol.** The official FG3D Chair training
partition was divided once into training, validation and internal-test
objects. The official test partition was reserved for delayed held-out evaluation
after model and diagnostic rules were frozen. Checkpoint selection used
validation macro-F1, and the minimum class support for confusion eligibility
was at least 20.

## Table 2

**Table 2 | Internal and held-out performance of the two lightweight
architectures.** Values are mean ± one seed standard deviation over three
independently trained models per architecture.

## Table 3

**Table 3 | Diagnostic pair, direction, and architecture map.** PN++ denotes
PointNet++ and DG denotes DGCNN. The same frozen 16 pairs were evaluated on the
internal and official held-out partitions. For each pair, the table reports the
prespecified criterion, exact internally shared direction, architectures
tested, architecture-specific Benjamini-Hochberg retention, and worst-seed
error counts with class denominators.

## Table 4

**Table 4 | All-class competition loss.** Restricted two-class pair balanced
accuracy, full 33-class pair balanced accuracy and their paired difference are
reported with object-level bootstrap intervals. The validation-threshold gain
is relative to the zero-margin restricted decision. Loss is computed from
unrounded values.

## Table 5

**Table 5 | Matched-cost ensemble comparison.** Ordinary 6 denotes six
PointNet++ seeds. Random Mixed 6 contains three ordinary and three models with
the random group rex, straight and vertical_back. Targeted 3 contains the
confusion-targeted two-cluster head. Targeted Mixed 6 contains three ordinary
and three targeted models. All ensembles use equal-weight probability
averaging. OA changes and paired intervals compare each mixed ensemble with
Ordinary 6.

## Table 6

**Table 6 | Post-hoc class-prior adjustment.** A negative log-prior bias was
added to each class logit. The scaling factor was selected on validation data
and fixed before internal and held-out evaluation. Positive competition-loss
changes indicate worse pair decisions.

## Table 7

**Table 7 | FG3D Car cross-category confirmation.** Directions were selected
on Car validation across five seeds and frozen before one evaluation on the Car
official test. Full and restricted pair balanced accuracies use the same
two-class weighting. Recovered rate is the same-metric restricted-minus-full
improvement, and recovered among outside is the fraction of outside-class
decisions that recover the true class under the restricted decision.
