
# 2. AI Learning Methods and Training Paradigms

## 2.1 Introduction

Artificial Intelligence systems can be trained using different learning approaches, depending on the available data, the training objectives, and the desired system behaviour.

The main learning paradigms include:

- **Supervised Learning**
- **Self-Supervised Learning**
- **Unsupervised Learning**
- **Semi-Supervised Learning**
- **Reinforcement Learning**
- **Imitation Learning**

The choice of learning paradigm is not only an engineering decision — it is also a **safety-relevant** decision. Each paradigm makes different assumptions about data, and each has characteristic failure modes that a safety case must account for. For example, a model trained by imitation learning can fail in ways a model trained by supervised learning on the same data would not (Section 2.7). This chapter introduces each paradigm, its automotive applications, and — for each — the specific safety implications developed further in Section 2.10 and in Part III and Part IV of this book.

## 2.2 Supervised Learning

Supervised learning is a machine learning approach in which a model is trained using labelled data. Formally, given a dataset of input–label pairs $\{(x_i, y_i)\}_{i=1}^{N}$, training finds model parameters $\theta$ that minimise a loss function:

$$
\theta^{*} = \arg\min_{\theta} \; \frac{1}{N}\sum_{i=1}^{N} \mathcal{L}\big(f_\theta(x_i),\, y_i\big)
$$

Each training example contains:
- **Input:** e.g. an image captured by an automotive camera.
- **Label:** e.g. a bounding box identifying a pedestrian.
- **Output:** the model prediction $f_\theta(x_i)$, which is compared against the ground-truth label $y_i$ via the loss $\mathcal{L}$.

### Automotive applications

- Object detection (vehicles, pedestrians, cyclists).
- Traffic sign classification.
- Lane detection.
- Semantic segmentation.

#### Try it: labels shape a classifier

```{=html}
<div id="supervised-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>Width threshold (−b/w) <input type="range" id="supervised-threshold" min="0" max="1" step="0.01" value="0"> <span id="supervised-threshold-value"></span></label>
<label>Training labels <select id="supervised-labels"><option value="clean">Clean</option><option value="one-flipped">One wrong label</option><option value="three-flipped">Three wrong labels</option></select></label>
<label>Point class <select id="supervised-point-class"><option value="0">Blue</option><option value="1">Orange</option></select></label>
<button type="button" id="supervised-train">Train</button>
<button type="button" id="supervised-step">Step</button>
<button type="button" id="supervised-reset">Reset</button>
</div>
<canvas id="supervised-canvas" width="620" height="300" role="img" aria-label="Editable labelled examples and a movable classification threshold"></canvas>
<p class="aisw-hint">Press Train to watch gradient descent learn the weight <em>w</em> and bias <em>b</em> of a one-feature logistic classifier from the training labels; the width threshold −b/w moves as they change. Step runs a single update, and dragging the slider sets the boundary by hand. Try training with wrong labels: the model fits what it is told, not the truth. Choose Blue or Orange, then click empty space to add a point. Click a point to select it and use the class control to relabel it; double-click a point to remove it. Red rings mark incorrect training labels. Accuracy is calculated against the point's true label.</p>
<div id="supervised-stats" class="aisw-stats" aria-live="polite"></div>
</div>
```

### Automatic labelling and supervised learning

Labels do not necessarily have to be created manually.

Automated labelling techniques can generate labels using:

- Sensor fusion (e.g. LiDAR and camera data).
- Pre-trained AI models.
- Rule-based algorithms.
- Multi-frame tracking and temporal information.

The generated labels can subsequently be used to train another model through supervised learning.

> **Important:** Automatically generated labels still require quality assessment. Incorrect or incomplete labels can introduce systematic errors into the training dataset. Because supervised learning directly optimises against these labels, any systematic labelling bias (e.g. a detector that under-performs on children or on partially occluded pedestrians) is learned by the model as if it were correct behaviour.

## 2.3 Self-Supervised Learning

Self-supervised learning creates training objectives — known as **pretext tasks** — directly from the data itself, without requiring manually annotated ground-truth labels for the specific pre-training task. A label-free training signal $\tilde{y}$ is derived automatically from the input $x$ itself (e.g. a masked portion of it, or a second augmented view of it), and the model is trained as in supervised learning but against $\tilde{y}$ instead of a human-provided label.

### Examples

- Predicting masked regions of an image (masked-image modelling).
- Predicting future observations from previous frames.
- Learning representations by comparing different augmented views of the same scene (contrastive learning).

### Automotive applications

- Learning visual representations from large collections of driving videos.
- Pre-training perception models before fine-tuning on a smaller labelled dataset.
- Learning useful features from unlabeled sensor data (camera, LiDAR) collected across a vehicle fleet.

#### Try it: create a learning signal from the image

```{=html}
<div id="self-supervised-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>Pretext task <select id="self-task"><option value="mask">Masked-image prediction</option><option value="contrast">Contrastive views</option></select></label>
<label>Augmentation <input type="range" id="self-strength" min="0.2" max="0.8" step="0.1" value="0.4"> <span id="self-strength-value"></span></label>
<button type="button" id="self-train">Training round</button>
<button type="button" id="self-reset">Reset</button>
</div>
<canvas id="self-supervised-canvas" width="620" height="260" role="img" aria-label="Masked image recovery or contrastive image views"></canvas>
<div id="self-task-output" class="aisw-stats"></div>
<p class="aisw-hint">The model derives its own target from the image. Masking asks it to recover hidden content; contrastive learning asks it to keep two augmented views of the same scene close in representation space. Neither task needs an object label.</p>
<div id="self-stats" class="aisw-stats" aria-live="polite"></div>
</div>
```

> **Note:** Self-supervised pretraining does not remove the need for labelled data — it typically reduces how much labelled data is required for a given level of performance, with the model later fine-tuned via supervised learning (Section 2.2).

## 2.4 Unsupervised Learning

Unsupervised learning identifies patterns, structures, or representations in data without conventional ground-truth labels, and without a pretext task constructed to mimic supervision (contrast with Section 2.3).

### Examples

- Clustering.
- Dimensionality reduction.
- Anomaly detection.

### Automotive applications

- Identifying unusual driving situations.
- Grouping similar driving scenarios (e.g. for test-case selection or dataset curation).
- Detecting anomalies in vehicle sensor data.

#### Try it: discover groups with k-means

```{=html}
<div id="unsupervised-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>Number of clusters k <input type="range" id="cluster-count" min="2" max="4" step="1" value="3"> <span id="cluster-count-value"></span></label>
<label>Point colour <select id="cluster-point-color"><option value="0">Blue</option><option value="1">Orange</option><option value="2">Green</option></select></label>
<button type="button" id="cluster-step">Run iteration</button>
<button type="button" id="cluster-reset">Reset centres</button>
<button type="button" id="cluster-restore">Restore points</button>
</div>
<canvas id="unsupervised-canvas" width="620" height="320" role="img" aria-label="Editable scenario points clustered using k-means"></canvas>
<p class="aisw-hint">Choose a colour and click empty space to add a point. Click a point to select and recolour it; double-click to remove it. Run an iteration to discard the seed colours and recolour points by the clusters discovered from their positions.</p>
<div id="cluster-stats" class="aisw-stats" aria-live="polite"></div>
</div>
```

## 2.5 Semi-Supervised Learning

Semi-supervised learning combines a small amount of labelled data with a larger pool of unlabelled data. This is particularly relevant in automotive AI, where raw sensor data is abundant but manual annotation (e.g. drawing bounding boxes or segmentation masks) is expensive and slow.

A common technique is **pseudo-labelling**: a model trained on the available labelled data is used to generate labels for the unlabelled data, which are then treated as additional training targets (a form of automatic labelling, see Section 2.2). A related technique, **consistency regularisation**, trains the model to produce the same prediction for different augmented versions of the same unlabelled input.

### Automotive applications

- Extending a small, manually labelled perception dataset with pseudo-labelled data from a large unlabelled fleet dataset.
- Reducing annotation cost for rare object classes (e.g. construction equipment, animals).

#### Try it: build a larger training set with pseudo-labels

```{=html}
<div id="semi-supervised-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>Confidence threshold <input type="range" id="pseudo-threshold" min="0.55" max="0.95" step="0.05" value="0.65"> <span id="pseudo-threshold-value"></span></label>
<label>Seed labels <select id="pseudo-seeds"><option value="clean">Clean</option><option value="noisy">One incorrect seed</option></select></label>
<button type="button" id="pseudo-round">Next round</button>
<button type="button" id="pseudo-reset">Reset</button>
</div>
<canvas id="semi-supervised-canvas" width="620" height="180" role="img" aria-label="Labelled seeds and accepted pseudo-labels on a one-dimensional feature axis"></canvas>
<p class="aisw-hint">Filled circles are labelled examples. Each round accepts only the most confident currently unlabelled example, retraining the one-dimensional classifier after every addition. A wrong seed or a low threshold can make the model reinforce its own mistaken boundary.</p>
<div id="pseudo-stats" class="aisw-stats" aria-live="polite"></div>
</div>
```

> **Important:** Because pseudo-labels are generated by the model itself, semi-supervised learning carries a risk of **confirmation bias**: if the initial model is systematically wrong on a certain input pattern (e.g. a rare occlusion case), it will generate incorrect pseudo-labels for similar unlabelled examples, and training on those labels reinforces the original error rather than correcting it.

## 2.6 Reinforcement Learning

Reinforcement learning (RL) is an approach in which an agent learns a policy through interactions with an environment, formalised as a Markov Decision Process $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$: a set of states $\mathcal{S}$, a set of actions $\mathcal{A}$, a transition model $P(s'\mid s,a)$, a reward function $R(s,a)$, and a discount factor $\gamma$. The agent learns a policy $\pi(a\mid s)$ that maximises expected cumulative (discounted) reward:

$$
\pi^{*} = \arg\max_{\pi} \; \mathbb{E}_{\pi}\!\left[\sum_{t=0}^{\infty} \gamma^{t} R(s_t, a_t)\right]
$$

### Main elements

1. **Agent:** the learning system.
2. **Environment:** the system with which the agent interacts.
3. **State:** the information available to the agent.
4. **Action:** the decision made by the agent.
5. **Reward:** feedback received after an action.

### Online vs. offline reinforcement learning

- **Online RL** — the agent learns by acting in the environment and observing the consequences in real time. Exploring freely in a real vehicle is unsafe, so online RL for driving is almost always restricted to simulation.
- **Offline (batch) RL** — the agent learns a policy from a fixed, previously collected dataset of interactions, without further real-time exploration. This is the more common setting when any real driving data is involved, precisely because it avoids unsafe exploratory actions on public roads.

### Automotive applications

- Learning driving policies in simulation.
- Lane-change and manoeuvre selection.
- Motion planning.
- Reward shaping for specific driving behaviours (e.g. comfort, efficiency, rule compliance).

#### Try it: change the reward, change the policy

```{=html}
<div id="reinforcement-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>Near-miss penalty <select id="rl-penalty"><option value="1">1</option><option value="5" selected>5</option><option value="20">20</option></select></label>
<button type="button" id="rl-step">Run episode</button>
<button type="button" id="rl-train">Train 50 episodes</button>
<button type="button" id="rl-reset">Reset Q-values</button>
</div>
<canvas id="rl-canvas" width="520" height="360" role="img" aria-label="Small grid environment where an agent learns from rewards"></canvas>
<p class="aisw-hint">The agent starts at bottom left and learns a route to the top-right goal. Red cells are near-miss hazards. Change their penalty and retrain: the destination stays fixed, but the value of each route can change.</p>
<div id="rl-stats" class="aisw-stats" aria-live="polite"></div>
</div>
```

> **Important — reward specification.** An RL agent optimises exactly the reward function it is given, not the designer's underlying intent. A poorly specified reward (e.g. one that rewards progress without sufficiently penalising near-misses) can lead to **reward hacking**: a policy that scores well on the specified reward while behaving in an unintended or unsafe way. This is a central concern when applying RL to driving and is revisited in Section 2.10.

## 2.7 Imitation Learning

Imitation learning trains a model to reproduce decisions or behaviours demonstrated by an expert, typically a human driver. In its simplest form, **behaviour cloning**, imitation learning is treated as supervised learning over expert state–action pairs $\{(s_i, a_i)\}$:

$$
\theta^{*} = \arg\min_{\theta} \; \frac{1}{N}\sum_{i=1}^{N} \mathcal{L}\big(\pi_\theta(s_i),\, a_i\big)
$$

### Automotive applications

- Learning driving policies from human driving demonstrations.
- Behaviour cloning.
- Learning vehicle manoeuvres from expert driving data.

> **Important — distributional shift.** Behaviour cloning is trained only on the states an expert actually visited. Once deployed, small prediction errors cause the vehicle to drift into states slightly different from the training distribution; because those states were rarely or never demonstrated, the model's errors there tend to be larger, driving the vehicle further off-distribution. This **compounding error** problem is one of the best-known failure modes in automotive AI and is distinct from the failure modes of supervised learning on i.i.d. data. A standard mitigation is **DAgger (Dataset Aggregation)**: the learned policy is run in the environment (in simulation), the expert labels the *actual* visited states with the correct action, and these corrective examples are added to the training set — iteratively closing the gap between the training distribution and the states the policy actually encounters.

#### Try it: rollout error and corrective demonstrations

```{=html}
<div id="imitation-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>Training data <select id="imitation-method"><option value="cloning">Expert demonstrations only</option><option value="dagger">Expert + rollout corrections</option></select></label>
<label>Control error <input type="range" id="imitation-error" min="0.1" max="1" step="0.1" value="0.5"> <span id="imitation-error-value"></span></label>
<button type="button" id="imitation-step">Next time step</button>
<button type="button" id="imitation-reset">Reset rollout</button>
</div>
<canvas id="imitation-canvas" width="620" height="280" role="img" aria-label="Compounding lateral drift during an imitation-learning rollout"></canvas>
<p class="aisw-hint">Advance the rollout one time step at a time. Plain behaviour cloning repeatedly applies a weaker correction learned only on expert states. The DAgger-style option includes corrective examples from off-centre states and returns more quickly toward the lane centre.</p>
<div id="imitation-stats" class="aisw-stats" aria-live="polite"></div>
</div>
```

<script src="learning-methods-widgets.js"></script>

## 2.8 Comparison of Learning Paradigms

| Learning method | Training data | Learning objective | Typical safety-relevant failure mode |
|---|---|---|---|
| Supervised | Labelled data | Predict known labels | Systematic label bias is learned as correct behaviour |
| Self-supervised | Unlabelled data | Generate learning targets from data | Pretext task may not transfer to the safety-relevant downstream task |
| Unsupervised | Unlabelled data | Discover data structure | Discovered structure may not align with safety-relevant distinctions |
| Semi-supervised | Labelled + unlabelled data | Combine both data sources | Confirmation bias from incorrect pseudo-labels |
| Reinforcement | Interaction and rewards | Learn an effective policy | Reward hacking / specification gaming; unsafe exploration if learning online |
| Imitation | Expert demonstrations | Reproduce demonstrated behaviour | Compounding error under distributional shift |

## 2.9 Combining Learning Paradigms in Practice

### Transfer learning and fine-tuning

**Transfer learning** reuses knowledge acquired on a source task or domain as the starting point for learning a target task or operating in a target domain. It can compensate for limited target-domain data or reduce the training time and data required to reach the target level of performance. In automotive AI, the source may be a general visual-recognition task, a different driving domain, or a simulation environment, while the target may be object detection in a fleet dataset, operation under a different sensor configuration, or deployment in a different geographic region.

Transfer-learning methods can be classified by the information available in the source and target domains:

- **Inductive transfer learning** uses labelled source information to support a related but different target task for which some labelled target data is available.
- **Transductive transfer learning** transfers knowledge between domains while the source and target tasks remain the same; labelled source data may be used when target-domain labels are scarce or unavailable.
- **Unsupervised transfer learning** transfers knowledge for unsupervised tasks when labelled data is unavailable in both the source and target domains.

A second classification concerns the compatibility of the source and target representations. **Homogeneous transfer learning** applies when their feature and label spaces are consistent or sufficiently aligned. **Heterogeneous transfer learning** is needed when the domains use different feature spaces, and may also require bridging different label spaces; for example, transferring knowledge between camera- and lidar-based perception systems can require an explicit alignment between their representations.

Transfer can occur through different forms of **fine-tuning**:

- **Feature extraction** keeps the pretrained model as a fixed representation extractor and trains a new task-specific head.
- **Partial fine-tuning** updates the task-specific components and a subset of the pretrained layers.
- **Full fine-tuning** updates all or most model parameters using target-task data.

It is also useful to distinguish between **task transfer**, where a model learned for one prediction task is adapted to another, and **domain adaptation**, where the task remains similar but the source and target data distributions differ. For example, a vision backbone pretrained by self-supervised learning on unlabelled images can be adapted to supervised pedestrian detection, while a model trained in simulation can be fine-tuned using real driving data to reduce the sim-to-real domain gap.

Transfer learning is therefore not a separate learning paradigm alongside supervised or reinforcement learning. It is a training strategy that can be combined with those paradigms to reuse previously learned representations and reduce the target data or training effort required.

Reusing a model trained on a large and diverse corpus can improve the generalisation and robustness of a model by supplying representations learned from more varied examples than the target dataset alone provides. These benefits are not automatic: the transferred model can also inherit biases or other undesirable emergent properties from the source data, training objective, or model. If the source and target domains, tasks, feature spaces, or label spaces are insufficiently related, adaptation can even reduce performance compared with training for the target domain alone. This is called **negative transfer**.

For safety-related AI, the decision to transfer should therefore begin with an assessment of relatedness between the source and target domains, tasks, features, and labels, including differences in sensors, environments, operating conditions, and safety-relevant classes. That assessment should guide which knowledge is extracted and which components are frozen, adapted, replaced, or trained from scratch. Transfer learning does not remove the inherited risks or replace target-domain evidence: representative verification and validation must demonstrate that the adapted model meets the target domain's performance and safety KPIs, including measures of robustness, bias, and behaviour on rare or out-of-distribution cases.

In practice, automotive AI systems rarely rely on a single learning paradigm. A common pattern is:

1. **Self-supervised pretraining** on a large pool of unlabelled fleet data to learn general-purpose representations that can be reused through transfer learning (Section 2.3).
2. **Supervised fine-tuning** on a smaller, labelled (manually or automatically annotated) dataset for the specific task, such as object detection (Section 2.2).
3. **Semi-supervised extension** of the labelled set using pseudo-labelling to cover rare cases more cheaply (Section 2.5).
4. **Imitation and/or reinforcement learning**, often in simulation, to learn or refine a driving policy on top of the resulting perception and prediction models (Sections 2.6–2.7).

> **Note on industry practice:** Different manufacturers and suppliers combine these paradigms in different, and evolving, ways, and the details of any specific production pipeline are typically only partially disclosed. This book deliberately focuses on the general principles above rather than on claims about a specific company's current system; where a concrete industrial example is needed, it will be explicitly cited to a primary source (e.g. a published paper, engineering blog, or conference talk) rather than asserted as general fact.

## 2.10 Safety Implications by Learning Paradigm

Each learning paradigm shapes *how* a model can fail, which in turn shapes what verification and validation evidence is needed:

- **Supervised learning** failures trace back to the labelled dataset: coverage gaps and annotation errors become model errors. This motivates the data-quality and bias topics in Part II.
- **Self-supervised / unsupervised learning** failures are harder to characterise directly, since there is no task-specific ground truth at pretraining time; safety evidence must instead come from evaluating the downstream, fine-tuned task.
- **Semi-supervised learning** adds the specific risk of confirmation bias compounding across pseudo-labelling rounds.
- **Reinforcement learning** adds the risk of reward misspecification and, where learning happens online, the risk inherent in exploratory actions themselves.
- **Imitation learning** adds the risk of compounding error under distributional shift between training (expert) and deployment (learned-policy) state distributions.

These paradigm-specific risks are one reason ISO 21448 (SOTIF) treats performance limitations of a function — rather than only classical malfunctions — as a source of hazard, and why ISO/PAS 8800 defines lifecycle activities (including data management and model verification) that differ by how the model was trained. Both standards are covered in depth in Part III; the evaluation techniques used to detect these failure modes (e.g. uncertainty estimation, out-of-distribution detection) are covered in Part IV.

## 2.11 Summary

Different learning paradigms address different training challenges, and in automotive applications they are typically combined rather than used in isolation — for example, a perception model pre-trained using self-supervised learning and subsequently fine-tuned using supervised learning with manually or automatically generated labels. Critically for this book, each paradigm also carries a distinct profile of safety-relevant failure modes — label bias, confirmation bias, reward hacking, and compounding error under distributional shift — which must be accounted for in the safety case for any AI-based automotive function.

## Further Reading

- Ross, S., Bagnell, D. — *Efficient Reductions for Imitation Learning* (introduces the compounding-error problem in behaviour cloning).
- Ross, S., Gordon, G., Bagnell, D. — *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (the DAgger algorithm).
- Amodei, D. et al. — *Concrete Problems in AI Safety* (reward specification and related RL safety issues).
- Chen, T. et al. — *A Simple Framework for Contrastive Learning of Visual Representations (SimCLR)* (contrastive self-supervised learning).
- He, K. et al. — *Masked Autoencoders Are Scalable Vision Learners* (masked-image-modelling self-supervised learning).
- ISO 21448 — *Road vehicles – Safety of the intended functionality (SOTIF)*.
- ISO/PAS 8800 — *Road vehicles – Safety and artificial intelligence*.

## Practical Lab 1 — Automotive Object Detection

In this exercise, we will train a YOLO object detection model using annotated images from the KITTI dataset.

**Learning objectives:**
- Understand ground-truth annotations.
- Train an object detection model.
- Evaluate detection performance.
- Investigate AI safety implications.

**Tools:** KITTI, YOLO, PyTorch, Google Colab.

[Open notebook in Google Colab](https://colab.research.google.com/github/bogdangradinaru/ai-safety/blob/main/notebooks/part-1/01-supervised-kitti-yolo.ipynb)

[View notebook on GitHub](https://github.com/bogdangradinaru/ai-safety/blob/main/notebooks/part-1/01-supervised-kitti-yolo.ipynb)


## Glossary and notation

The glossary definitions below are **paraphrases**, not verbatim quotations. The source column distinguishes three cases:

- **Standard definition:** the cited clause contains a definition of the term or a directly equivalent term.
- **Standard context only:** the standard discusses or gives an example of the concept, but does not define the glossary term itself.
- **No formal definition identified:** the selected standards do not define the glossary term. The short explanatory description is retained for teaching purposes and must not be presented as an ISO/IEC definition.

Clause references identify the relevant entry or technical discussion; they are not requirement numbers unless explicitly stated. Terms already covered in [Chapter 3, *Glossary and notation*](03-model-architectures.html#glossary-and-notation)—including model parameters, loss functions, data augmentation, generalisation and robustness—are not repeated here.

### Learning paradigms

| Term | Definition | Standard source / status |
|---|---|---|
| <span id="glossary-supervised-learning"><strong>Supervised machine learning</strong></span> | A learning approach that uses labelled data during training. The model learns a mapping from inputs to target values or classes by comparing its predictions with the supplied labels. | **Standard definition:** [ISO/IEC 22989:2022, 3.3.12](https://www.iso.org/standard/74296.html). |
| <span id="glossary-self-supervised-learning"><strong>Self-supervised learning</strong></span> | A learning approach that derives its training signal from the structure or content of the input data itself, rather than relying on manually provided labels for the pretraining task. | **Standard context only:** [ISO/IEC 23053:2022, 7.5](https://www.iso.org/standard/74438.html) describes self-supervised machine learning, but the term is not separately defined in Clause 3 of the selected published editions. |
| <span id="glossary-unsupervised-learning"><strong>Unsupervised machine learning</strong></span> | A learning approach that uses unlabelled data during training to identify patterns, structures or representations without supplied target labels. | **Standard definition:** [ISO/IEC 22989:2022, 3.3.17](https://www.iso.org/standard/74296.html). |
| <span id="glossary-semi-supervised-learning"><strong>Semi-supervised machine learning</strong></span> | A learning approach that uses both labelled and unlabelled data during training. | **Standard definition:** [ISO/IEC 22989:2022, 3.3.11](https://www.iso.org/standard/74296.html). |
| <span id="glossary-reinforcement-learning"><strong>Reinforcement learning (RL)</strong></span> | A learning approach in which an agent learns a sequence of actions through interaction with an environment, with the objective of maximising reward. | **Standard definition:** [ISO/IEC 22989:2022, 3.3.9](https://www.iso.org/standard/74296.html). |
| <span id="glossary-imitation-learning"><strong>Imitation learning</strong></span> | A learning approach in which a model learns to reproduce decisions or actions demonstrated by an expert, for example a human driver. | **No formal definition identified** in the selected standards. The term is used here for the learning approach described in Section 2.7. |
| <span id="glossary-transfer-learning"><strong>Transfer learning</strong></span> | A training strategy that reuses knowledge from a source task or domain to support learning or performance on a target task or domain. | **Standard context only:** [ISO/IEC 23053:2022, 7.7](https://www.iso.org/standard/74438.html) and [ISO/IEC 22989:2022, 5.11.5](https://www.iso.org/standard/74296.html) discuss transfer learning; no separate Clause 3 definition is identified in the selected editions. |

### Data, labels and self-supervision

| Term | Definition | Standard source / status |
|---|---|---|
| <span id="glossary-data-annotation"><strong>Data annotation</strong></span> | The process of attaching descriptive information to data without changing the data itself. The information can include labels, metadata or other annotations. | **Standard definition:** [ISO/IEC 22989:2022, 3.2.1](https://www.iso.org/standard/74296.html). |
| <span id="glossary-label"><strong>Label</strong></span> | The target variable assigned to a data sample, such as the class of an object or the bounding box associated with a pedestrian in an image. | **Standard definition:** [ISO/IEC 22989:2022, 3.2.10](https://www.iso.org/standard/74296.html). |
| <span id="glossary-ground-truth"><strong>Ground truth</strong></span> | The reference value or annotation treated as correct when evaluating or training a model. The term does not guarantee that an annotation perfectly represents the real-world value. | **Standard definitions:** [ISO/IEC 22989:2022, 3.2.7](https://www.iso.org/standard/74296.html) defines the target-variable value for an item of labelled input data. [ISO/PAS 8800:2024, 3.1.26](https://www.iso.org/standard/83303.html) describes ground truth as a set of dataset annotations taken to be correct. |
| <span id="glossary-training-data"><strong>Training data and training dataset</strong></span> | Data used to determine or adjust the parameters of a machine-learning model during training. A training dataset is the organised dataset used for this purpose. | **Standard definitions:** [ISO/IEC 22989:2022, 3.3.16](https://www.iso.org/standard/74296.html) defines training data; [ISO/PAS 8800:2024, 3.2.12](https://www.iso.org/standard/83303.html) defines training dataset. |
| <span id="glossary-unlabelled-sample"><strong>Unlabelled sample</strong></span> | A sample that does not include an assigned target variable. It can still contain useful input data for unsupervised or semi-supervised learning. | **Standard definition:** [ISO/IEC 23053:2022, 3.3.5](https://www.iso.org/standard/74438.html) defines *unlabelled* as a property of a sample that does not include a target variable. |
| <span id="glossary-automatic-labelling"><strong>Automatic labelling</strong></span> | The generation of labels or annotations using methods such as sensor fusion, pretrained models, rule-based algorithms or multi-frame tracking, rather than relying exclusively on manual annotation. | **Standard context only:** [ISO/IEC 22989:2022, 3.2.1](https://www.iso.org/standard/74296.html) defines data annotation, but does not separately define automatic labelling. |
| <span id="glossary-pretext-task"><strong>Pretext task and masked-image modelling</strong></span> | A pretext task creates a training objective from the input data for self-supervised learning. In masked-image modelling, part of an image is hidden and the model is trained to predict or reconstruct the missing content. | **Standard context only:** [ISO/IEC 23053:2022, 7.5](https://www.iso.org/standard/74438.html) describes self-supervised learning; no formal definition of *pretext task* or *masked-image modelling* was identified in the selected standards. |
| <span id="glossary-contrastive-learning"><strong>Contrastive learning</strong></span> | A learning technique that trains a model to produce similar representations for related examples or views and distinguish them from unrelated examples. | **No formal definition identified** in the selected standards. This is an explanatory description of a self-supervised learning technique. |
| <span id="glossary-pseudo-labelling"><strong>Pseudo-labelling</strong></span> | A technique in which a model generates labels for unlabelled examples, and selected generated labels are then used as additional training targets. | **No formal definition identified** in the selected standards. The technique is described here as one application of semi-supervised learning. |
| <span id="glossary-consistency-regularisation"><strong>Consistency regularisation</strong></span> | A semi-supervised learning technique that encourages a model to produce consistent predictions for different augmented versions of the same unlabelled input. | **No formal definition identified** in the selected standards. |
| <span id="glossary-confirmation-bias"><strong>Confirmation bias in pseudo-labelling</strong></span> | The risk that a model's initial errors are repeated in its generated pseudo-labels and reinforced when those labels are reused for training. | **No formal definition identified** in the selected standards. This is a learning-related failure mode explained in Section 2.5. |

### Unsupervised learning methods

| Term | Definition | Standard source / status |
|---|---|---|
| <span id="glossary-cluster"><strong>Cluster and clustering</strong></span> | A cluster is a group of data elements that share common attributes. Clustering is the task of grouping data elements according to similarities or distances between them, without relying on supplied class labels. | **Standard definition for cluster:** [ISO/IEC 23053:2022, 3.3.2](https://www.iso.org/standard/74438.html). **Standard context only for clustering:** ISO/IEC 23053:2022, 6.2.4 discusses clustering as a machine-learning task. |
| <span id="glossary-kmeans"><strong>K-means clustering</strong></span> | An iterative clustering algorithm that assigns samples to a chosen number of clusters and updates each cluster centre based on the samples assigned to it. | **Standard context only:** [ISO/IEC 23053:2022, 6.2.4](https://www.iso.org/standard/74438.html) discusses clustering; no formal definition of K-means was identified in the selected standards. |
| <span id="glossary-dimensionality-reduction"><strong>Dimensionality reduction</strong></span> | A process that maps data represented by many variables or features into a representation with fewer dimensions, ideally retaining information relevant to the task. | **Standard context only:** [ISO/IEC 23053:2022, 6.2.6](https://www.iso.org/standard/74438.html) describes dimensionality reduction as a machine-learning task; no separate Clause 3 definition was identified. |
| <span id="glossary-anomaly-detection"><strong>Anomaly detection</strong></span> | The identification of data samples or observations that differ significantly from an expected or learned pattern. | **Standard context only:** [ISO/IEC 23053:2022, 6.2.5](https://www.iso.org/standard/74438.html) discusses anomaly detection as a machine-learning task; no separate Clause 3 definition was identified. |

### Reinforcement learning

| Term | Definition | Standard source / status |
|---|---|---|
| <span id="glossary-mdp"><strong>Markov decision process (MDP)</strong></span> | A mathematical framework for sequential decision-making. It represents the decision problem using states, actions, transition probabilities, rewards and a discount factor. | **Standard context only:** [ISO/IEC 23053:2022, 4 and 7.6](https://www.iso.org/standard/74438.html) includes MDP in its abbreviated terms and discusses reinforcement learning; no separate Clause 3 definition was identified. |
| <span id="glossary-agent-environment"><strong>Agent and environment</strong></span> | The agent is the learning system that selects actions. The environment is the system or context with which the agent interacts and from which it receives observations and rewards. | **Standard definition for AI agent:** [ISO/IEC 22989:2022, 3.1.1](https://www.iso.org/standard/74296.html). **Standard context only for environment:** ISO/IEC 22989:2022, 3.3.9 describes interaction with an environment as part of reinforcement learning. |
| <span id="glossary-rl-elements"><strong>State, action, transition model, reward function and policy</strong></span> | The state describes the information available to the agent; an action is a decision it can take; the transition model describes the resulting state changes; the reward function provides feedback; and the policy specifies how the agent selects actions. | **Standard context only:** [ISO/IEC 22989:2022, 3.3.9](https://www.iso.org/standard/74296.html) defines reinforcement learning through action sequences, reward and interaction with an environment. The individual MDP elements are explained in ISO/IEC 23053:2022, 7.6. |
| <span id="glossary-online-offline-rl"><strong>Online and offline reinforcement learning</strong></span> | Online reinforcement learning updates a policy using interaction with the environment. Offline reinforcement learning learns from a fixed dataset of previously collected interactions without further exploratory interaction during training. | **No formal definition identified** for these two terms in the selected standards. |
| <span id="glossary-reward-shaping"><strong>Reward shaping</strong></span> | The design or modification of reward feedback to encourage selected behaviours or guide learning towards a desired objective. | **No formal definition identified** in the selected standards. |
| <span id="glossary-reward-hacking"><strong>Reward hacking</strong></span> | A failure mode in which an agent achieves a high value for the specified reward while behaving in an unintended or undesirable way. | **No formal definition identified** in the selected standards. The term is used here to describe a risk arising from incomplete or poorly specified reward objectives. |

### Imitation learning and distribution shift

| Term | Definition | Standard source / status |
|---|---|---|
| <span id="glossary-behaviour-cloning"><strong>Behaviour cloning and expert demonstrations</strong></span> | Behaviour cloning treats imitation learning as a supervised-learning problem: a model is trained to map expert-observed states to the actions demonstrated by the expert. | **No formal definition identified** in the selected standards for behaviour cloning or expert demonstrations. |
| <span id="glossary-state-action-pair"><strong>State–action pair</strong></span> | A training example containing an observed state and the action selected by an expert or policy for that state. | **No formal definition identified** in the selected standards. This is the data representation used in the imitation-learning formulation in Section 2.7. |
| <span id="glossary-distributional-shift"><strong>Distributional shift</strong></span> | A difference between the distribution of states or inputs encountered during training and the distribution encountered during deployment. | **Standard context only:** [ISO/PAS 8800:2024, 3.2.3 and 11.4.3.2](https://www.iso.org/standard/83303.html) discuss dataset insufficiencies and data-distribution errors; the term *distributional shift* is not separately defined in the selected standards. |
| <span id="glossary-compounding-error"><strong>Compounding error</strong></span> | The accumulation of prediction errors during sequential operation. In imitation learning, an early error can move the system into a state that was not represented in expert demonstrations, increasing the likelihood of further errors. | **No formal definition identified** in the selected standards. |
| <span id="glossary-dagger"><strong>DAgger (Dataset Aggregation)</strong></span> | An iterative imitation-learning method in which the learned policy is run, an expert labels the states actually visited, and the resulting corrective examples are added to the training dataset. | **No formal definition identified** in the selected standards. The method is described in the imitation-learning literature cited in Further Reading. |
| <span id="glossary-iid"><strong>Independent and identically distributed (i.i.d.)</strong></span> | A statistical assumption that samples are independent of one another and drawn from the same probability distribution. | **No formal definition identified** in the selected standards. The abbreviation is used in Section 2.10 to contrast the supervised-learning setting with sequential imitation-learning deployment. |

### Transfer learning and domain adaptation

| Term | Definition | Standard source / status |
|---|---|---|
| <span id="glossary-source-target"><strong>Source and target task or domain</strong></span> | The source task or domain is where the reusable knowledge originates. The target task or domain is where that knowledge is applied or adapted. | **Standard context only:** [ISO/IEC 23053:2022, 7.7](https://www.iso.org/standard/74438.html) discusses transferring a pretrained model to a similar task in a different domain; no separate definitions of source and target domain were identified. |
| <span id="glossary-transfer-types"><strong>Inductive, transductive and unsupervised transfer learning</strong></span> | Inductive transfer uses source-task knowledge to support a different target task; transductive transfer applies knowledge across domains while retaining the same task; unsupervised transfer addresses settings in which labelled data are unavailable for both source and target tasks. | **No formal definitions identified** for these transfer-learning subtypes in the selected standards. |
| <span id="glossary-homogeneous-heterogeneous-transfer"><strong>Homogeneous and heterogeneous transfer learning</strong></span> | Homogeneous transfer applies when source and target feature and label spaces are compatible. Heterogeneous transfer addresses differences between those spaces and may require an explicit mapping or alignment. | **No formal definitions identified** in the selected standards. |
| <span id="glossary-fine-tuning"><strong>Fine-tuning and feature extraction</strong></span> | Fine-tuning adapts a pretrained model to a target task. Feature extraction keeps the pretrained model fixed and uses its representations as inputs to a newly trained task-specific component; partial and full fine-tuning update different portions of the pretrained model. | **Standard context only:** [ISO/IEC 23053:2022, 7.7](https://www.iso.org/standard/74438.html) discusses use of pretrained models in transfer learning; no formal definitions of fine-tuning or feature extraction were identified in the selected standards. |
| <span id="glossary-domain-adaptation"><strong>Task transfer and domain adaptation</strong></span> | Task transfer adapts knowledge from one prediction task to another. Domain adaptation addresses a change in the data distribution or operating domain while the prediction task remains similar. | **Standard context only:** [ISO/IEC 23053:2022, 7.7](https://www.iso.org/standard/74438.html) discusses transfer between tasks and domains; no separate definitions of these terms were identified. |
| <span id="glossary-sim-to-real"><strong>Sim-to-real gap</strong></span> | Differences between simulated and real-world data, dynamics or sensor behaviour that can cause a model trained in simulation to perform differently in real operation. | **No formal definition identified** in the selected standards. |
| <span id="glossary-negative-transfer"><strong>Negative transfer</strong></span> | A situation in which transferring knowledge from a source task or domain reduces performance on the target task or domain compared with an appropriate target-specific training approach. | **No formal definition identified** in the selected standards. |
| <span id="glossary-in-out-distribution"><strong>In-distribution and out-of-distribution data</strong></span> | In-distribution data contain task-relevant features that are sufficiently represented in the training dataset. Out-of-distribution data contain task-relevant features that are absent or insufficiently represented and can therefore lead to AI errors. | **Standard definitions:** [ISO/PAS 8800:2024, 3.2.6 and 3.2.8](https://www.iso.org/standard/83303.html). The standard also cautions that being in-distribution does not guarantee a correct model output. |

### Standards reviewed and scope notes

The references below are the standards-level sources used for the entries above. The glossary uses only clauses that directly define a term or explicitly discuss the concept; it does not infer a definition merely because a standard is relevant to AI in general.

- [ISO/IEC 22989:2022 — Information technology — Artificial intelligence — Artificial intelligence concepts and terminology](https://www.iso.org/standard/74296.html): the primary terminology source for supervised, unsupervised, semi-supervised and reinforcement learning, as well as data annotation, labels, ground truth and training data.
- [ISO/IEC 23053:2022 — Framework for Artificial Intelligence (AI) Systems Using Machine Learning (ML)](https://www.iso.org/standard/74438.html): the main framework source for the six learning approaches discussed in Clauses 7.2–7.7. Its Clause 3 also defines *cluster* and *unlabelled*.
- [ISO/PAS 8800:2024 — Road vehicles — Safety and artificial intelligence](https://www.iso.org/standard/83303.html): the automotive safety source for ground truth, training datasets, in-distribution and out-of-distribution data, and dataset insufficiencies.
- [ISO/IEC TR 24029-1:2021 — Assessment of the robustness of neural networks — Part 1: Overview](https://www.iso.org/obp/ui?_escaped_fragment_=iso%3Astd%3Aiso-iec%3Atr%3A24029%3A-1%3Aed-1%3Av1%3Aen): relevant to neural-network robustness assessment, but not a primary source for the learning-paradigm terminology in this chapter.

### Mathematical notation

The same symbol can have different meanings in different contexts. The definitions below follow the usage in this chapter. In particular, \(\gamma\) denotes the reinforcement-learning discount factor here; Chapter 3 uses \(\gamma\) as the learnable scale parameter in its normalisation equation.

| Symbol | Meaning in this chapter |
|---|---|
| <span id="notation-state-space">\(\mathcal{S}\)</span> | The set of possible states in the reinforcement-learning environment. |
| <span id="notation-action-space">\(\mathcal{A}\)</span> | The set of actions available to the agent. |
| <span id="notation-state-action">\(s_t\), \(a_t\), \(s_{t+1}\)</span> | The state at time \(t\), the action taken at that time, and the resulting next state. |
| <span id="notation-transition-model">\(P(s'\mid s,a)\)</span> | The transition model: the probability of reaching state \(s'\) after taking action \(a\) in state \(s\). |
| <span id="notation-reward-function">\(R(s,a)\)</span> | The reward associated with taking action \(a\) in state \(s\). |
| <span id="notation-discount-factor">\(\gamma\)</span> | The discount factor, which determines the relative contribution of future rewards to the cumulative return. |
| <span id="notation-policy">\(\pi(a\mid s)\)</span> | The policy: the probability of selecting action \(a\) when the agent is in state \(s\). |
| <span id="notation-optimal-policy">\(\pi^{*}\)</span> | An optimal policy for the stated reward objective. |
| <span id="notation-policy-expectation">\(\mathbb{E}_{\pi}\)</span> | The expected value over trajectories generated by following policy \(\pi\). |
| <span id="notation-self-supervised-target">\(\tilde{y}\)</span> | A training target derived automatically from the input data for a self-supervised learning task. |
