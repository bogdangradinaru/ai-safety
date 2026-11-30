
# 3. AI Model Architectures and Technologies

## 3.1 Introduction

In Chapter 2 we saw *how* a model can be taught: with labels, without labels, through rewards, or by expert imitation. In this chapter we look at the anatomy of a neural network and answer the *what* (as model structural parts) question.

A [**neural network**](#glossary-neural-network) is a parameterised (a term used frequently throughout this book) computational model consisting of interconnected processing operations, typically organised into [layers](#glossary-layer). Each layer transforms its input using mathematical operations such as weighted linear or convolutional transformations and activation functions; some architectures also use attention mechanisms, introduced later in this chapter. The model's parameters, primarily weights and biases, are learnable: their values are adjusted during training to minimise a specified loss function. Once trained, the network maps input data to outputs. These outputs can support tasks such as object classification and detection (including bounding boxes), semantic segmentation (pixel-level classification), and trajectory prediction.

Neural networks are the central computational model underlying deep learning. Deep learning uses neural networks with multiple layers to learn increasingly complex representations from data. The architectures, training methods, and deployment considerations discussed throughout this book build on, extend, or apply these models.

Let us start with a little math without making it too scary. Recall from Section 2.2 that training means finding the [parameters](#glossary-model-parameters) [$\theta$](#notation-theta) that make a [loss function](#glossary-loss-function) small, as above. In the objective below, [$f_\theta$](#notation-f-theta) is the model function, [$x_i$](#notation-data) and [$y_i$](#notation-data) are the input and target for example $i$, [$N$](#notation-dataset-size) is the number of examples, and [$\mathcal{L}$](#notation-loss) is the loss function. This objective expresses the training goal mathematically:

$$
\theta^{*} = \arg\min_{\theta} \; \frac{1}{N}\sum_{i=1}^{N} \mathcal{L}\big(f_\theta(x_i),\, y_i\big)
$$

#### Try it: the simplest possible $f_\theta$ — [linear regression](#glossary-linear-regression)

Here, [$\hat y$](#notation-data) denotes the predicted value and $y$ the target.

Before opening up a full neural network, it helps to see this formula at work in its simplest case: $f_\theta(x) = wx + b$ (a straight line) with $\mathcal{L} = (\hat y - y)^2$. This is ordinary **linear regression** — one [weight](#glossary-model-parameters) [$w$](#notation-weight-bias), one [bias](#glossary-model-parameters) [$b$](#notation-weight-bias), no [activation function](#glossary-activation-function).

Edit the points below and watch $w$, $b$ and the [mean squared error](#glossary-loss-function) update live.

<div id="lr-widget" class="aisafety-widget">
<div class="aisw-controls">
<button type="button" data-lr-preset="clean">Clean linear trend</button>
<button type="button" data-lr-preset="outlier">With an outlier</button>
<button type="button" data-lr-preset="curved">Curved data</button>
<button type="button" data-lr-preset="clear">Clear points</button>
<label><input type="checkbox" id="lr-residuals"> show residuals</label>
</div>
<canvas id="lr-canvas" width="680" height="380"></canvas>
<p class="aisw-hint">Click empty space to add a point. At least two points are needed to calculate linear regression; double-click a point to remove it. The line represents the regression equation <i>wx + b</i>. The weight <i>w</i>, or slope, determines the line's inclination. The bias <i>b</i>, or intercept, determines where the line crosses the vertical axis: larger values move the line higher, while smaller values move it lower. MSE is the mean squared error, calculated as the mean of the squared distance between each point and the line; larger values indicate a greater overall deviation from the line.</p>
<div id="lr-stats" class="aisw-stats"></div>
</div>

The widget also reports [$R^2$](#notation-regression-metrics), the coefficient of determination, as a measure of how well the fitted line explains the variation in the points.

<script>
(function () {
  const canvas = document.getElementById("lr-canvas");
  const ctx = canvas.getContext("2d");
  const statsEl = document.getElementById("lr-stats");
  const residualsBox = document.getElementById("lr-residuals");

  const xMin = 0, xMax = 10, yMin = 0, yMax = 10;
  const pad = 36;

  const presets = {
    clean:   [[1,1.8],[2,2.6],[3,4.1],[4,4.7],[5,5.9],[6,6.6],[7,7.4],[8,8.3]],
    outlier: [[1,1.8],[2,2.6],[3,4.1],[4,4.7],[5,5.9],[6,6.6],[7,7.4],[8,0.5]],
    curved:  [[1,1.0],[2,1.3],[3,2.0],[4,3.3],[5,5.2],[6,7.6],[7,9.3],[8,9.8]],
  };

  let points = presets.clean.map(([x, y]) => ({ x, y }));
  let dragIndex = -1;

  function toPx(x, y) {
    const w = canvas.width, h = canvas.height;
    return [
      pad + (x - xMin) / (xMax - xMin) * (w - 2 * pad),
      h - pad - (y - yMin) / (yMax - yMin) * (h - 2 * pad),
    ];
  }
  function toData(px, py) {
    const w = canvas.width, h = canvas.height;
    return [
      xMin + (px - pad) / (w - 2 * pad) * (xMax - xMin),
      yMin + (h - pad - py) / (h - 2 * pad) * (yMax - yMin),
    ];
  }

  function fitLine() {
    const n = points.length;
    if (n < 2) return { w: 0, b: n ? points[0].y : 0, mse: NaN, r2: NaN };
    const xbar = points.reduce((s, p) => s + p.x, 0) / n;
    const ybar = points.reduce((s, p) => s + p.y, 0) / n;
    let num = 0, den = 0;
    for (const p of points) { num += (p.x - xbar) * (p.y - ybar); den += (p.x - xbar) ** 2; }
    const w = den === 0 ? 0 : num / den;
    const b = ybar - w * xbar;
    let ssRes = 0, ssTot = 0;
    for (const p of points) {
      const pred = w * p.x + b;
      ssRes += (p.y - pred) ** 2;
      ssTot += (p.y - ybar) ** 2;
    }
    const mse = ssRes / n;
    const r2 = ssTot === 0 ? 1 : 1 - ssRes / ssTot;
    return { w, b, mse, r2 };
  }

  function draw() {
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // axes
    ctx.strokeStyle = "#d9dde5";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad, pad, w - 2 * pad, h - 2 * pad);

    const { w: slope, b: intercept, mse, r2 } = fitLine();

    // residuals
    if (residualsBox.checked && points.length >= 2) {
      ctx.strokeStyle = "#f2b8b5";
      for (const p of points) {
        const [px, py1] = toPx(p.x, p.y);
        const [, py2] = toPx(p.x, slope * p.x + intercept);
        ctx.beginPath(); ctx.moveTo(px, py1); ctx.lineTo(px, py2); ctx.stroke();
      }
    }

    // fitted line
    if (points.length >= 2) {
      const [x1, y1] = toPx(xMin, slope * xMin + intercept);
      const [x2, y2] = toPx(xMax, slope * xMax + intercept);
      ctx.strokeStyle = "#1d4ed8";
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    }

    // points
    ctx.fillStyle = "#1f2430";
    for (const p of points) {
      const [px, py] = toPx(p.x, p.y);
      ctx.beginPath(); ctx.arc(px, py, 5, 0, 2 * Math.PI); ctx.fill();
    }

    statsEl.innerHTML = points.length < 2
      ? "Add at least two points to fit a line."
      : `w (slope) = ${slope.toFixed(3)} &nbsp;|&nbsp; b (intercept) = ${intercept.toFixed(3)} &nbsp;|&nbsp; MSE = ${mse.toFixed(3)} &nbsp;|&nbsp; R² = ${r2.toFixed(3)}`;
  }

  function nearestIndex(px, py) {
    let best = -1, bestDist = 12; // px hit radius
    points.forEach((p, i) => {
      const [qx, qy] = toPx(p.x, p.y);
      const d = Math.hypot(qx - px, qy - py);
      if (d < bestDist) { bestDist = d; best = i; }
    });
    return best;
  }

  canvas.addEventListener("mousedown", (e) => {
    const rect = canvas.getBoundingClientRect();
    const px = (e.clientX - rect.left) * (canvas.width / rect.width);
    const py = (e.clientY - rect.top) * (canvas.height / rect.height);
    const idx = nearestIndex(px, py);
    if (idx >= 0) {
      dragIndex = idx;
    } else {
      const [x, y] = toData(px, py);
      if (x >= xMin && x <= xMax && y >= yMin && y <= yMax) {
        points.push({ x, y });
        dragIndex = points.length - 1;
      }
    }
    draw();
  });

  canvas.addEventListener("mousemove", (e) => {
    if (dragIndex < 0) return;
    const rect = canvas.getBoundingClientRect();
    const px = (e.clientX - rect.left) * (canvas.width / rect.width);
    const py = (e.clientY - rect.top) * (canvas.height / rect.height);
    const [x, y] = toData(px, py);
    points[dragIndex] = {
      x: Math.min(xMax, Math.max(xMin, x)),
      y: Math.min(yMax, Math.max(yMin, y)),
    };
    draw();
  });

  window.addEventListener("mouseup", () => { dragIndex = -1; });

  canvas.addEventListener("dblclick", (e) => {
    const rect = canvas.getBoundingClientRect();
    const px = (e.clientX - rect.left) * (canvas.width / rect.width);
    const py = (e.clientY - rect.top) * (canvas.height / rect.height);
    const idx = nearestIndex(px, py);
    if (idx >= 0) { points.splice(idx, 1); draw(); }
  });

  residualsBox.addEventListener("change", draw);

  document.querySelectorAll("#lr-widget [data-lr-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-lr-preset");
      points = key === "clear" ? [] : presets[key].map(([x, y]) => ({ x, y }));
      draw();
    });
  });

  draw();
})();
</script>

> **Note:** $w$ and $b$ above are computed with the closed-form least-squares solution, $w = \dfrac{\sum_i (x_i-\bar x)(y_i-\bar y)}{\sum_i (x_i-\bar x)^2}$, $b = \bar y - w\bar x$ — the direct solution for this simplest case of $f_\theta$. Section 3.3 introduces the general method ([gradient descent](#glossary-gradient-descent)) used when $f_\theta$ is a full neural network and no closed-form solution exists.

In this chapter, $f_\theta$ — the "model" — is opened up and explained. The chapter is organised in the order a beginner needs it:

1. **Building blocks** (Section 3.2): the small parts every neural network is made of.
2. **Training mechanics** (Section 3.3): how a network adjusts itself to make fewer mistakes.
3. [**Generalisation**](#glossary-generalisation) (Section 3.4): how to make sure the network also works on data it has never seen, including the settings ([hyperparameters](#glossary-hyperparameter)) that control training.
4. **Architecture families** (Section 3.5): [MLPs](#glossary-mlp), [CNNs](#glossary-cnn), [LSTMs](#glossary-rnn), [encoder–decoders](#glossary-encoder-decoder), [transformers](#glossary-transformer), [graph neural networks](#glossary-gnn), [point-cloud networks](#glossary-point-cloud) and [bird's-eye-view (BEV) networks](#glossary-bev).
5. **Putting it together** (Section 3.6): how the pieces combine into a complete perception network.

> **Note:** This chapter explains the ideas. Where each model is *used* in a vehicle is the subject of Chapter 4, how the models fit into a complete driving system is covered in Chapter 5, and how they are made small and fast enough to run on vehicle hardware is covered in Chapter 6.

## 3.2 Neural Network Building Blocks

### 3.2.1 The [neuron](#glossary-neuron)

The smallest unit of a neural network is the **neuron**. It receives some numbers as input, multiplies each one by a **weight** (how important that input is), adds the results together with a **bias** (a constant shift), and then passes the total through an **activation function** [$\phi$](#notation-activation):

$$
y = \phi\big(w_1 x_1 + w_2 x_2 + \dots + w_n x_n + b\big) = \phi\big(\mathbf{w}^\top \mathbf{x} + b\big)
$$

You can think of a neuron as a tiny calculator that makes a small decision, such as "does this part of the image look like an edge?".

Writing the weighted sum as $z = \mathbf{w}^\top\mathbf{x} + b$, the activation choices in the interactive example are:

| Activation | Function $\phi(z)$ |
|---|---|
| **None** | $z$ |
| **ReLU** | $\max(0, z)$ |
| **Sigmoid** | $\dfrac{1}{1 + e^{-z}}$ |
| **Tanh** | $\dfrac{e^z - e^{-z}}{e^z + e^{-z}}$ |

Section 3.2.4 explains these activation functions in more detail.

<div id="neuron-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>w1 <input type="range" id="neuron-w1" min="-3" max="3" step="0.1" value="1"> <span id="neuron-w1-val">1.0</span></label>
<label>w2 <input type="range" id="neuron-w2" min="-3" max="3" step="0.1" value="-1"> <span id="neuron-w2-val">-1.0</span></label>
<label>b <input type="range" id="neuron-b" min="-5" max="5" step="0.1" value="0"> <span id="neuron-b-val">0.0</span></label>
<label>activation <select id="neuron-phi"><option value="none">none</option><option value="relu">ReLU</option><option value="sigmoid" selected>Sigmoid</option><option value="tanh">Tanh</option></select></label>
</div>
<canvas id="neuron-canvas" width="420" height="420"></canvas>
<div class="aisw-hint">
<p>This example illustrates how a single neuron with two inputs, <i>x</i><sub>1</sub> and <i>x</i><sub>2</sub>, transforms them into an output, and how its weights <i>w</i><sub>1</sub> and <i>w</i><sub>2</sub> and bias <i>b</i> determine that transformation.</p>
<p><strong>Sliders:</strong></p>
<ul>
<li><strong><i>w</i><sub>1</sub>:</strong> Controls how strongly input <i>x</i><sub>1</sub> influences the weighted sum. A positive value increases the weighted sum as <i>x</i><sub>1</sub> increases while <i>x</i><sub>2</sub> remains constant.</li>
<li><strong><i>w</i><sub>2</sub>:</strong> Controls the influence of input <i>x</i><sub>2</sub>. A positive value increases the weighted sum as <i>x</i><sub>2</sub> increases; a negative value decreases it.</li>
<li><strong><i>b</i>:</strong> Adds a constant offset to the weighted sum. Changing it shifts the position of the zero pre-activation contour.</li>
</ul>
<p><strong>Visualisation:</strong></p>
<ul>
<li>Each point in the plot represents one possible combination of inputs <i>x</i><sub>1</sub> and <i>x</i><sub>2</sub>.</li>
<li><strong>Blue</strong> indicates a lower neuron output, <strong>white</strong> an intermediate output, and <strong>red</strong> a higher output. The colours cover a continuous range scaled to the selected activation function; they do not represent probabilities or proportions of the input data.</li>
<li>The <strong>dark line</strong> is the zero pre-activation contour, where <i>z</i> = <i>w</i><sub>1</sub><i>x</i><sub>1</sub> + <i>w</i><sub>2</sub><i>x</i><sub>2</sub> + <i>b</i> = 0.</li>
<li>You will notice while all 3 parameters, weights <i>w1</i> and <i>w2</i>, and bias <i>b</i>, are close to 0, activation is very low, meaning background will become white. Having constant <i>w1</i> and <i>w2</i>, and sliding only the bias <i>b</i> will make the dark line (zero pre-activation contour) to move towards more red (high activation) or blue (low activation) background. </li>
</ul>
<p><strong>Activation function:</strong> Selecting a different function changes how the weighted sum is transformed into the neuron output. Observe the resulting changes in output values and colour distribution. The zero pre-activation contour remains unchanged because it is determined by the weights and bias, not by the activation function.</p>
</div>
<div id="neuron-stats" class="aisw-stats"></div>
</div>

<script>
(function () {
  const canvas = document.getElementById("neuron-canvas");
  const ctx = canvas.getContext("2d");
  const statsEl = document.getElementById("neuron-stats");
  const w1Input = document.getElementById("neuron-w1");
  const w2Input = document.getElementById("neuron-w2");
  const bInput = document.getElementById("neuron-b");
  const phiSelect = document.getElementById("neuron-phi");
  const w1Val = document.getElementById("neuron-w1-val");
  const w2Val = document.getElementById("neuron-w2-val");
  const bVal = document.getElementById("neuron-b-val");

  const xMin = -5, xMax = 5, yMin = -5, yMax = 5;
  const pad = 30;
  const cells = 50;
  let probe = null;

  function phi(name, z) {
    switch (name) {
      case "relu": return Math.max(0, z);
      case "sigmoid": return 1 / (1 + Math.exp(-z));
      case "tanh": return Math.tanh(z);
      default: return z;
    }
  }

  function rangeFor(name) {
    switch (name) {
      case "relu": return [0, 5];
      case "sigmoid": return [0, 1];
      case "tanh": return [-1, 1];
      default: return [-5, 5];
    }
  }

  function toPx(x, y) {
    const w = canvas.width, h = canvas.height;
    return [
      pad + (x - xMin) / (xMax - xMin) * (w - 2 * pad),
      h - pad - (y - yMin) / (yMax - yMin) * (h - 2 * pad),
    ];
  }
  function toData(px, py) {
    const w = canvas.width, h = canvas.height;
    return [
      xMin + (px - pad) / (w - 2 * pad) * (xMax - xMin),
      yMin + (h - pad - py) / (h - 2 * pad) * (yMax - yMin),
    ];
  }

  function colorFor(t) {
    t = Math.min(1, Math.max(0, t));
    let r, g, b;
    if (t < 0.5) {
      const k = t / 0.5;
      r = Math.round(59 + k * (255 - 59));
      g = Math.round(130 + k * (255 - 130));
      b = Math.round(246 + k * (255 - 246));
    } else {
      const k = (t - 0.5) / 0.5;
      r = 255;
      g = Math.round(255 - k * (255 - 68));
      b = Math.round(255 - k * (255 - 68));
    }
    return `rgb(${r},${g},${b})`;
  }

  function draw() {
    const w1 = parseFloat(w1Input.value);
    const w2 = parseFloat(w2Input.value);
    const b = parseFloat(bInput.value);
    const phiName = phiSelect.value;
    w1Val.textContent = w1.toFixed(1);
    w2Val.textContent = w2.toFixed(1);
    bVal.textContent = b.toFixed(1);

    const [lo, hi] = rangeFor(phiName);
    const w = canvas.width, h = canvas.height;
    const cellW = (w - 2 * pad) / cells;
    const cellH = (h - 2 * pad) / cells;

    for (let i = 0; i < cells; i++) {
      for (let j = 0; j < cells; j++) {
        const x1 = xMin + (i + 0.5) / cells * (xMax - xMin);
        const x2 = yMin + (j + 0.5) / cells * (yMax - yMin);
        const z = w1 * x1 + w2 * x2 + b;
        const y = phi(phiName, z);
        const t = (y - lo) / (hi - lo);
        ctx.fillStyle = colorFor(t);
        const px = pad + i * cellW;
        const py = h - pad - (j + 1) * cellH;
        ctx.fillRect(px, py, cellW + 1, cellH + 1);
      }
    }

    ctx.strokeStyle = "#1f2430";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad, pad, w - 2 * pad, h - 2 * pad);

    ctx.strokeStyle = "#1f2430";
    ctx.lineWidth = 2;
    ctx.beginPath();
    if (Math.abs(w2) > 1e-6) {
      const [x1a, y1a] = toPx(xMin, -(w1 * xMin + b) / w2);
      const [x2a, y2a] = toPx(xMax, -(w1 * xMax + b) / w2);
      ctx.moveTo(x1a, y1a); ctx.lineTo(x2a, y2a);
    } else if (Math.abs(w1) > 1e-6) {
      const xb = -b / w1;
      const [x1a, y1a] = toPx(xb, yMin);
      const [x2a, y2a] = toPx(xb, yMax);
      ctx.moveTo(x1a, y1a); ctx.lineTo(x2a, y2a);
    }
    ctx.stroke();

    let statsHtml = `w1 = ${w1.toFixed(1)}, w2 = ${w2.toFixed(1)}, b = ${b.toFixed(1)}, φ = ${phiName}`;
    if (probe) {
      const z = w1 * probe.x1 + w2 * probe.x2 + b;
      const y = phi(phiName, z);
      const [px, py] = toPx(probe.x1, probe.x2);
      ctx.fillStyle = "#1f2430";
      ctx.beginPath(); ctx.arc(px, py, 5, 0, 2 * Math.PI); ctx.fill();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke();
      statsHtml += `<br>probe: x1 = ${probe.x1.toFixed(2)}, x2 = ${probe.x2.toFixed(2)} &rarr; z = ${z.toFixed(2)}, y = φ(z) = ${y.toFixed(3)}`;
    }
    statsEl.innerHTML = statsHtml;
  }

  canvas.addEventListener("mousedown", (e) => {
    const rect = canvas.getBoundingClientRect();
    const px = (e.clientX - rect.left) * (canvas.width / rect.width);
    const py = (e.clientY - rect.top) * (canvas.height / rect.height);
    const [x1, x2] = toData(px, py);
    probe = { x1, x2 };
    draw();
  });

  [w1Input, w2Input, bInput, phiSelect].forEach((el) => el.addEventListener("input", draw));
  phiSelect.addEventListener("change", draw);

  draw();
})();
</script>

### 3.2.2 Weights and biases

**Weights** and **biases** are the "knobs" of the network. At the start of training they have arbitrary values and the network's answers are poor. Training is the process of turning all these knobs, little by little, until the answers become good. A modern network can have millions or billions of such knobs. Together they are called the model **parameters**, written $\theta$.

### 3.2.3 [Layers](#glossary-layer)

Neurons are arranged in rows called **layers**:

- The **input layer** receives the data (for example, the pixel values of an image).
- One or more **hidden layers** process the data step by step.
- The **output layer** produces the answer (for example, "pedestrian" or "car").

If a layer has [$n_{in}$](#notation-layer-size) inputs and [$n_{out}$](#notation-layer-size) neurons, all of its weights can be written as a matrix [$W$](#notation-weight-matrix) and a bias vector [$\mathbf b$](#notation-weight-matrix); the layer computes:

$$
\mathbf{h} = \phi\big(W\mathbf{x} + \mathbf{b}\big)
$$

Such a layer has $n_{in} \times n_{out}$ weights and $n_{out}$ biases. For example, a layer taking 100 numbers and producing 50 has $100 \times 50 + 50 = 5\,050$ parameters.

A network with many hidden layers is called a **deep** network, which is where the term [*deep learning*](#glossary-deep-learning) comes from. Early layers tend to learn simple patterns, and later layers combine them into more complex ones.

<div id="layer-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>n_in <input type="range" id="layer-nin" min="1" max="6" step="1" value="3"> <span id="layer-nin-val">3</span></label>
<label>hidden layers <select id="layer-hidden-count"><option value="0" selected>0</option><option value="1">1</option><option value="2">2</option><option value="3">3</option></select></label>
<label>hidden size <input type="range" id="layer-hidden-size" min="1" max="6" step="1" value="4"> <span id="layer-hidden-size-val">4</span></label>
<label>n_out <input type="range" id="layer-nout" min="1" max="6" step="1" value="4"> <span id="layer-nout-val">4</span></label>
</div>
<canvas id="layer-canvas" width="640" height="360"></canvas>
<div class="aisw-controls">
<label id="layer-selected-label">Click an edge to edit its weight.</label>
<label>weight <input type="number" id="layer-weight-input" step="0.1" style="width:5rem;" disabled></label>
</div>
<p class="aisw-hint">Every node in one column connects to every node in the next (this is why is called fully connected network - FCN). Edge colour and thickness reflect each weight's value, but this is not main purpose of the example. Its intent is to illstrate how number of parameters, for an entire network, is changing based on different sizes, of input and output neurons, as well as hidden layers. Example considers each neuron uses a basic activation function, consisting of 2 parameters. Clicking a line, a neural network "edge", enables selecting and chosing different value for its weight. However setting a specific value will not impact total number of parameters</p>
<div id="layer-stats" class="aisw-stats"></div>
</div>

<script>
(function () {
  const canvas = document.getElementById("layer-canvas");
  const ctx = canvas.getContext("2d");
  const statsEl = document.getElementById("layer-stats");
  const ninInput = document.getElementById("layer-nin");
  const noutInput = document.getElementById("layer-nout");
  const hiddenCountSelect = document.getElementById("layer-hidden-count");
  const hiddenSizeInput = document.getElementById("layer-hidden-size");
  const ninVal = document.getElementById("layer-nin-val");
  const noutVal = document.getElementById("layer-nout-val");
  const hiddenSizeVal = document.getElementById("layer-hidden-size-val");
  const selectedLabel = document.getElementById("layer-selected-label");
  const weightInput = document.getElementById("layer-weight-input");

  const pad = 30, leftMargin = 70;
  let sizes = [];
  let weights = [];
  let selected = null;

  function nodePositions(n, x, h) {
    const positions = [];
    for (let i = 0; i < n; i++) {
      const y = n === 1 ? h / 2 : pad + (i / (n - 1)) * (h - 2 * pad);
      positions.push([x, y]);
    }
    return positions;
  }

  function colFor(index, total, w) {
    if (total === 1) return leftMargin;
    return leftMargin + index * ((w - 2 * leftMargin) / (total - 1));
  }

  function columnsFor(w, h) {
    return sizes.map((size, l) => ({
      size,
      nodes: nodePositions(size, colFor(l, sizes.length, w), h),
    }));
  }

  function layerLabel(l) {
    if (l === 0) return "x";
    if (l === sizes.length - 1) return "o";
    return "h";
  }

  function rebuild() {
    const nIn = parseInt(ninInput.value, 10);
    const nOut = parseInt(noutInput.value, 10);
    const hiddenCount = parseInt(hiddenCountSelect.value, 10);
    const hiddenSize = parseInt(hiddenSizeInput.value, 10);
    ninVal.textContent = nIn;
    noutVal.textContent = nOut;
    hiddenSizeVal.textContent = hiddenSize;

    sizes = [nIn];
    for (let i = 0; i < hiddenCount; i++) sizes.push(hiddenSize);
    sizes.push(nOut);

    weights = [];
    for (let l = 0; l < sizes.length - 1; l++) {
      const mat = [];
      for (let i = 0; i < sizes[l]; i++) {
        const row = [];
        for (let j = 0; j < sizes[l + 1]; j++) row.push(1);
        mat.push(row);
      }
      weights.push(mat);
    }
    selected = null;
    updateSelectedUi();
  }

  function colorForWeight(v) {
    const t = Math.min(1, Math.max(0, v / 3 * 0.5 + 0.5));
    let r, g, b;
    if (t < 0.5) {
      const k = t / 0.5;
      r = Math.round(59 + k * (255 - 59)); g = Math.round(130 + k * (255 - 130)); b = Math.round(246 + k * (255 - 246));
    } else {
      const k = (t - 0.5) / 0.5;
      r = 255; g = Math.round(255 - k * (255 - 68)); b = Math.round(255 - k * (255 - 68));
    }
    return `rgb(${r},${g},${b})`;
  }

  function draw() {
    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    const columns = columnsFor(w, h);

    for (let l = 0; l < columns.length - 1; l++) {
      for (let i = 0; i < columns[l].nodes.length; i++) {
        for (let j = 0; j < columns[l + 1].nodes.length; j++) {
          const [x1, y1] = columns[l].nodes[i];
          const [x2, y2] = columns[l + 1].nodes[j];
          const v = weights[l][i][j];
          const isSel = selected && selected.layer === l && selected.from === i && selected.to === j;
          ctx.strokeStyle = isSel ? "#1f2430" : colorForWeight(v);
          ctx.lineWidth = isSel ? 3 : Math.min(4, 0.6 + Math.abs(v));
          ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
        }
      }
    }

    columns.forEach((col, l) => {
      col.nodes.forEach(([x, y], i) => {
        ctx.fillStyle = "#1f2430";
        ctx.beginPath(); ctx.arc(x, y, 10, 0, 2 * Math.PI); ctx.fill();
        ctx.fillStyle = "#fff";
        ctx.font = "11px sans-serif";
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(layerLabel(l) + (i + 1), x, y);
      });
    });

    let totalParams = 0;
    const breakdown = [];
    for (let l = 0; l < sizes.length - 1; l++) {
      const wCount = sizes[l] * sizes[l + 1];
      const bCount = sizes[l + 1];
      totalParams += wCount + bCount;
      breakdown.push(`${sizes[l]}&times;${sizes[l + 1]}+${sizes[l + 1]}`);
    }
    statsEl.innerHTML = `layer sizes: ${sizes.join(" &rarr; ")} &nbsp;|&nbsp; parameters per layer: ${breakdown.join(" + ")} &nbsp;|&nbsp; total = ${totalParams}`;
  }

  function updateSelectedUi() {
    if (selected) {
      const v = weights[selected.layer][selected.from][selected.to];
      selectedLabel.textContent = `Selected: ${layerLabel(selected.layer)}${selected.from + 1} -> ${layerLabel(selected.layer + 1)}${selected.to + 1}`;
      weightInput.disabled = false;
      weightInput.value = v;
    } else {
      selectedLabel.textContent = "Click an edge to edit its weight.";
      weightInput.disabled = true;
      weightInput.value = "";
    }
  }

  function distToSegment(px, py, x1, y1, x2, y2) {
    const dx = x2 - x1, dy = y2 - y1;
    const len2 = dx * dx + dy * dy;
    let t = len2 === 0 ? 0 : ((px - x1) * dx + (py - y1) * dy) / len2;
    t = Math.max(0, Math.min(1, t));
    const projX = x1 + t * dx, projY = y1 + t * dy;
    return Math.hypot(px - projX, py - projY);
  }

  function nearestEdge(px, py) {
    const columns = columnsFor(canvas.width, canvas.height);
    let best = null, bestDist = 10;
    for (let l = 0; l < columns.length - 1; l++) {
      for (let i = 0; i < columns[l].nodes.length; i++) {
        for (let j = 0; j < columns[l + 1].nodes.length; j++) {
          const [x1, y1] = columns[l].nodes[i];
          const [x2, y2] = columns[l + 1].nodes[j];
          const d = distToSegment(px, py, x1, y1, x2, y2);
          if (d < bestDist) { bestDist = d; best = { layer: l, from: i, to: j }; }
        }
      }
    }
    return best;
  }

  canvas.addEventListener("click", (e) => {
    const rect = canvas.getBoundingClientRect();
    const px = (e.clientX - rect.left) * (canvas.width / rect.width);
    const py = (e.clientY - rect.top) * (canvas.height / rect.height);
    selected = nearestEdge(px, py);
    updateSelectedUi();
    draw();
  });

  weightInput.addEventListener("input", () => {
    if (!selected) return;
    const v = parseFloat(weightInput.value);
    weights[selected.layer][selected.from][selected.to] = isNaN(v) ? 0 : v;
    draw();
  });

  [ninInput, noutInput, hiddenSizeInput].forEach((el) => el.addEventListener("input", () => { rebuild(); draw(); }));
  hiddenCountSelect.addEventListener("change", () => { rebuild(); draw(); });

  rebuild();
  draw();
})();
</script>

### 3.2.4 Activation functions

An **activation function** is a small mathematical function applied to the output of each neuron.

**Why do we need it?** Without activation functions, a neuron only does multiplication and addition. Stacking many such layers would still be equivalent to a *single* multiplication and addition, so the network could only learn straight-line relationships. Activation functions bend the straight lines, which allows the network to learn complex, curved patterns.

| Function | Formula | Plain-language description | Typical use |
|---|---|---|---|
| **ReLU** | $\max(0, x)$ | Negative values become zero; positive values pass unchanged. This can help extract features such as vehicle edges, road boundaries, and pedestrian shapes. | Default choice in hidden layers of CNNs |
| **Leaky ReLU** | $\max(0.01x, x)$ | Similar to ReLU, but allows a small negative activation instead of suppressing it completely. | Detection networks (e.g. [YOLO](#glossary-yolo) variants) |
| **Sigmoid** | $\dfrac{1}{1+e^{-x}}$ | Squashes any number into the range 0 to 1. | Output of a yes/no decision |
| **Tanh** | $\dfrac{e^{x}-e^{-x}}{e^{x}+e^{-x}}$ | Squashes any number into the range −1 to 1. | Inside LSTM cells |
| **Softmax** | $\dfrac{e^{z_i}}{\sum_j e^{z_j}}$ | Turns a list of numbers into probabilities that add up to 100%. | Output of a multi-class classifier, for example to classify a detected traffic sign as a stop, yield, or speed-limit sign; the predicted class probabilities sum to 1. |
| **GELU / SiLU** | $x\,\Phi(x)$ / $x\,\sigma(x)$ | Smooth versions of ReLU. | Transformers and modern CNNs |

> [**The vanishing-gradient problem**](#glossary-gradient). Sigmoid and tanh become almost flat for very large or very small inputs. In a flat region, the signal used to teach the network (the gradient, Section 3.3) is close to zero, so early layers of a deep network barely learn. ReLU-type functions do not flatten for positive values, which is one reason they dominate modern networks.

The blue solid curve shows the activation output, $\phi(x)$, while the red dotted curve shows its derivative, $\phi'(x)$. The steeper the red curve is, the more derivative is sensitive to activation function. One can notice, e.g. for tanh activation function $\phi'(x)$ is steep while $x$ is between -1 and 1. In case of sigmoid activation function, its derivative is less steeper. Backpropagation uses gradients to determine how the model's parameters should change; the derivative of an activation function contributes to this calculation.

<div id="act-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>function <select id="act-fn"><option value="relu">ReLU</option><option value="lrelu">Leaky ReLU</option><option value="sigmoid" selected>Sigmoid</option><option value="tanh">Tanh</option><option value="gelu">GELU</option></select></label>
</div>
<canvas id="act-canvas" width="560" height="340"></canvas>
<p class="aisw-hint">Drag along the plot to probe a point x and read φ(x) (solid) and the numerically estimated slope φ'(x) (dashed). Watch the dashed line flatten near the tails for Sigmoid/Tanh but not for ReLU (this is because ReLU, along with all of its derivatives, leaky ReLU or GELU, are constant of linear functions)</p>
<div id="act-stats" class="aisw-stats"></div>
</div>

<script>
(function () {
  const canvas = document.getElementById("act-canvas");
  const ctx = canvas.getContext("2d");
  const statsEl = document.getElementById("act-stats");
  const fnSelect = document.getElementById("act-fn");

  const xMin = -5, xMax = 5;
  const pad = 36;
  let probeX = 1.5;
  let dragging = false;

  function phi(name, x) {
    switch (name) {
      case "relu": return Math.max(0, x);
      case "lrelu": return x >= 0 ? x : 0.01 * x;
      case "sigmoid": return 1 / (1 + Math.exp(-x));
      case "tanh": return Math.tanh(x);
      case "gelu": {
        const c = Math.sqrt(2 / Math.PI);
        return 0.5 * x * (1 + Math.tanh(c * (x + 0.044715 * x ** 3)));
      }
      default: return x;
    }
  }

  function derivative(name, x) {
    const h = 1e-3;
    return (phi(name, x + h) - phi(name, x - h)) / (2 * h);
  }

  function toPx(x, y, yMin, yMax, w, h) {
    return [
      pad + (x - xMin) / (xMax - xMin) * (w - 2 * pad),
      h - pad - (y - yMin) / (yMax - yMin) * (h - 2 * pad),
    ];
  }

  function draw() {
    const name = fnSelect.value;
    const w = canvas.width, hgt = canvas.height;
    ctx.clearRect(0, 0, w, hgt);

    const samples = [];
    const derivs = [];
    const n = 200;
    for (let i = 0; i <= n; i++) {
      const x = xMin + (i / n) * (xMax - xMin);
      samples.push([x, phi(name, x)]);
      derivs.push([x, derivative(name, x)]);
    }
    let yMin = Math.min(...samples.map((p) => p[1]), ...derivs.map((p) => p[1]));
    let yMax = Math.max(...samples.map((p) => p[1]), ...derivs.map((p) => p[1]));
    const margin = (yMax - yMin) * 0.1 || 0.5;
    yMin -= margin; yMax += margin;

    ctx.strokeStyle = "#d9dde5";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad, pad, w - 2 * pad, hgt - 2 * pad);
    const [zx1, zy1] = toPx(xMin, 0, yMin, yMax, w, hgt);
    const [zx2, zy2] = toPx(xMax, 0, yMin, yMax, w, hgt);
    ctx.beginPath(); ctx.moveTo(zx1, zy1); ctx.lineTo(zx2, zy2); ctx.stroke();

    ctx.strokeStyle = "#1d4ed8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    samples.forEach(([x, y], i) => {
      const [px, py] = toPx(x, y, yMin, yMax, w, hgt);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();

    ctx.strokeStyle = "#ef4444";
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    derivs.forEach(([x, y], i) => {
      const [px, py] = toPx(x, y, yMin, yMax, w, hgt);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    const [px, pyTop] = toPx(probeX, yMax, yMin, yMax, w, hgt);
    const [, pyBot] = toPx(probeX, yMin, yMin, yMax, w, hgt);
    ctx.strokeStyle = "#5b6475";
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(px, pyTop); ctx.lineTo(px, pyBot); ctx.stroke();
    ctx.setLineDash([]);

    const pVal = phi(name, probeX);
    const dVal = derivative(name, probeX);
    const [dotX, dotY] = toPx(probeX, pVal, yMin, yMax, w, hgt);
    ctx.fillStyle = "#1f2430";
    ctx.beginPath(); ctx.arc(dotX, dotY, 5, 0, 2 * Math.PI); ctx.fill();

    statsEl.innerHTML = `x = ${probeX.toFixed(2)} &nbsp;|&nbsp; φ(x) = ${pVal.toFixed(3)} &nbsp;|&nbsp; φ'(x) &asymp; ${dVal.toFixed(3)}`;
  }

  function setProbeFromEvent(e) {
    const rect = canvas.getBoundingClientRect();
    const px = (e.clientX - rect.left) * (canvas.width / rect.width);
    const x = xMin + (px - pad) / (canvas.width - 2 * pad) * (xMax - xMin);
    probeX = Math.min(xMax, Math.max(xMin, x));
    draw();
  }

  canvas.addEventListener("mousedown", (e) => { dragging = true; setProbeFromEvent(e); });
  canvas.addEventListener("mousemove", (e) => { if (dragging) setProbeFromEvent(e); });
  window.addEventListener("mouseup", () => { dragging = false; });
  fnSelect.addEventListener("change", draw);

  draw();
})();
</script>

### 3.2.5 [Convolution](#glossary-convolution) and [pooling](#glossary-pooling)

Images contain a lot of numbers (a $640 \times 640$ colour image has over a million). Connecting every pixel to every neuron would need far too many weights. **Convolution** solves this with a clever shortcut.

A **convolution** slides a small window — called a [**filter**](#glossary-convolution) or [**kernel**](#glossary-convolution), for example $3\times3$ pixels — across the image. At each position it multiplies the pixels under the window by the filter's weights and adds them up. The *same* filter is reused at every position, so the number of weights stays small, and a pattern (such as a vertical edge) is detected wherever it appears in the image. The result is called a [**feature map**](#glossary-convolution).

Three settings control a convolution:

- [**Kernel size**](#glossary-convolution) [$k$](#notation-convolution): Determines the size of the filter's window. For example, a 3x3 kernel looks at a neighbourhood of 3 pixels wide and 3 pixels high to calculate each output value. A larger kernel considers a wider neighbourhood, while a smaller kernel focuses on more local details. In the interactive example below, the kernel size is fixed at 3x3 and more options are available, depending on which image characteristic needs to be highlited e.g. horizontal, vertical edges, image bluring or sharpening. 
- [**Stride**](#glossary-convolution) [$s$](#notation-convolution): Determines how far the filter moves between two consecutive positions. With a stride of 1, the filter moves one pixel at a time, examining every possible position. With a stride of 2, it jumps two pixels at a time, skipping positions. A larger stride produces a smaller output feature map, reducing its spatial resolution and the amount of computation.
- [**Padding**](#glossary-convolution) [$p$](#notation-convolution): determines how many rows and columns of zeros are added around the image before applying the filter. Without padding (p=0), the filter can only be placed where its entire window fits inside the original image, so border regions receive less coverage. Adding padding e.g. p=1 for a 3x3 kernel, allows the filter to process positions closer to the image boundaries and helps preserve the output's spatial dimensions.

The output width (or height) for an input of size $n$ is:

$$
n_{out} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1
$$

<div id="conv-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>kernel <select id="conv-preset"><option value="vert">Vertical edge</option><option value="horiz">Horizontal edge</option><option value="blur">Blur</option><option value="sharpen">Sharpen</option><option value="identity">Identity</option></select></label>
<label>stride <select id="conv-stride"><option value="1" selected>1</option><option value="2">2</option></select></label>
<label>padding <select id="conv-pad"><option value="0" selected>0</option><option value="1">1</option></select></label>
<button type="button" id="conv-step">Step</button>
<button type="button" id="conv-auto">Auto-run</button>
<button type="button" id="conv-reset">Reset</button>
</div>
<div style="display:flex;gap:1.25rem;flex-wrap:wrap;align-items:flex-start;">
<div id="conv-kernel-grid" style="display:inline-grid;grid-template-columns:repeat(3,2.6rem);gap:2px;"></div>
<canvas id="conv-input-canvas" width="280" height="280" style="max-width:280px;"></canvas>
<canvas id="conv-output-canvas" width="200" height="200" style="max-width:200px;"></canvas>
</div>
<p class="aisw-hint">Click a cell in the input grid to cycle its intensity (0 - white, 1-click - light gray, 2-clicks - dark gray, 3-clicks - black. Edit the kernel numbers directly, then use Step/Auto-run to slide the kernel across the input and build the output feature map.</p>
<div id="conv-stats" class="aisw-stats"></div>
</div>

<script>
(function () {
  const n = 8;
  const kernelGridEl = document.getElementById("conv-kernel-grid");
  const inputCanvas = document.getElementById("conv-input-canvas");
  const outputCanvas = document.getElementById("conv-output-canvas");
  const inCtx = inputCanvas.getContext("2d");
  const outCtx = outputCanvas.getContext("2d");
  const statsEl = document.getElementById("conv-stats");
  const presetSelect = document.getElementById("conv-preset");
  const strideSelect = document.getElementById("conv-stride");
  const padSelect = document.getElementById("conv-pad");
  const stepBtn = document.getElementById("conv-step");
  const autoBtn = document.getElementById("conv-auto");
  const resetBtn = document.getElementById("conv-reset");

  const presets = {
    vert: [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
    horiz: [[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
    blur: [[1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9], [1 / 9, 1 / 9, 1 / 9]],
    sharpen: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
    identity: [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
  };

  let kernel = presets.vert.map((row) => row.slice());
  let grid = [];
  for (let r = 0; r < n; r++) {
    const row = [];
    for (let c = 0; c < n; c++) row.push(c < n / 2 ? 0 : 3);
    grid.push(row);
  }

  let stepIndex = -1;
  let autoTimer = null;
  let outputCache = [];

  function buildKernelInputs() {
    kernelGridEl.innerHTML = "";
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        const inp = document.createElement("input");
        inp.type = "number";
        inp.step = "0.1";
        inp.value = Math.round(kernel[i][j] * 100) / 100;
        inp.style.width = "100%";
        inp.addEventListener("input", () => {
          kernel[i][j] = parseFloat(inp.value) || 0;
          resetProgress();
          draw();
        });
        kernelGridEl.appendChild(inp);
      }
    }
  }

  function dims() {
    const s = parseInt(strideSelect.value, 10);
    const p = parseInt(padSelect.value, 10);
    const k = 3;
    const nOut = Math.floor((n + 2 * p - k) / s) + 1;
    return { s, p, k, nOut };
  }

  function valueAt(r, c) {
    if (r < 0 || r >= n || c < 0 || c >= n) return 0;
    return grid[r][c];
  }

  function windowSum(topRow, topCol) {
    let sum = 0;
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        sum += valueAt(topRow + i, topCol + j) * kernel[i][j];
      }
    }
    return sum;
  }

  function resetProgress() {
    stepIndex = -1;
    outputCache = [];
    if (autoTimer) { clearInterval(autoTimer); autoTimer = null; autoBtn.textContent = "Auto-run"; }
  }

  function cellColorInput(v) {
    const t = v / 3;
    const g = Math.round(255 - t * 255);
    return `rgb(${g},${g},${g})`;
  }

  function diverging(v, maxAbs) {
    const t = Math.min(1, Math.max(0, (v / (maxAbs || 1)) * 0.5 + 0.5));
    let r, g, b;
    if (t < 0.5) {
      const k = t / 0.5;
      r = Math.round(59 + k * (255 - 59)); g = Math.round(130 + k * (255 - 130)); b = Math.round(246 + k * (255 - 246));
    } else {
      const k = (t - 0.5) / 0.5;
      r = 255; g = Math.round(255 - k * (255 - 68)); b = Math.round(255 - k * (255 - 68));
    }
    return `rgb(${r},${g},${b})`;
  }

  function draw() {
    const { s, p, k, nOut } = dims();
    const cell = inputCanvas.width / n;
    inCtx.clearRect(0, 0, inputCanvas.width, inputCanvas.height);
    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        inCtx.fillStyle = cellColorInput(grid[r][c]);
        inCtx.fillRect(c * cell, r * cell, cell - 1, cell - 1);
      }
    }

    if (stepIndex >= 0 && stepIndex < nOut * nOut) {
      const row = Math.floor(stepIndex / nOut);
      const col = stepIndex % nOut;
      const topRow = row * s - p;
      const topCol = col * s - p;
      inCtx.strokeStyle = "#1d4ed8";
      inCtx.lineWidth = 3;
      inCtx.strokeRect(topCol * cell, topRow * cell, k * cell, k * cell);
    }

    const outCell = outputCanvas.width / nOut;
    outCtx.clearRect(0, 0, outputCanvas.width, outputCanvas.height);
    const maxAbs = Math.max(1, ...outputCache.map((v) => Math.abs(v)));
    for (let idx = 0; idx < outputCache.length; idx++) {
      const row = Math.floor(idx / nOut);
      const col = idx % nOut;
      outCtx.fillStyle = diverging(outputCache[idx], maxAbs);
      outCtx.fillRect(col * outCell, row * outCell, outCell - 1, outCell - 1);
    }
    if (stepIndex >= 0 && stepIndex < nOut * nOut) {
      const row = Math.floor(stepIndex / nOut);
      const col = stepIndex % nOut;
      outCtx.strokeStyle = "#1d4ed8";
      outCtx.lineWidth = 2;
      outCtx.strokeRect(col * outCell, row * outCell, outCell, outCell);
    }

    let statsHtml = `n = ${n}, k = ${k}, stride = ${s}, padding = ${p} &rarr; n_out = floor((${n} + 2&times;${p} - ${k}) / ${s}) + 1 = ${nOut}`;
    if (stepIndex >= 0 && stepIndex < nOut * nOut) {
      statsHtml += `<br>position ${stepIndex + 1} / ${nOut * nOut}: &sum; window &middot; kernel = ${outputCache[stepIndex].toFixed(2)}`;
    } else if (stepIndex >= nOut * nOut) {
      statsHtml += `<br>done — ${nOut * nOut} positions computed.`;
    }
    statsEl.innerHTML = statsHtml;
  }

  function step() {
    const { s, p, nOut } = dims();
    const total = nOut * nOut;
    if (stepIndex >= total - 1) { stepIndex = total; draw(); return; }
    stepIndex++;
    const row = Math.floor(stepIndex / nOut);
    const col = stepIndex % nOut;
    outputCache[stepIndex] = windowSum(row * s - p, col * s - p);
    draw();
  }

  stepBtn.addEventListener("click", () => { if (!autoTimer) step(); });
  autoBtn.addEventListener("click", () => {
    if (autoTimer) {
      clearInterval(autoTimer); autoTimer = null; autoBtn.textContent = "Auto-run";
    } else {
      autoBtn.textContent = "Pause";
      autoTimer = setInterval(() => {
        const { nOut } = dims();
        if (stepIndex >= nOut * nOut - 1) { clearInterval(autoTimer); autoTimer = null; autoBtn.textContent = "Auto-run"; return; }
        step();
      }, 400);
    }
  });
  resetBtn.addEventListener("click", () => { resetProgress(); draw(); });

  inputCanvas.addEventListener("click", (e) => {
    const rect = inputCanvas.getBoundingClientRect();
    const px = (e.clientX - rect.left) * (inputCanvas.width / rect.width);
    const py = (e.clientY - rect.top) * (inputCanvas.height / rect.height);
    const cell = inputCanvas.width / n;
    const c = Math.floor(px / cell), r = Math.floor(py / cell);
    if (r >= 0 && r < n && c >= 0 && c < n) {
      grid[r][c] = (grid[r][c] + 1) % 4;
      resetProgress();
      draw();
    }
  });

  presetSelect.addEventListener("change", () => {
    kernel = presets[presetSelect.value].map((row) => row.slice());
    buildKernelInputs();
    resetProgress();
    draw();
  });
  strideSelect.addEventListener("change", () => { resetProgress(); draw(); });
  padSelect.addEventListener("change", () => { resetProgress(); draw(); });

  buildKernelInputs();
  draw();
})();
</script>

**Pooling** is a separate operation commonly applied to a feature map after convolution and activation. While convolution extracts features, pooling reduces the spatial dimensions of the resulting feature map by summarising small local regions.
For example, **max pooling** with a $2\times2$  window and a stride of 2 keeps only the largest value in each region. This reduces the width and height of the feature map by half. Average pooling, in contrast, keeps the average value of each region.
Reducing the spatial dimensions lowers the amount of computation required by subsequent layers and can make the network less sensitive to small shifts in the position of detected features. However, pooling also discards some spatial detail.

### 3.2.6 [Normalisation layers](#glossary-normalisation)

A **normalisation layer** transforms activations using statistics calculated over a selected group of values. This can make the scale of activations more predictable and help training remain stable. The important difference between common methods is **which values are grouped together when calculating the mean and variance**.

Here, $G$ is the group used to calculate the statistics, and $\epsilon$ is a small value added for numerical stability. The learnable scale $\gamma_j$ and shift $\beta_j$ allow the layer to adjust the normalised values. The same general equation is used by Batch Normalisation and Layer Normalisation; they differ in how $G$ is defined:

- **Batch Normalisation (BatchNorm):** calculates a mean and variance for each feature using values from a batch of examples. In convolutional networks, the statistics for each channel are also calculated over its spatial positions. During inference, BatchNorm normally uses running estimates accumulated during training.
- **Layer Normalisation (LayerNorm):** calculates a mean and variance across the features of each individual example. It does not depend on the other examples in the batch, so it uses the same per-example calculation during training and inference.

#### BatchNorm versus LayerNorm

The matrix below represents four examples, each described by three dimensionless activation features. Select a normalisation method and watch which values are grouped to calculate the statistics. You can edit the input values to see how the two methods respond differently.

```{=html}
<div id="norm-widget" class="aisafety-widget">
  <div class="aisw-controls">
    <label>Normalisation
      <select id="norm-method">
        <option value="batch">Batch Normalisation</option>
        <option value="layer">Layer Normalisation</option>
      </select>
    </label>
    <button type="button" id="norm-reset">Reset values</button>
  </div>

  <div style="display:flex;gap:1.25rem;flex-wrap:wrap;align-items:flex-start;">
    <div style="flex:1 1 270px;min-width:250px;">
      <strong>Input activations, X</strong>
      <p class="aisw-hint">Edit any value. Rows are examples; columns are features.</p>
      <div id="norm-input-matrix"></div>
    </div>
    <div style="flex:1 1 270px;min-width:250px;">
      <strong>Normalised output, x̂</strong>
      <p class="aisw-hint">The display shows the normalised values before the learnable scale and shift.</p>
      <div id="norm-output-matrix"></div>
    </div>
  </div>

  <div id="norm-axis-explanation" class="aisw-hint" aria-live="polite"></div>
  <div id="norm-statistics" class="aisw-stats" aria-live="polite"></div>
  <p class="aisw-hint">This is a training-time illustration using the population variance of the displayed values and ε = 0.00001. For clarity, γ = 1 and β = 0 are assumed, so the output shown is x̂. A real layer learns scale and shift parameters (usually one pair per feature). The BatchNorm view illustrates batch statistics; at inference, BatchNorm uses its stored running estimates instead.</p>
</div>

<script>
(function () {
  const root = document.getElementById("norm-widget");
  if (!root || root.dataset.initialised === "true") return;
  root.dataset.initialised = "true";

  const methodSelect = root.querySelector("#norm-method");
  const resetButton = root.querySelector("#norm-reset");
  const inputEl = root.querySelector("#norm-input-matrix");
  const outputEl = root.querySelector("#norm-output-matrix");
  const explanationEl = root.querySelector("#norm-axis-explanation");
  const statisticsEl = root.querySelector("#norm-statistics");

  const initialValues = [
    [1, 2, 4],
    [2, 4, 3],
    [3, 6, 8],
    [4, 8, 5]
  ];
  const featureNames = ["Feature 1", "Feature 2", "Feature 3"];
  const exampleNames = ["Example 1", "Example 2", "Example 3", "Example 4"];
  const epsilon = 1e-5;
  let values = initialValues.map(row => row.slice());

  function fmt(value) {
    if (!Number.isFinite(value)) return "—";
    return Math.abs(value) < 0.0005 ? "0.000" : value.toFixed(3);
  }

  function makeMatrixTable(matrix, editable) {
    const table = document.createElement("table");
    table.style.width = "100%";
    table.style.borderCollapse = "collapse";
    table.style.textAlign = "center";

    const thead = document.createElement("thead");
    const headerRow = document.createElement("tr");
    const blank = document.createElement("th");
    blank.textContent = "";
    headerRow.appendChild(blank);
    featureNames.forEach(name => {
      const th = document.createElement("th");
      th.textContent = name;
      th.style.padding = "0.35rem";
      th.style.fontSize = "0.85em";
      headerRow.appendChild(th);
    });
    thead.appendChild(headerRow);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    matrix.forEach((row, i) => {
      const tr = document.createElement("tr");
      const label = document.createElement("th");
      label.textContent = exampleNames[i];
      label.style.padding = "0.35rem";
      label.style.textAlign = "left";
      label.style.fontSize = "0.85em";
      tr.appendChild(label);

      row.forEach((value, j) => {
        const td = document.createElement("td");
        td.style.padding = "0.2rem";
        if (editable) {
          // Tint the statistics groups: columns for BatchNorm, rows for LayerNorm.
          const isBatch = methodSelect.value === "batch";
          td.style.backgroundColor = isBatch
            ? (j % 2 === 0 ? "rgba(59,130,246,0.08)" : "rgba(59,130,246,0.14)")
            : (i % 2 === 0 ? "rgba(16,185,129,0.08)" : "rgba(16,185,129,0.14)");
          const input = document.createElement("input");
          input.type = "number";
          input.step = "0.1";
          input.value = value;
          input.setAttribute("aria-label", exampleNames[i] + ", " + featureNames[j]);
          input.style.width = "4.3rem";
          input.style.maxWidth = "100%";
          input.style.textAlign = "center";
          input.addEventListener("change", () => {
            const parsed = Number(input.value);
            if (input.value.trim() !== "" && Number.isFinite(parsed)) {
              values[i][j] = parsed;
              render();
            }
          });
          td.appendChild(input);
        } else {
          td.textContent = fmt(value);
          td.style.fontVariantNumeric = "tabular-nums";
        }
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    return table;
  }

  function calculate() {
    const rows = values.length;
    const cols = values[0].length;
    const output = values.map(row => row.map(() => 0));
    const groups = [];

    if (methodSelect.value === "batch") {
      // BatchNorm: one group per feature (column), across examples.
      for (let j = 0; j < cols; j++) {
        const group = values.map(row => row[j]);
        const mean = group.reduce((sum, v) => sum + v, 0) / group.length;
        const variance = group.reduce((sum, v) => sum + (v - mean) ** 2, 0) / group.length;
        groups.push({ label: featureNames[j], mean, variance, count: group.length });
        for (let i = 0; i < rows; i++) {
          output[i][j] = (values[i][j] - mean) / Math.sqrt(variance + epsilon);
        }
      }
    } else {
      // LayerNorm: one group per example (row), across its features.
      for (let i = 0; i < rows; i++) {
        const group = values[i];
        const mean = group.reduce((sum, v) => sum + v, 0) / group.length;
        const variance = group.reduce((sum, v) => sum + (v - mean) ** 2, 0) / group.length;
        groups.push({ label: exampleNames[i], mean, variance, count: group.length });
        for (let j = 0; j < cols; j++) {
          output[i][j] = (values[i][j] - mean) / Math.sqrt(variance + epsilon);
        }
      }
    }
    return { output, groups };
  }

  function render() {
    const isBatch = methodSelect.value === "batch";
    const { output, groups } = calculate();
    inputEl.replaceChildren(makeMatrixTable(values, true));
    outputEl.replaceChildren(makeMatrixTable(output, false));

    if (isBatch) {
      explanationEl.innerHTML = "<strong>BatchNorm:</strong> statistics are calculated vertically, one group per feature. Each feature column is centred and scaled using values from all four examples in this batch. The blue-tinted columns in the input matrix show the groups.";
    } else {
      explanationEl.innerHTML = "<strong>LayerNorm:</strong> statistics are calculated horizontally, one group per example. Each row is centred and scaled using that example's three features. The green-tinted rows in the input matrix show the groups.";
    }

    const statsTable = document.createElement("table");
    statsTable.style.width = "100%";
    statsTable.style.borderCollapse = "collapse";
    statsTable.innerHTML = "<thead><tr><th style='text-align:left;padding:0.3rem'>Statistics group</th><th style='padding:0.3rem'>Mean (μ)</th><th style='padding:0.3rem'>Variance (σ²)</th><th style='padding:0.3rem'>Values</th></tr></thead>";
    const tbody = document.createElement("tbody");
    groups.forEach(group => {
      const tr = document.createElement("tr");
      [group.label, fmt(group.mean), fmt(group.variance), String(group.count)].forEach((value, index) => {
        const td = document.createElement("td");
        td.textContent = value;
        td.style.padding = "0.3rem";
        td.style.textAlign = index === 0 ? "left" : "center";
        td.style.fontVariantNumeric = "tabular-nums";
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    statsTable.appendChild(tbody);
    statisticsEl.replaceChildren(statsTable);
  }

  resetButton.addEventListener("click", () => {
    values = initialValues.map(row => row.slice());
    render();
  });
  methodSelect.addEventListener("change", render);
  render();
})();
</script>
```
### 3.2.7 [Weight initialisation](#glossary-weight-initialisation)

Before training, the weights need starting values. If they are all zero, every neuron learns the same thing; if they are too large or too small, learning can stall. Standard recipes choose small random values whose size depends on the layer width:

- **Xavier (Glorot) initialisation:** variance $\dfrac{2}{n_{in}+n_{out}}$ — used with tanh and sigmoid.
- **He initialisation:** variance $\dfrac{2}{n_{in}}$ — used with ReLU.

### 3.2.8 [Residual (skip) connections](#glossary-residual-connection)

In a **residual connection**, the input of a block is added to its output:

$$
\mathbf{y} = F(\mathbf{x}) + \mathbf{x}
$$

The block $F$ now only needs to learn the *change* to apply to its input, and information (and the learning signal) can travel along the shortcut across many layers. This makes very deep networks much easier to train and is the key idea of **ResNet**. Residual connections are used in almost every modern architecture, including transformers.

### 3.2.9 [Attention](#glossary-attention) (a first look)

**Attention** lets a network decide which parts of its input to focus on when producing each part of its output — like highlighting the important words in a sentence. For every element, the network builds a [**query**](#glossary-attention) [$Q$](#notation-attention) ("what am I looking for?"), and every element offers a [**key**](#glossary-attention) [$K$](#notation-attention) ("what do I contain?") and a [**value**](#glossary-attention) [$V$](#notation-attention) ("what information do I give?"). Keys that match the query receive a high weight, and the output is the weighted mix of the values:

$$
\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

Attention is explained fully in Section 3.5.5.2 as the core of the transformer.

### 3.2.10 Parameters versus hyperparameters

| | Parameters | Hyperparameters |
|---|---|---|
| **Examples** | Weights and biases | [Learning rate](#glossary-learning-rate), batch size, number of layers, [dropout rate](#glossary-regularisation) |
| **Who sets them?** | The network, by learning | The engineer, before training |
| **When?** | During training | Before (and between) training runs |

Hyperparameters are discussed in Section 3.4.

## 3.3 How a Network Learns: Training Mechanics

Training is a repeated four-step loop:

1. [**Forward pass**](#glossary-forward-pass): feed examples in and compute predictions.
2. **Loss:** measure how wrong the predictions are.
3. **Backward pass:** work out how each weight contributed to the error.
4. **Update:** nudge each weight in the direction that reduces the error.

This loop runs thousands or millions of times until the error stops improving.

> **Running example.** To make the loop concrete, Sections 3.3.1–3.3.4 follow one tiny neuron through every stage with real numbers. The neuron has no activation function, to keep the arithmetic simple: $\hat{y} = wx + b$. It sees a single training example with input $x=2$ and true answer $y=3$. Its weights start at $w=0.5$ and $b=0$, the loss is $\mathcal{L} = (\hat{y}-y)^2$, and the learning rate is [$\eta$](#notation-learning-rate)$=0.1$. The stepper in Section 3.3.3 lets you replay the whole loop on these numbers.

### 3.3.1 Forward propagation

In **forward propagation**, data enters the input layer and flows through the layers one by one, each applying its weights and activation function, until the output layer produces a prediction. This is the network "making a guess". Forward propagation is also exactly what happens when a trained network is used (this is called [**inference**](#glossary-inference)).

> **Running example — stage 1.** Our neuron has a single layer and no activation, so the forward pass is one line:
> $\hat{y} = w x + b = 0.5 \times 2 + 0 = 1$. The network guesses 1, but the true answer is 3.

### 3.3.2 Loss functions

A **loss function** $\mathcal{L}$ is a score that tells us how wrong a prediction $\hat{y}$ is compared with the true answer $y$. Lower is better. The choice of loss depends on the task:

In the focal-loss expression, [$p_t$](#notation-focal-probability) is the probability assigned to the target class. In the Dice-loss expression, [$A$](#notation-dice-regions) and [$B$](#notation-dice-regions) denote the predicted and target regions.


| Task | Loss | Formula / idea |
|---|---|---|
| Classification | [**Cross-entropy**](#glossary-loss-function) | $-\sum_c y_c \log \hat{y}_c$ — penalises being confident and wrong |
| Predicting a number | [**MSE**](#glossary-loss-function) (mean squared error) | $(\hat{y}-y)^2$ — penalises large errors strongly |
| Predicting a number | [**L1**](#glossary-loss-function) (mean absolute error) | $\lvert\hat{y}-y\rvert$ — less sensitive to outliers |
| Predicting a number | [**Huber / Smooth-L1**](#glossary-loss-function) | MSE for small errors, L1 for large ones |
| Bounding boxes | [**IoU / GIoU loss**](#glossary-loss-function) | $1 - \text{IoU}$, where IoU is the overlap between predicted and true box divided by their union |
| Rare classes | [**Focal loss**](#glossary-loss-function) | $-(1-p_t)^{\gamma}\log p_t$ — down-weights easy examples so rare, hard ones count more |
| Segmentation | [**Dice loss**](#glossary-loss-function) | $1 - \dfrac{2\lvert A\cap B\rvert}{\lvert A\rvert+\lvert B\rvert}$ — based on the overlap of predicted and true regions |

Focal loss is particularly useful in driving data, where "background" vastly outnumbers objects of interest.

> **Running example — stage 2.** Our neuron predicts a number, so we use MSE: $\mathcal{L} = (\hat{y}-y)^2 = (1-3)^2 = 4$. The loss is the single number that the rest of the loop tries to push towards zero.

The widget below compares three of the "predicting a number" losses for a true answer of $y=3$. Drag the prediction $\hat{y}$ (or click on the plot) and watch how differently each loss reacts as the prediction moves further from the target.

<div id="loss-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>ŷ <input type="range" id="loss-yhat" min="-2" max="8" step="0.05" value="1"> <span id="loss-yhat-val">1.00</span></label>
<label>Highlight
<select id="loss-sel">
<option value="all">all three</option>
<option value="mse">MSE</option>
<option value="l1">L1</option>
<option value="huber">Huber</option>
</select>
</label>
<button type="button" id="loss-example">Running example (ŷ = 1)</button>
</div>
<canvas id="loss-canvas" width="560" height="320"></canvas>
<p class="aisw-hint">True answer y = 3 (dashed line). MSE = e², L1 = |e|, Huber (δ = 1) = ½e² for |e| ≤ 1 and |e| − ½ beyond, where e = ŷ − y. Near the target all three are small; far from it MSE explodes while L1 and Huber grow only linearly — which is why MSE "penalises large errors strongly" and L1/Huber are less sensitive to outliers.</p>
<div id="loss-stats" class="aisw-stats"></div>
</div>

<script>
(function () {
  const canvas = document.getElementById("loss-canvas");
  const ctx = canvas.getContext("2d");
  const statsEl = document.getElementById("loss-stats");
  const yhatInput = document.getElementById("loss-yhat");
  const yhatVal = document.getElementById("loss-yhat-val");
  const selInput = document.getElementById("loss-sel");
  const exampleBtn = document.getElementById("loss-example");

  const y = 3, delta = 1;
  const xMin = -2, xMax = 8, lMax = 26;
  const pad = 36;
  const fns = {
    mse: (e) => e * e,
    l1: (e) => Math.abs(e),
    huber: (e) => (Math.abs(e) <= delta ? 0.5 * e * e : delta * (Math.abs(e) - 0.5 * delta)),
  };
  const names = { mse: "MSE", l1: "L1", huber: "Huber" };
  const colors = { mse: "#1d4ed8", l1: "#ef4444", huber: "#16a34a" };

  function toPx(v, l) {
    const W = canvas.width, H = canvas.height;
    return [
      pad + (v - xMin) / (xMax - xMin) * (W - 2 * pad),
      H - pad - Math.min(l, lMax) / lMax * (H - 2 * pad),
    ];
  }

  function draw() {
    const yhat = parseFloat(yhatInput.value);
    const sel = selInput.value;
    yhatVal.textContent = yhat.toFixed(2);
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    ctx.strokeStyle = "#d9dde5";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad, pad, W - 2 * pad, H - 2 * pad);
    ctx.fillStyle = "#5b6475";
    ctx.font = "12px system-ui, sans-serif";
    ctx.textAlign = "center";
    for (let v = xMin; v <= xMax; v += 2) {
      const [px] = toPx(v, 0);
      ctx.fillText(String(v), px, H - pad + 16);
    }
    ctx.textAlign = "right";
    for (let l = 0; l <= 25; l += 5) {
      const [, py] = toPx(xMin, l);
      ctx.fillText(String(l), pad - 6, py + 4);
    }
    ctx.textAlign = "center";
    ctx.fillText("prediction ŷ", W / 2, H - 6);
    ctx.save();
    ctx.translate(12, H / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("loss", 0, 0);
    ctx.restore();

    const [tx] = toPx(y, 0);
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = "#5b6475";
    ctx.beginPath(); ctx.moveTo(tx, pad); ctx.lineTo(tx, H - pad); ctx.stroke();
    ctx.setLineDash([]);

    Object.keys(fns).forEach((key) => {
      const on = sel === "all" || sel === key;
      ctx.globalAlpha = on ? 1 : 0.25;
      ctx.strokeStyle = colors[key];
      ctx.lineWidth = on ? 3 : 1.5;
      ctx.beginPath();
      for (let i = 0; i <= 200; i++) {
        const v = xMin + (i / 200) * (xMax - xMin);
        const [px, py] = toPx(v, fns[key](v - y));
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      if (on) {
        const [px, py] = toPx(yhat, fns[key](yhat - y));
        ctx.fillStyle = colors[key];
        ctx.beginPath(); ctx.arc(px, py, 6, 0, 2 * Math.PI); ctx.fill();
        ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke();
      }
      ctx.globalAlpha = 1;
    });

    const e = yhat - y;
    statsEl.innerHTML = `error e = ŷ − y = ${e.toFixed(2).replace("-", "−")} &nbsp;|&nbsp; ` +
      Object.keys(fns).map((k) => `<span style="color:${colors[k]}">${names[k]} = ${fns[k](e).toFixed(2)}</span>`).join(" &nbsp;|&nbsp; ");
  }

  function setFromPointer(ev) {
    const rect = canvas.getBoundingClientRect();
    const px = (ev.clientX - rect.left) * (canvas.width / rect.width);
    const v = xMin + (px - pad) / (canvas.width - 2 * pad) * (xMax - xMin);
    yhatInput.value = Math.min(xMax, Math.max(xMin, v));
    draw();
  }
  let dragging = false;
  canvas.addEventListener("pointerdown", (ev) => { dragging = true; canvas.setPointerCapture(ev.pointerId); setFromPointer(ev); });
  canvas.addEventListener("pointermove", (ev) => { if (dragging) setFromPointer(ev); });
  canvas.addEventListener("pointerup", () => { dragging = false; });

  yhatInput.addEventListener("input", draw);
  selInput.addEventListener("change", draw);
  exampleBtn.addEventListener("click", () => { yhatInput.value = 1; draw(); });

  draw();
})();
</script>

### 3.3.3 [Gradients](#glossary-gradient) and [backpropagation](#glossary-backpropagation)

The **gradient** of the loss with respect to a weight, $\dfrac{\partial \mathcal{L}}{\partial w}$, tells us how the loss changes if that weight is increased slightly. Imagine standing on a hill in thick fog: you cannot see the valley, but you can feel which way the ground slopes. The gradient is that slope, and moving *against* it takes you downhill, towards a lower loss.

**Backpropagation** is the efficient method for computing the gradient of *every* weight in the network. Starting at the loss, it moves backwards through the mathematical operations that produced the prediction, using the [**chain rule**](#glossary-chain-rule) from calculus. The effect of a weight on the loss is the product of the effects along the path from that weight to the loss. For a weight $w$ feeding a neuron with pre-activation $z$ and output $\hat{y}$:

$$
\frac{\partial \mathcal{L}}{\partial w} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial w}
$$

Deep-learning frameworks such as PyTorch compute this automatically ([**automatic differentiation**](#glossary-automatic-differentiation)), so engineers rarely write it by hand.

> **Running example — initial backward pass.** Our neuron has no activation function, so $\hat{y}=z$. Starting with $x=2$, $y=3$, $w=0.5$ and $b=0$:
>
> - Forward pass: $\hat{y}=wx+b=0.5\times2+0=1$.
> - Loss: $\mathcal{L}=(\hat{y}-y)^2=(1-3)^2=4$.
> - Gradient at the prediction: $\dfrac{\partial\mathcal{L}}{\partial\hat{y}}=2(\hat{y}-y)=-4$.
> - Gradients at the parameters: $\dfrac{\partial\mathcal{L}}{\partial w}=-4\times2=-8$ and $\dfrac{\partial\mathcal{L}}{\partial b}=-4\times1=-4$.
>
> Both gradients are negative: increasing either parameter would reduce the loss at this point.

#### Interactive: follow the gradients and watch the parameters update

Set the **initial** values of $w$ and $b$, then click **Step** to run one complete training iteration: forward pass, loss calculation, backpropagation and parameter update. Use **Play** to repeat the same process automatically, or **Reset** to return to the selected initial values.

The **loss-landscape graph** shows the loss for different combinations of $w$ and $b$. The path shows how the parameters move after each update. The **computation graph** shows the numerical values moving forward (blue arrows) and the gradients moving backwards (orange arrows), in the style of the Micrograd example.

To keep this section focused on how gradients are calculated and propagated, the interactive uses a small, fixed demonstration update step internally. Section 3.3.4 introduces the learning rate explicitly and lets you explore its effect.

```{=html}
<div id="bp-widget" class="aisafety-widget">
  <div class="aisw-controls">
    <label>Initial w
      <input type="range" id="bp-init-w" min="-1.5" max="2.5" step="0.05" value="0.5">
      <span id="bp-init-w-val">0.50</span>
    </label>
    <label>Initial b
      <input type="range" id="bp-init-b" min="-2.5" max="2.5" step="0.05" value="0">
      <span id="bp-init-b-val">0.00</span>
    </label>
    <button type="button" id="bp-step">Step</button>
    <button type="button" id="bp-play">Play</button>
    <button type="button" id="bp-reset">Reset</button>
  </div>

  <div id="bp-state" class="aisw-stats" aria-live="polite"></div>

  <div style="display:grid;grid-template-columns:1fr;gap:1rem;align-items:start;">
    <div>
      <p style="margin:.25rem 0 .5rem;"><strong>1. Loss landscape</strong> — parameter values and their path</p>
      <canvas id="bp-landscape" width="460" height="380" style="display:block;width:100%;height:auto;max-width:460px;" role="img" aria-label="Two-dimensional loss landscape for weight w and bias b, with the training trajectory"></canvas>
    </div>
    <div>
      <p style="margin:.25rem 0 .5rem;"><strong>2. Computation graph</strong> — forward values and backward gradients</p>
      <div style="max-width:100%;overflow-x:auto;">
        <canvas id="bp-graph" width="860" height="340" style="display:block;width:860px;height:340px;max-width:none;" role="img" aria-label="Computation graph for prediction and squared error loss, showing values and gradients"></canvas>
      </div>
      <p class="aisw-hint" style="margin-top:.35rem;">Blue arrows show the forward calculation. Orange dashed arrows show gradients travelling backwards. Parameter nodes are highlighted in green. On narrow screens, scroll horizontally to inspect the full graph.</p>
    </div>
  </div>

  <div id="bp-detail" class="aisw-stats" aria-live="polite"></div>
  <p class="aisw-hint">Training example: one input $x=2$ and target $y=3$, with $\hat{y}=wx+b$ and $\mathcal{L}=(\hat{y}-y)^2$. The graph displays the values and gradients for the most recently completed iteration; the parameter summary shows the values after its update. Because this example uses only one training point and two parameters, zero loss is possible along a line of weight–bias combinations, rather than at just one point.</p>
</div>

<script>
(function () {
  const widget = document.getElementById("bp-widget");
  if (!widget) return;

  const landscape = document.getElementById("bp-landscape");
  const graph = document.getElementById("bp-graph");
  const lctx = landscape.getContext("2d");
  const gctx = graph.getContext("2d");
  const stateEl = document.getElementById("bp-state");
  const detailEl = document.getElementById("bp-detail");
  const initWInput = document.getElementById("bp-init-w");
  const initBInput = document.getElementById("bp-init-b");
  const initWVal = document.getElementById("bp-init-w-val");
  const initBVal = document.getElementById("bp-init-b-val");
  const stepBtn = document.getElementById("bp-step");
  const playBtn = document.getElementById("bp-play");
  const resetBtn = document.getElementById("bp-reset");

  // One deliberately fixed update factor. It is not a user control here;
  // Section 3.3.4 introduces the learning rate and explores its effect.
  const FIXED_UPDATE_FACTOR = 0.05;
  const x = 2;
  const y = 3;
  const wMin = -2, wMax = 3, bMin = -3, bMax = 3;
  const lpad = 42;
  const convergenceLoss = 1e-6;
  let w = Number(initWInput.value);
  let b = Number(initBInput.value);
  let iteration = 0;
  let history = [[w, b]];
  let lastPass = null;
  let timer = null;
  let finished = false;

  const fmt = (v, digits = 3) => {
    const n = Math.abs(v) < Math.pow(10, -digits) / 2 ? 0 : v;
    return n.toFixed(digits).replace("-", "−");
  };
  const fmt2 = (v) => fmt(v, 2);
  const loss = (ww, bb) => (ww * x + bb - y) ** 2;

  function calculate(ww, bb) {
    const product = ww * x;
    const prediction = product + bb;
    const error = prediction - y;
    const currentLoss = error ** 2;
    const gradError = 2 * error;
    const gradPrediction = gradError;
    const gradProduct = gradPrediction;
    const gradW = gradProduct * x;
    const gradB = gradPrediction;
    const gradX = gradProduct * ww;
    const gradTarget = -gradError;
    return {
      w: ww, b: bb, product, prediction, error, loss: currentLoss,
      gradients: {
        x: gradX, w: gradW, product: gradProduct, b: gradB,
        prediction: gradPrediction, target: gradTarget,
        error: gradError, loss: 1
      }
    };
  }

  function landscapePoint(ww, bb) {
    const px = lpad + (ww - wMin) / (wMax - wMin) * (landscape.width - 2 * lpad);
    const py = landscape.height - lpad - (bb - bMin) / (bMax - bMin) * (landscape.height - 2 * lpad);
    return [px, py];
  }

  function drawLandscape() {
    const W = landscape.width, H = landscape.height;
    lctx.clearRect(0, 0, W, H);
    lctx.fillStyle = "#fff";
    lctx.fillRect(0, 0, W, H);

    const cells = 52;
    const cellW = (W - 2 * lpad) / cells;
    const cellH = (H - 2 * lpad) / cells;
    let maxLoss = 0;
    const values = [];
    for (let i = 0; i < cells; i++) {
      for (let j = 0; j < cells; j++) {
        const ww = wMin + (i + 0.5) / cells * (wMax - wMin);
        const bb = bMin + (j + 0.5) / cells * (bMax - bMin);
        const value = loss(ww, bb);
        values.push(value);
        maxLoss = Math.max(maxLoss, value);
      }
    }
    let k = 0;
    for (let i = 0; i < cells; i++) {
      for (let j = 0; j < cells; j++) {
        const t = Math.sqrt(Math.min(1, values[k++] / (maxLoss || 1)));
        const red = Math.round(255 * t);
        const green = Math.round(255 * (1 - t) * 0.9);
        const blue = Math.round(255 * (1 - t));
        lctx.fillStyle = `rgb(${red},${green},${blue})`;
        lctx.fillRect(lpad + i * cellW, H - lpad - (j + 1) * cellH, cellW + 1, cellH + 1);
      }
    }

    lctx.strokeStyle = "#273142";
    lctx.lineWidth = 1;
    lctx.strokeRect(lpad, lpad, W - 2 * lpad, H - 2 * lpad);
    lctx.fillStyle = "#273142";
    lctx.font = "11px system-ui, sans-serif";
    lctx.textAlign = "center";
    lctx.textBaseline = "top";
    for (let tick = -2; tick <= 3; tick++) {
      const [px] = landscapePoint(tick, bMin);
      lctx.fillText(String(tick), px, H - lpad + 6);
    }
    lctx.textAlign = "right";
    lctx.textBaseline = "middle";
    for (let tick = -3; tick <= 3; tick++) {
      const [, py] = landscapePoint(wMin, tick);
      lctx.fillText(String(tick), lpad - 7, py);
    }
    lctx.textAlign = "center";
    lctx.textBaseline = "bottom";
    lctx.font = "12px system-ui, sans-serif";
    lctx.fillText("weight w", W / 2, H - 4);
    lctx.save();
    lctx.translate(12, H / 2);
    lctx.rotate(-Math.PI / 2);
    lctx.fillText("bias b", 0, 0);
    lctx.restore();

    if (history.length > 1) {
      lctx.beginPath();
      history.forEach(([hw, hb], index) => {
        const [px, py] = landscapePoint(hw, hb);
        if (index === 0) lctx.moveTo(px, py); else lctx.lineTo(px, py);
      });
      lctx.strokeStyle = "#172033";
      lctx.lineWidth = 2.5;
      lctx.stroke();

      const [x1, y1] = landscapePoint(history[history.length - 2][0], history[history.length - 2][1]);
      const [x2, y2] = landscapePoint(history[history.length - 1][0], history[history.length - 1][1]);
      drawCanvasArrow(lctx, x1, y1, x2, y2, "#d97706", 2.5, false);
    }

    const [px, py] = landscapePoint(w, b);
    lctx.beginPath();
    lctx.arc(px, py, 7, 0, 2 * Math.PI);
    lctx.fillStyle = "#fff";
    lctx.fill();
    lctx.strokeStyle = "#172033";
    lctx.lineWidth = 2;
    lctx.stroke();

    // Small legend
    lctx.textAlign = "left";
    lctx.textBaseline = "top";
    lctx.font = "10px system-ui, sans-serif";
    lctx.fillStyle = "#172033";
    lctx.fillText("low loss", lpad + 5, lpad + 5);
    lctx.fillText("high loss", W - lpad - 55, lpad + 5);
  }

  function drawCanvasArrow(ctx, x1, y1, x2, y2, color, width = 2, dashed = false) {
    const angle = Math.atan2(y2 - y1, x2 - x1);
    const head = 8;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dashed ? [5, 4] : []);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - head * Math.cos(angle - Math.PI / 6), y2 - head * Math.sin(angle - Math.PI / 6));
    ctx.lineTo(x2 - head * Math.cos(angle + Math.PI / 6), y2 - head * Math.sin(angle + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function nodeBoundary(a, b) {
    const acx = a.x + a.w / 2, acy = a.y + a.h / 2;
    const bcx = b.x + b.w / 2, bcy = b.y + b.h / 2;
    const dx = bcx - acx, dy = bcy - acy;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len, uy = dy / len;
    const ta = Math.min((a.w / 2) / Math.max(Math.abs(ux), 1e-6), (a.h / 2) / Math.max(Math.abs(uy), 1e-6));
    const tb = Math.min((b.w / 2) / Math.max(Math.abs(ux), 1e-6), (b.h / 2) / Math.max(Math.abs(uy), 1e-6));
    return [acx + ux * ta, acy + uy * ta, bcx - ux * tb, bcy - uy * tb];
  }

  function drawGraphNode(node, value, gradient, hasGradient) {
    const { x: nx, y: ny, w: nw, h: nh } = node;
    gctx.save();
    gctx.fillStyle = node.fill;
    gctx.strokeStyle = node.stroke;
    gctx.lineWidth = 1.6;
    gctx.beginPath();
    gctx.roundRect(nx, ny, nw, nh, 9);
    gctx.fill();
    gctx.stroke();
    gctx.fillStyle = "#273142";
    gctx.textAlign = "center";
    gctx.textBaseline = "top";
    gctx.font = "11px system-ui, sans-serif";
    gctx.fillText(node.title, nx + nw / 2, ny + 7);
    gctx.font = "bold 14px system-ui, sans-serif";
    gctx.fillText(`value ${fmt2(value)}`, nx + nw / 2, ny + 24);
    gctx.font = "10px system-ui, sans-serif";
    gctx.fillStyle = hasGradient ? "#a65312" : "#697386";
    gctx.fillText(hasGradient ? `grad ${fmt2(gradient)}` : "grad —", nx + nw / 2, ny + 44);
    gctx.restore();
  }

  function drawComputationGraph() {
    const W = graph.width, H = graph.height;
    gctx.clearRect(0, 0, W, H);
    gctx.fillStyle = "#fff";
    gctx.fillRect(0, 0, W, H);

    const p = lastPass || calculate(w, b);
    const hasGradient = Boolean(lastPass);
    const nodes = {
      x: { x: 18, y: 48, w: 112, h: 64, title: "Input x", fill: "#eef4ff", stroke: "#8ab4f8" },
      w: { x: 18, y: 216, w: 112, h: 64, title: "Weight w", fill: "#eaf6ee", stroke: "#66a982" },
      product: { x: 180, y: 132, w: 126, h: 66, title: "Multiply x × w", fill: "#f2f5fa", stroke: "#aab4c3" },
      bias: { x: 180, y: 256, w: 112, h: 64, title: "Bias b", fill: "#eaf6ee", stroke: "#66a982" },
      prediction: { x: 348, y: 132, w: 126, h: 66, title: "Prediction ŷ", fill: "#eef4ff", stroke: "#8ab4f8" },
      target: { x: 348, y: 256, w: 112, h: 64, title: "Target y", fill: "#f2f5fa", stroke: "#aab4c3" },
      error: { x: 520, y: 132, w: 126, h: 66, title: "Error e = ŷ − y", fill: "#fff7e8", stroke: "#e5b65f" },
      loss: { x: 704, y: 132, w: 126, h: 66, title: "Loss L = e²", fill: "#fff0f0", stroke: "#df8888" }
    };
    const forwardEdges = [
      ["x", "product"], ["w", "product"], ["product", "prediction"],
      ["bias", "prediction"], ["prediction", "error"], ["target", "error"], ["error", "loss"]
    ];

    // Draw forward arrows first, so nodes sit cleanly over their endpoints.
    forwardEdges.forEach(([from, to]) => {
      const [x1, y1, x2, y2] = nodeBoundary(nodes[from], nodes[to]);
      drawCanvasArrow(gctx, x1, y1, x2, y2, "#2563eb", 1.8, false);
    });
    // Backpropagation travels over the same connections in reverse.
    if (hasGradient) {
      forwardEdges.forEach(([from, to]) => {
        const [x1, y1, x2, y2] = nodeBoundary(nodes[to], nodes[from]);
        drawCanvasArrow(gctx, x1, y1, x2, y2, "#d97706", 1.6, true);
      });
    }

    const values = {
      x: [x, p.gradients.x],
      w: [p.w, p.gradients.w],
      product: [p.product, p.gradients.product],
      bias: [p.b, p.gradients.b],
      prediction: [p.prediction, p.gradients.prediction],
      target: [y, p.gradients.target],
      error: [p.error, p.gradients.error],
      loss: [p.loss, p.gradients.loss]
    };
    Object.keys(nodes).forEach((key) => {
      drawGraphNode(nodes[key], values[key][0], values[key][1], hasGradient);
    });

    gctx.fillStyle = "#2563eb";
    gctx.font = "11px system-ui, sans-serif";
    gctx.textAlign = "left";
    gctx.fillText("FORWARD →", 18, 18);
    gctx.fillStyle = "#d97706";
    gctx.fillText(hasGradient ? "← BACKWARD" : "Backward gradients appear after Step", 125, 18);
  }

  function stopPlay() {
    if (timer !== null) {
      clearInterval(timer);
      timer = null;
    }
    playBtn.textContent = "Play";
  }

  function updateControls() {
    initWVal.textContent = fmt2(Number(initWInput.value));
    initBVal.textContent = fmt2(Number(initBInput.value));
    stepBtn.disabled = finished;
    playBtn.disabled = finished;
    playBtn.textContent = timer === null ? "Play" : "Pause";
  }

  function draw() {
    drawLandscape();
    drawComputationGraph();
    updateControls();
    const currentLoss = loss(w, b);
    stateEl.innerHTML = `<b>Iteration:</b> ${iteration} &nbsp;|&nbsp; <b>Current w:</b> ${fmt2(w)} &nbsp;|&nbsp; <b>Current b:</b> ${fmt2(b)} &nbsp;|&nbsp; <b>Current loss:</b> ${fmt(currentLoss, 6)}`;

    if (!lastPass) {
      detailEl.innerHTML = `Ready: press <b>Step</b> to calculate the prediction and loss, propagate the gradients backwards, and update both parameters.`;
    } else {
      detailEl.innerHTML =
        `<b>Iteration ${iteration} — calculations using the previous parameter values</b><br>` +
        `Forward: ŷ = ${fmt2(lastPass.w)} × ${x} + ${fmt2(lastPass.b)} = <b>${fmt2(lastPass.prediction)}</b>; ` +
        `L = (${fmt2(lastPass.prediction)} − ${y})² = <b>${fmt2(lastPass.loss)}</b>.<br>` +
        `Backward: ∂L/∂ŷ = ${fmt2(lastPass.gradients.prediction)}; ` +
        `∂L/∂w = <b>${fmt2(lastPass.gradients.w)}</b>; ` +
        `∂L/∂b = <b>${fmt2(lastPass.gradients.b)}</b>.<br>` +
        `Update: w ${fmt2(lastPass.w)} → <b>${fmt2(lastPass.nextW)}</b>; ` +
        `b ${fmt2(lastPass.b)} → <b>${fmt2(lastPass.nextB)}</b>.` +
        (finished ? `<br><b>Converged for this demonstration:</b> the loss is below ${convergenceLoss}.` : "");
    }
  }

  function runIteration() {
    if (finished) return false;
    const pass = calculate(w, b);
    if (pass.loss <= convergenceLoss) {
      finished = true;
      stopPlay();
      draw();
      return false;
    }

    const nextW = w - FIXED_UPDATE_FACTOR * pass.gradients.w;
    const nextB = b - FIXED_UPDATE_FACTOR * pass.gradients.b;
    lastPass = { ...pass, nextW, nextB };
    w = nextW;
    b = nextB;
    iteration += 1;
    history.push([w, b]);

    if (loss(w, b) <= convergenceLoss) {
      finished = true;
      stopPlay();
    }
    draw();
    return !finished;
  }

  function reset() {
    stopPlay();
    w = Number(initWInput.value);
    b = Number(initBInput.value);
    iteration = 0;
    history = [[w, b]];
    lastPass = null;
    finished = false;
    draw();
  }

  stepBtn.addEventListener("click", () => {
    if (timer !== null) stopPlay();
    runIteration();
  });

  playBtn.addEventListener("click", () => {
    if (timer !== null) {
      stopPlay();
      updateControls();
      return;
    }
    if (finished) return;
    playBtn.textContent = "Pause";
    timer = setInterval(() => {
      const keepGoing = runIteration();
      if (!keepGoing) stopPlay();
    }, 900);
  });

  resetBtn.addEventListener("click", reset);
  [initWInput, initBInput].forEach((input) => {
    input.addEventListener("input", reset);
  });

  draw();
})();
</script>
```

### 3.3.4 [Gradient descent](#glossary-gradient-descent) and the [learning rate](#glossary-learning-rate)

**Gradient descent** repeats the update step: move each parameter a small step *against* its gradient.

$$
\theta \leftarrow \theta - \eta\,\nabla_\theta \mathcal{L}
$$

The **learning rate** $\eta$ is the size of the step:

- **Too large:** the steps overshoot the valley and the loss bounces around or even grows.
- **Too small:** learning is very slow and may get stuck.
- **Just right:** the loss decreases steadily.

> **Running example — update from the initial state.** Return to the same initial values used in Section 3.3.3: $w=0.5$ and $b=0$. The initial gradients are $\partial\mathcal{L}/\partial w=-8$ and $\partial\mathcal{L}/\partial b=-4$. With $\eta=0.1$:
> $w \leftarrow 0.5 - 0.1 \times (-8) = 1.3$ and $b \leftarrow 0 - 0.1 \times (-4) = 0.4$.
> Running the forward pass again with the new weights gives $\hat{y} = 1.3 \times 2 + 0.4 = 3.0$, which is exactly the target: the loss has dropped from 4 to 0 in a single step. This deliberately returns to the initial state so that the effect of changing $\eta$ can be isolated. The loop then repeats with the updated parameters.
>
> This one-step success is special to $\eta = 0.1$ and to this tiny neuron; in real networks many small steps are needed. For this neuron, one update multiplies the error $\hat{y}-y$ by $(1 - 10\eta)$ (the 10 comes from $2(x^2+1)$). At $\eta=0.1$ that factor is 0, at $\eta=0.2$ it is $-1$ (the error flips sign every step and never shrinks), and above $0.2$ it is larger than 1 in size, so the error grows. The interactive in this section lets you explore these behaviours with the learning-rate slider. The graph below shows the same effect on an even simpler one-parameter loss curve.

<div id="eta-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>η <input type="range" id="eta-eta" min="0.01" max="1.3" step="0.01" value="0.2"> <span id="eta-eta-val">0.20</span></label>
<button type="button" id="eta-step">Step</button>
<button type="button" id="eta-play">Play</button>
<button type="button" id="eta-reset">Reset</button>
</div>
<canvas id="eta-canvas" width="560" height="320"></canvas>
<p class="aisw-hint">A toy loss L(θ) = (θ-3)² + 0.5, starting far from the minimum. Try η around 0.1-0.3 (steady), then push past η = 1.0 to watch it diverge, and down near η = 0.02 to watch it crawl.</p>
<div id="eta-stats" class="aisw-stats"></div>
</div>

<script>
(function () {
  const canvas = document.getElementById("eta-canvas");
  const ctx = canvas.getContext("2d");
  const statsEl = document.getElementById("eta-stats");
  const etaInput = document.getElementById("eta-eta");
  const etaVal = document.getElementById("eta-eta-val");
  const stepBtn = document.getElementById("eta-step");
  const playBtn = document.getElementById("eta-play");
  const resetBtn = document.getElementById("eta-reset");

  const thetaMin = -2, thetaMax = 8;
  const pad = 36;
  const minimum = 3;
  let theta = 8;
  let history = [theta];
  let timer = null;

  function L(t) { return (t - minimum) ** 2 + 0.5; }
  function gradL(t) { return 2 * (t - minimum); }

  function yRange() {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i <= 100; i++) {
      const t = thetaMin + (i / 100) * (thetaMax - thetaMin);
      const v = L(t);
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
    history.forEach((t) => { const v = L(t); if (v > hi) hi = v; });
    return [lo, hi * 1.05];
  }

  function toPx(t, l, yMin, yMax, w, h) {
    return [
      pad + (t - thetaMin) / (thetaMax - thetaMin) * (w - 2 * pad),
      h - pad - (l - yMin) / (yMax - yMin) * (h - 2 * pad),
    ];
  }

  function classify(eta) {
    const r = Math.abs(1 - 2 * eta);
    if (r >= 1) return "diverging";
    if (r >= 0.9) return "oscillating, barely bounded";
    if (r <= 0.3) return "converging quickly";
    return "converging steadily";
  }

  function draw() {
    const eta = parseFloat(etaInput.value);
    etaVal.textContent = eta.toFixed(2);

    const w = canvas.width, h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    const [yMin, yMax] = yRange();

    ctx.strokeStyle = "#d9dde5";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad, pad, w - 2 * pad, h - 2 * pad);

    ctx.strokeStyle = "#1d4ed8";
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let i = 0; i <= 100; i++) {
      const t = thetaMin + (i / 100) * (thetaMax - thetaMin);
      const [px, py] = toPx(t, L(t), yMin, yMax, w, h);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();

    if (history.length > 1) {
      ctx.strokeStyle = "rgba(31,36,48,0.4)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      history.forEach((t, i) => {
        const [px, py] = toPx(t, L(t), yMin, yMax, w, h);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }

    const [px, py] = toPx(theta, L(theta), yMin, yMax, w, h);
    ctx.fillStyle = "#ef4444";
    ctx.beginPath(); ctx.arc(px, py, 6, 0, 2 * Math.PI); ctx.fill();

    statsEl.innerHTML = `θ = ${theta.toFixed(3)} &nbsp;|&nbsp; L(θ) = ${L(theta).toFixed(3)} &nbsp;|&nbsp; step ${history.length - 1} &nbsp;|&nbsp; ${classify(eta)}`;
  }

  function step() {
    const eta = parseFloat(etaInput.value);
    theta = theta - eta * gradL(theta);
    theta = Math.min(1e6, Math.max(-1e6, theta));
    history.push(theta);
    if (history.length > 60) history.shift();
    draw();
  }

  stepBtn.addEventListener("click", step);
  playBtn.addEventListener("click", () => {
    if (timer) {
      clearInterval(timer); timer = null; playBtn.textContent = "Play";
    } else {
      playBtn.textContent = "Pause";
      timer = setInterval(() => {
        step();
        if (Math.abs(theta - minimum) > 1000) { clearInterval(timer); timer = null; playBtn.textContent = "Play"; }
      }, 350);
    }
  });
  resetBtn.addEventListener("click", () => {
    if (timer) { clearInterval(timer); timer = null; playBtn.textContent = "Play"; }
    theta = 8; history = [theta]; draw();
  });
  etaInput.addEventListener("input", () => {
    if (timer) { clearInterval(timer); timer = null; playBtn.textContent = "Play"; }
    theta = 8; history = [theta]; draw();
  });

  draw();
})();
</script>

#### Interactive: comparing four CNN architectures

Explore how different CNN architectures are organised, from a classic image classifier to modern networks used for object detection.



### 3.3.5 [Mini-batches](#glossary-sgd) and [Stochastic Gradient Descent (SGD)](#glossary-sgd)

Computing the gradient over the *entire* dataset for every single step is too slow for large datasets. Instead, we use a small random subset — a **mini-batch**, typically 16 to 512 examples — to estimate the gradient. This is **Stochastic Gradient Descent (SGD)**. Each step is a little noisy, but steps are much cheaper, and the noise even helps the network avoid poor solutions.

Some vocabulary:

- **Batch size:** the number of examples in each mini-batch.
- **Iteration:** one update using one mini-batch.
- **Epoch:** one full pass through the entire training set.

#### Try it: mini-batch updates

<div id="batch-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>Batch size <select id="batch-size"><option>1</option><option>2</option><option>4</option><option selected>8</option></select></label>
<button type="button" id="batch-step">Next update</button>
<button type="button" id="batch-reset">Reset</button>
</div>
<canvas id="batch-canvas" width="560" height="250" role="img" aria-label="Training targets and current prediction"></canvas>
<p class="aisw-hint">Fit a constant prediction to eight fixed targets with squared-error loss. Blue dots are the current mini-batch; grey dots are the remaining examples. Compare the mini-batch gradient with the full-dataset gradient. A fixed shuffled order is repeated each epoch so the experiment is reproducible. Changing batch size resets it.</p>
<div id="batch-stats" class="aisw-stats" aria-live="polite"></div>
</div>

### 3.3.6 Optimisation algorithms

An [**optimiser**](#glossary-optimiser) is the rule that turns gradients into parameter updates. Plain SGD is the starting point, and the others improve on it.

In the update rules below, [$g$](#notation-gradient) denotes the current gradient used to calculate a parameter update.

| Optimiser | Idea in plain words | Update rule (simplified) |
|---|---|---|
| **SGD** | Step downhill using the current mini-batch gradient $g$. | $\theta \leftarrow \theta - \eta\, g$ |
| **SGD with momentum** | Like a rolling ball that keeps some speed from previous steps; it smooths out noise and rolls through small bumps. | $v \leftarrow \beta v + g$; $\theta \leftarrow \theta - \eta\, v$ |
| **RMSprop** | Gives each parameter its own step size: parameters with consistently large gradients take smaller steps. | $s \leftarrow \rho s + (1-\rho)g^2$; $\theta \leftarrow \theta - \eta\,\dfrac{g}{\sqrt{s}+\epsilon}$ |
| **Adam** | Combines momentum (average direction) with RMSprop (per-parameter step size). The most common default. | $m \leftarrow \beta_1 m + (1-\beta_1)g$; $s \leftarrow \beta_2 s + (1-\beta_2)g^2$; $\theta \leftarrow \theta - \eta\,\dfrac{\hat{m}}{\sqrt{\hat{s}}+\epsilon}$ |
| **AdamW** | Adam with [weight decay](#glossary-regularisation) (Section 3.4.4) applied correctly, as a separate step. Widely used for transformers. | Adam update plus $-\eta\lambda\theta$ |

> **Rule of thumb:** Adam/AdamW usually works well with little tuning, which makes it a good first choice. SGD with momentum often needs more tuning but is still popular for training CNNs.

#### Try it: compare optimisers

<div id="optim-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>Optimiser <select id="optim-method"><option value="sgd">SGD</option><option value="momentum">SGD with momentum</option><option value="rmsprop">RMSprop</option><option value="adam">Adam</option></select></label>
<label>Learning rate <input type="range" id="optim-rate" min="0.01" max="0.25" step="0.01" value="0.10"> <span id="optim-rate-value"></span></label>
<button type="button" id="optim-step">Step</button>
<button type="button" id="optim-reset">Reset</button>
</div>
<canvas id="optim-canvas" width="560" height="300" role="img" aria-label="Optimiser path on a two-dimensional quadratic loss"></canvas>
<p class="aisw-hint">Minimise L(x, y) = (x² + 10y²)/2 from (4, 4). This teaching loss is used because its minimum is known exactly at (0, 0), and its different curvature in the x and y directions makes it useful for comparing how optimisation algorithms update parameters. Each point is an update. All methods use the same gradient, with no mini-batch noise, and changing the method or learning rate restarts the path. In real applications, loss functions are selected according to the model's task, outputs and training objectives; see <a href="#loss-functions">Loss functions</a>.</p>
<div id="optim-stats" class="aisw-stats" aria-live="polite"></div>
</div>

### 3.3.7 [Learning-rate schedules](#glossary-learning-rate-schedule)

The best learning rate is not constant during training: large steps are useful at the start, and small steps are better at the end for settling precisely into a good solution. A **schedule** changes $\eta$ over time:

- **Step decay:** multiply $\eta$ by a factor (e.g. 0.1) every few epochs.
- **Cosine annealing:** decrease $\eta$ smoothly following a cosine curve: $\eta_t = \eta_{min} + \tfrac{1}{2}(\eta_{max}-\eta_{min})\big(1+\cos(\pi t/T)\big)$.
- **Warm-up:** start with a very small $\eta$ and increase it over the first few iterations, which avoids unstable early steps.
- **One-cycle:** warm up to a maximum and then anneal down to near zero.

#### Try it: inspect schedules

<div id="schedule-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>Schedule <select id="schedule-kind"><option value="step">Step decay</option><option value="cosine">Cosine annealing</option><option value="warmup">Warm-up then constant</option><option value="cycle">One-cycle</option></select></label>
<label>Iteration <input type="range" id="schedule-iteration" min="0" max="40" step="1" value="0"> <span id="schedule-iteration-value"></span></label>
</div>
<canvas id="schedule-canvas" width="560" height="250" role="img" aria-label="Learning rate against iteration"></canvas>
<p class="aisw-hint">All examples use 40 iterations and a maximum learning rate of 0.1. Move the slider to inspect the rate at each iteration; these are illustrative schedules, not a training run.</p>
<div id="schedule-stats" class="aisw-stats" aria-live="polite"></div>
</div>

### 3.3.8 [Gradient clipping](#glossary-gradient-clipping)

Occasionally a gradient becomes unusually large and would throw the weights far off course. **Gradient clipping** caps its size: if the length of the gradient $\lVert g \rVert$ exceeds a threshold $c$, the gradient is scaled down:

$$
g \leftarrow g \cdot \min\!\left(1, \frac{c}{\lVert g \rVert}\right)
$$

It is especially common when training recurrent networks and transformers.

### 3.3.9 [Mixed-precision training](#glossary-mixed-precision)

Numbers in a computer can be stored with different precision: 32 bits (FP32) or 16 bits (FP16 or BF16). **Mixed-precision training** uses the smaller 16-bit numbers for most calculations and keeps 32-bit numbers where precision matters. This makes training faster and uses about half the memory, with little or no loss in quality. (Using lower precision *after* training, to make models smaller and faster on vehicle hardware, is called quantisation and is covered in Chapter 6.)

## 3.4 Making the Network Work on New Data: Generalisation

The goal of training is not to do well on the training examples, but to do well on **new data** the network has never seen. This ability is called **generalisation**.

### 3.4.1 Training, validation and test sets

The available data is split into three separate piles:

| Set | Used for | Analogy |
|---|---|---|
| **Training set** | Adjusting the weights | The exercises a student practises on |
| **Validation set** | Choosing hyperparameters and deciding when to stop | A practice exam |
| **Test set** | The final, one-time evaluation | The real exam |

The test set must stay untouched during development; otherwise the final score is no longer an honest estimate of performance on new data.

### 3.4.2 [Overfitting](#glossary-overfitting) and [underfitting](#glossary-overfitting)

- **Underfitting:** the model is too simple (or trained too little) to learn the pattern. It performs poorly on both training and validation data.
- **Overfitting:** the model learns the training examples — including their noise and accidents — by heart, instead of the general idea. It performs very well on training data but poorly on validation data. It is like a student who memorises past exam answers without understanding the subject.

Overfitting is more likely when the model has many parameters compared with the amount (or variety) of data.

#### Try it: fit and generalisation

<div id="fit-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>Model <select id="fit-model"><option value="linear">Linear (degree 1)</option><option value="quadratic" selected>Quadratic (degree 2)</option><option value="interpolating">Interpolating (degree 7)</option></select></label>
</div>
<canvas id="fit-canvas" width="560" height="300" role="img" aria-label="Fitted curve compared with training and validation points"></canvas>
<p class="aisw-hint">The same eight noisy training points are fitted in each case. Blue points are used to fit the curve; orange points are held out for validation. The degree-7 curve passes through every training point but can oscillate between them.</p>
<div id="fit-stats" class="aisw-stats" aria-live="polite"></div>
</div>

### 3.4.3 Learning curves

A **learning curve** plots the training loss and the validation loss against the number of epochs. It is the main diagnostic tool:

| What you see | What it means | What to try |
|---|---|---|
| Both losses high | Underfitting | Larger model, train longer, higher learning rate |
| Training loss low, validation loss high (a gap) | Overfitting | More data, augmentation, [regularisation](#glossary-regularisation), smaller model |
| Both losses low and close together | Good fit | Done (or fine-tune) |
| Validation loss starts to rise while training loss keeps falling | Overfitting has begun | [Early stopping](#glossary-regularisation) |

#### Try it: read learning curves

<div id="curves-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>Scenario <select id="curves-scenario"><option value="under">Underfitting</option><option value="good">Good fit</option><option value="over" selected>Overfitting</option></select></label>
<label>Epoch <input type="range" id="curves-epoch" min="1" max="40" step="1" value="20"> <span id="curves-epoch-value"></span></label>
</div>
<canvas id="curves-canvas" width="560" height="250" role="img" aria-label="Illustrative training and validation loss curves by epoch"></canvas>
<p class="aisw-hint">These curves are synthetic examples, not measured training runs. Blue is training loss; orange is validation loss. The reported best epoch is where the validation loss is lowest over the displayed 40 epochs.</p>
<div id="curves-stats" class="aisw-stats" aria-live="polite"></div>
</div>

### 3.4.4 Regularisation

**Regularisation** is a family of techniques that deliberately make it harder for the network to memorise, so that it learns the general pattern.

- [**L2 regularisation**](#glossary-regularisation) / [**weight decay**](#glossary-regularisation). Add a penalty for large weights to the loss: $\mathcal{L}_{total} = \mathcal{L} + \lambda \lVert \mathbf{w}\rVert_2^2$. Large weights are discouraged, which keeps the model simpler and smoother. [$\lambda$](#notation-weight-decay) controls the strength.
- **L1 regularisation.** Penalty $\lambda \lVert \mathbf{w}\rVert_1$ (sum of absolute values). It pushes many weights to exactly zero, which gives sparser models.
- [**Dropout**](#glossary-regularisation). During training, each neuron is randomly switched off with probability $p$ (e.g. 0.5) in every step. The network cannot rely on any single neuron, so it learns more robust, redundant features. At inference time, all neurons are used.
- [**Data augmentation**](#glossary-data-augmentation). Create extra, slightly different training examples from the existing ones — flipping, cropping, changing brightness, adding noise. The network sees more variety without more data collection. Covered in detail in Chapter 11.
- [**Early stopping**](#glossary-regularisation). Monitor the validation loss and stop training when it stops improving, keeping the best version of the model.
- **Label smoothing.** Instead of telling the network "this is 100% a car", train with "this is 90% a car". This stops the network from becoming over-confident.
- **Stochastic depth.** Randomly skip entire residual blocks during training (a "dropout for layers"), used in very deep networks.

### 3.4.5 Hyperparameters

**Hyperparameters** are the settings chosen by the engineer *before* training. The most important are:

| Hyperparameter | What it controls | Typical effect |
|---|---|---|
| **Learning rate** $\eta$ | Step size of each update | Usually the single most important setting |
| **Batch size** | Examples per update | Larger: smoother but needs more memory; smaller: noisier |
| **Number of epochs** | How long to train | Too few: underfit; too many: overfit |
| **Depth and width** | Number of layers / neurons per layer | More capacity, but a higher risk of overfitting |
| **Optimiser and its settings** | e.g. Adam's $\beta_1$, $\beta_2$, momentum | Affects speed and stability |
| **Regularisation strength** | Weight-decay $\lambda$, dropout rate $p$ | Trade-off between underfitting and overfitting |

#### Try it: change training hyperparameters

<div id="hyper-widget" class="aisafety-widget">
<div class="aisw-controls">
<label>Learning rate <select id="hyper-rate"><option value="0.01">0.01</option><option value="0.05" selected>0.05</option><option value="0.1">0.1</option><option value="0.5">0.5</option><option value="1.5">1.5</option></select></label>
<label>Batch size <select id="hyper-batch"><option value="1">1</option><option value="2">2</option><option value="4" selected>4</option><option value="8">8 (full batch)</option></select></label>
<label>Epochs <input type="range" id="hyper-epochs" min="1" max="200" step="1" value="80"> <span id="hyper-epochs-value"></span></label>
<label>Hidden layers <select id="hyper-depth"><option value="1" selected>1</option><option value="2">2</option><option value="3">3</option></select></label>
<label>Neurons per layer <select id="hyper-width"><option value="2">2</option><option value="4" selected>4</option><option value="8">8</option></select></label>
<label>Optimiser <select id="hyper-optimiser"><option value="sgd" selected>SGD</option><option value="momentum">SGD + momentum (0.9)</option><option value="adam">Adam (β₁=0.9, β₂=0.999)</option></select></label>
<label>L2 strength λ <select id="hyper-lambda"><option value="0" selected>0</option><option value="0.01">0.01</option><option value="0.1">0.1</option><option value="1">1</option></select></label>
</div>
<canvas id="hyper-canvas" width="560" height="250" role="img" aria-label="Training and validation mean squared error for selected hyperparameters"></canvas>
<p class="aisw-hint">Train a small tanh neural network from scratch on eight noisy synthetic training points; eight separate points are used for validation. Blue is training MSE and orange is validation MSE, clipped at 1 on the plot. The L2 penalty applies to weights, not biases, and is excluded from both displayed errors. Each change restarts with a fixed seed and reproducible shuffled batches. An epoch visits all eight training examples, so smaller batches make more updates per epoch. No test set is used.</p>
<div id="hyper-stats" class="aisw-stats" aria-live="polite"></div>
</div>

<script src="training-widgets.js"></script>

### 3.4.6 Tuning hyperparameters

Finding good hyperparameters is called **tuning**. Each candidate is evaluated by training a model and measuring its validation performance.

| Method | How it works | Remarks |
|---|---|---|
| **Manual tuning** | Adjust settings by hand, guided by learning curves and experience | Good for first experiments |
| **Grid search** | Try every combination from a fixed list of values | Simple, but the number of runs explodes as settings are added |
| **Random search** | Try randomly chosen combinations | Often finds good settings faster than grid search |
| **Bayesian optimisation** | Use the results of earlier trials to decide which settings to try next | Efficient when each training run is expensive |

> **Tip:** Change one thing at a time when learning, and always record what was tried. **Experiment-tracking tools** such as Weights & Biases, MLflow, or Optuna (a tuning library) store each run's settings and results, so experiments can be compared and repeated. Fixing the random seed makes runs repeatable.

## 3.5 Architecture Families

The building blocks in Section 3.2 combine into architecture families suited to different kinds of data. Here we focus on the core idea and automotive use; the comparison in Section 3.7 summarises their trade-offs.

### 3.5.1 Multi-Layer Perceptron (MLP)

An **MLP** (fully connected or dense network) passes a vector through layers where every neuron connects to every neuron in the next layer (Section 3.2.3). MLPs work well with tabular sensor data and often form prediction heads, but are inefficient on raw images because they do not exploit pixel neighbourhoods.

#### Interactive: inputs through a small MLP

```{=html}
<div id="mlp-explorer" class="aisafety-widget">
<div class="aisw-controls">
<label>Relative speed <input type="range" id="mlp-speed" min="0" max="1" step="0.1" value="0.4"> <span id="mlp-speed-value"></span></label>
<label>Proximity <input type="range" id="mlp-proximity" min="0" max="1" step="0.1" value="0.6"> <span id="mlp-proximity-value"></span></label>
<button type="button" id="mlp-step">Next layer</button>
<button type="button" id="mlp-reset">Reset</button>
</div>
<div class="architecture-graph-scroll">
<svg class="architecture-graph" viewBox="0 0 600 270" aria-hidden="true">
<text class="graph-heading" x="85" y="24">Inputs</text><text class="graph-heading" x="300" y="24">Hidden · ReLU</text><text class="graph-heading" x="515" y="24">Output</text>
<g class="graph-edges graph-stage-1">
<line x1="120" y1="85" x2="265" y2="85"/><line x1="120" y1="85" x2="265" y2="195"/>
<line x1="120" y1="195" x2="265" y2="85"/><line x1="120" y1="195" x2="265" y2="195"/>
</g>
<g class="graph-edges graph-stage-2"><line x1="335" y1="85" x2="480" y2="140"/><line x1="335" y1="195" x2="480" y2="140"/></g>
<g class="graph-node graph-input"><circle cx="85" cy="85" r="34"/><text id="mlp-graph-input-1" x="85" y="90"></text></g>
<g class="graph-node graph-input"><circle cx="85" cy="195" r="34"/><text id="mlp-graph-input-2" x="85" y="200"></text></g>
<g class="graph-node graph-stage-1"><circle cx="300" cy="85" r="34"/><text id="mlp-graph-hidden-1" x="300" y="90"></text></g>
<g class="graph-node graph-stage-1"><circle cx="300" cy="195" r="34"/><text id="mlp-graph-hidden-2" x="300" y="200"></text></g>
<g class="graph-node graph-stage-2"><circle cx="515" cy="140" r="34"/><text id="mlp-graph-output" x="515" y="145"></text></g>
<text class="graph-caption" x="85" y="135">speed</text><text class="graph-caption" x="85" y="245">proximity</text>
<text class="graph-caption" x="300" y="135">neuron 1</text><text class="graph-caption" x="300" y="245">neuron 2</text>
<text class="graph-caption" x="515" y="195">weighted sum</text>
</svg>
</div>
<div class="architecture-flow" aria-label="MLP processing stages">
<div><strong>1. Inputs</strong><output id="mlp-input"></output></div>
<div><strong>2. Hidden layer</strong><output id="mlp-hidden"></output></div>
<div><strong>3. Output</strong><output id="mlp-output"></output></div>
</div>
<p class="aisw-hint">Move the sliders to recalculate every node immediately, or press Reset and step through the fully connected 2 → 2 → 1 network one layer at a time. Hidden neurons use ReLU; the output is a weighted sum. Values are dimensionless and weights are hand-set: the output is not a driving decision or safety score.</p>
<div id="mlp-stats" class="aisw-stats" aria-live="polite"></div>
</div>
```

### 3.5.2 Convolutional Neural Networks (CNN)

**CNNs** reuse the same convolution filters across an image (Section 3.2.5), building feature maps that later layers combine into more complex patterns.

```
Image -> [Conv+ReLU] -> [Pool] -> [Conv+ReLU] -> [Pool] -> ... -> [MLP head] -> "pedestrian"
         edges            ↓         shapes          ↓                 decision
```

**Well-known CNNs.**

| Network | Key idea |
|---|---|
| **ResNet / EfficientNet** | Image feature extractors used as network backbones |
| [**YOLO**](#glossary-yolo) | Predicts object boxes and classes in one network evaluation |
| **U-Net** | Produces a label for each image pixel |

CNNs are used for camera-based object detection, sign and lane recognition, and image segmentation.

#### Interactive: from a camera image to CNN feature maps

This visual explorer uses synthetic scenes and hand-set filters to illustrate convolution, feature maps, ReLU, stride, padding and max pooling. It is a teaching model, not a trained classifier.

```{=html}
<iframe
  src="cnn-feature-explorer.html"
  title="Interactive CNN feature-map explorer"
  width="100%"
  height="820"
  loading="lazy"
  style="border:0; border-radius:12px;">
</iframe>
```

For an optional coding exercise, [open the CNN architecture notebook in Colab](https://colab.research.google.com/github/bogdangradinaru/ai-safety/blob/main/notebooks/part-1/07-model-architectures.ipynb) or [view it on GitHub](https://github.com/bogdangradinaru/ai-safety/blob/main/notebooks/part-1/07-model-architectures.ipynb).

The [CNN architecture explorer](cnn-architecture-explorer.html) is available as an optional interactive resource.

### 3.5.3 Recurrent Networks: [RNN](#glossary-rnn), [LSTM](#glossary-rnn) and [GRU](#glossary-rnn)

**RNNs** process sequences one step at a time, carrying a hidden state forward as memory. **LSTMs** and **GRUs** use gates to control what information is retained; they are used for tasks such as trajectory prediction and tracking. Their sequential computation can be slower to train than transformers (Section 3.5.5).

#### Interactive: a recurrent state over time

```{=html}
<div id="rnn-explorer" class="aisafety-widget">
<div class="aisw-controls">
<label>Motion sequence <select id="rnn-sequence"><option value="approach">Approaching</option><option value="recede">Moving away</option><option value="alternating">Alternating</option></select></label>
<label>Memory weight <input type="range" id="rnn-memory" min="0" max="1" step="0.1" value="0.5"> <span id="rnn-memory-value"></span></label>
<button type="button" id="rnn-step">Next time step</button>
<button type="button" id="rnn-reset">Reset</button>
</div>
<div class="architecture-graph-scroll">
<svg class="architecture-graph" viewBox="0 0 600 230" aria-hidden="true">
<defs><marker id="rnn-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#8091a5"/></marker></defs>
<text class="graph-heading" x="300" y="24">The same recurrent cell at successive time steps →</text>
<g class="graph-edges" marker-end="url(#rnn-arrow)"><line x1="113" y1="126" x2="207" y2="126"/><line x1="253" y1="126" x2="347" y2="126"/><line x1="393" y1="126" x2="487" y2="126"/></g>
<text class="graph-caption" x="25" y="132">h₀ = 0</text><line class="graph-initial-edge" x1="48" y1="126" x2="67" y2="126" marker-end="url(#rnn-arrow)"/>
<g id="rnn-graph-cell-1" class="graph-cell"><text class="graph-caption" x="90" y="51">t = 1</text><text id="rnn-graph-input-1" class="graph-caption" x="90" y="74"></text><line class="graph-input-edge" x1="90" y1="81" x2="90" y2="99"/><rect x="67" y="100" width="46" height="52" rx="8"/><text id="rnn-graph-state-1" class="graph-value" x="90" y="132"></text><text class="graph-caption" x="90" y="180">h₁</text></g>
<g id="rnn-graph-cell-2" class="graph-cell"><text class="graph-caption" x="230" y="51">t = 2</text><text id="rnn-graph-input-2" class="graph-caption" x="230" y="74"></text><line class="graph-input-edge" x1="230" y1="81" x2="230" y2="99"/><rect x="207" y="100" width="46" height="52" rx="8"/><text id="rnn-graph-state-2" class="graph-value" x="230" y="132"></text><text class="graph-caption" x="230" y="180">h₂</text></g>
<g id="rnn-graph-cell-3" class="graph-cell"><text class="graph-caption" x="370" y="51">t = 3</text><text id="rnn-graph-input-3" class="graph-caption" x="370" y="74"></text><line class="graph-input-edge" x1="370" y1="81" x2="370" y2="99"/><rect x="347" y="100" width="46" height="52" rx="8"/><text id="rnn-graph-state-3" class="graph-value" x="370" y="132"></text><text class="graph-caption" x="370" y="180">h₃</text></g>
<g id="rnn-graph-cell-4" class="graph-cell"><text class="graph-caption" x="510" y="51">t = 4</text><text id="rnn-graph-input-4" class="graph-caption" x="510" y="74"></text><line class="graph-input-edge" x1="510" y1="81" x2="510" y2="99"/><rect x="487" y="100" width="46" height="52" rx="8"/><text id="rnn-graph-state-4" class="graph-value" x="510" y="132"></text><text class="graph-caption" x="510" y="180">h₄</text></g>
<text class="graph-caption" x="300" y="211">Each state passes to the next cell</text>
</svg>
</div>
<div class="architecture-flow" aria-label="Recurrent processing stages">
<div><strong>1. Input sequence</strong><output id="rnn-input"></output></div>
<div><strong>2. Previous state</strong><output id="rnn-previous"></output></div>
<div><strong>3. New state</strong><output id="rnn-state"></output></div>
</div>
<p class="aisw-hint">Step through four dimensionless motion measurements, starting with state 0. Each box shows the state produced at that time; a line carries it to the next copy of the same cell. The cell computes h = tanh(input + memory weight × previous state). Moving the memory-weight slider recalculates all four states; changing the sequence resets them. Press Reset to step through again. This is a simplified RNN, not an LSTM or GRU and not a trained tracker.</p>
<div id="rnn-stats" class="aisw-stats" aria-live="polite"></div>
</div>
```

### 3.5.4 [Encoder–Decoder Networks](#glossary-encoder-decoder) and [Autoencoders](#glossary-encoder-decoder)

An **encoder** maps input to a compact [latent representation](#glossary-encoder-decoder); a **decoder** turns it into the desired output.

```
Input -> [ Encoder ] -> compact summary (latent) -> [ Decoder ] -> Output
```

In an **autoencoder**, the decoder reconstructs the input, enabling unsupervised representation learning and anomaly detection. Encoder–decoder designs also support pixel-wise segmentation (for example, U-Net) and sequence prediction.

#### Interactive: a bottleneck and reconstruction

```{=html}
<div id="encoder-explorer" class="aisafety-widget">
<div class="aisw-controls">
<label>Sensor 1 <input type="range" id="encoder-input-1" min="0" max="1" step="0.1" value="0.2"> <span id="encoder-value-1"></span></label>
<label>Sensor 2 <input type="range" id="encoder-input-2" min="0" max="1" step="0.1" value="0.8"> <span id="encoder-value-2"></span></label>
<label>Sensor 3 <input type="range" id="encoder-input-3" min="0" max="1" step="0.1" value="0.4"> <span id="encoder-value-3"></span></label>
<label>Sensor 4 <input type="range" id="encoder-input-4" min="0" max="1" step="0.1" value="0.6"> <span id="encoder-value-4"></span></label>
<button type="button" id="encoder-step">Next stage</button>
<button type="button" id="encoder-reset">Reset</button>
</div>
<div class="architecture-graph-scroll">
<svg class="architecture-graph" viewBox="0 0 600 320" aria-hidden="true">
<text class="graph-heading" x="85" y="24">4 inputs</text><text class="graph-heading" x="300" y="24">2 latent values</text><text class="graph-heading" x="515" y="24">4 reconstructed</text>
<g class="graph-edges graph-stage-1">
<line x1="113" y1="70" x2="272" y2="110"/><line x1="113" y1="130" x2="272" y2="110"/>
<line x1="113" y1="190" x2="272" y2="230"/><line x1="113" y1="250" x2="272" y2="230"/>
</g>
<g class="graph-edges graph-stage-2">
<line x1="328" y1="110" x2="487" y2="70"/><line x1="328" y1="110" x2="487" y2="130"/>
<line x1="328" y1="230" x2="487" y2="190"/><line x1="328" y1="230" x2="487" y2="250"/>
</g>
<g class="graph-node graph-input"><circle cx="85" cy="70" r="27"/><text id="encoder-graph-input-1" x="85" y="75"></text></g>
<g class="graph-node graph-input"><circle cx="85" cy="130" r="27"/><text id="encoder-graph-input-2" x="85" y="135"></text></g>
<g class="graph-node graph-input"><circle cx="85" cy="190" r="27"/><text id="encoder-graph-input-3" x="85" y="195"></text></g>
<g class="graph-node graph-input"><circle cx="85" cy="250" r="27"/><text id="encoder-graph-input-4" x="85" y="255"></text></g>
<g class="graph-node graph-stage-1"><circle cx="300" cy="110" r="27"/><text id="encoder-graph-latent-1" x="300" y="115"></text></g>
<g class="graph-node graph-stage-1"><circle cx="300" cy="230" r="27"/><text id="encoder-graph-latent-2" x="300" y="235"></text></g>
<g class="graph-node graph-stage-2"><circle cx="515" cy="70" r="27"/><text id="encoder-graph-output-1" x="515" y="75"></text></g>
<g class="graph-node graph-stage-2"><circle cx="515" cy="130" r="27"/><text id="encoder-graph-output-2" x="515" y="135"></text></g>
<g class="graph-node graph-stage-2"><circle cx="515" cy="190" r="27"/><text id="encoder-graph-output-3" x="515" y="195"></text></g>
<g class="graph-node graph-stage-2"><circle cx="515" cy="250" r="27"/><text id="encoder-graph-output-4" x="515" y="255"></text></g>
<text class="graph-caption" x="190" y="300">Encoder: pair averages →</text><text class="graph-caption" x="410" y="300">Decoder: repeat →</text>
</svg>
</div>
<div class="architecture-flow" aria-label="Encoder-decoder processing stages">
<div><strong>1. Inputs</strong><output id="encoder-input"></output></div>
<div><strong>2. Latent representation</strong><output id="encoder-latent"></output></div>
<div><strong>3. Reconstruction</strong><output id="encoder-output"></output></div>
</div>
<p class="aisw-hint">The fixed encoder averages adjacent pairs of four dimensionless sensor values; the decoder repeats each average. Moving a slider immediately recalculates the entire 4 → 2 → 4 transformation. Press Reset to step through it instead. This is a hand-set linear autoencoder, not a trained model; a bottleneck can lose information.</p>
<div id="encoder-stats" class="aisw-stats" aria-live="polite"></div>
</div>
```

### 3.5.5 Transformers and Attention

**Transformers** use attention to relate tokens—such as image patches, objects or map elements—and can process them in parallel. Each block combines attention with an MLP, residual connections and normalisation (Section 3.2). Self-attention relates tokens within one input; cross-attention combines information from different inputs, as in camera-to-BEV models.

```
Input -> Tokens + positions -> [Transformer block] × N -> Head -> Output
```

The following sub-sections follow this pipeline: how inputs become tokens (3.5.5.1), how attention relates them (3.5.5.2 and 3.5.5.3), how the block is assembled (3.5.5.4), and which variants are used in practice (3.5.5.5).

#### 3.5.5.1 Input embeddings and positional information

A transformer does not read pixels, points or objects directly. It reads **tokens**: vectors of a fixed size [$d_{model}$](#notation-transformer). An **input embedding** turns each input unit into such a vector, usually with a learned linear projection $W_E$ (Section 3.2.3). What counts as a token depends on the data:

| Input | Token | Example |
|---|---|---|
| Camera image | Image patch | A $640\times640$ image cut into $16\times16$ patches gives $40\times40 = 1\,600$ tokens |
| LiDAR | Pillar or voxel | One token per non-empty pillar (Section 3.5.7) |
| Detected objects | Object | One token per tracked vehicle or pedestrian |
| Map | Lane or polyline segment | One token per lane segment |

Attention treats its input as an unordered set: shuffling the tokens only shuffles the outputs. Position therefore has to be supplied separately, by adding a [**positional encoding**](#glossary-attention-patterns) to each token embedding:

$$
\mathrm{PE}(pos, 2i) = \sin\!\left(\frac{pos}{10000^{2i/d_{model}}}\right), \qquad \mathrm{PE}(pos, 2i+1) = \cos\!\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

Here $pos$ is the token position and $i$ indexes the embedding dimensions. Common choices are fixed sinusoidal encodings (above), learned position vectors (as in ViT), and relative or rotary encodings that depend on the distance between two tokens. In driving, positions are often two- or three-dimensional: pixel coordinates, camera rays, BEV grid cells or time stamps.

**Interactive: tokens, position and patch order.** Four patches become four tokens. Shuffle them and compare the pooled attention output with and without positional information; change the patch size to see how the token count changes.

```{=html}
<div id="emb-explorer" class="aisafety-widget">
<div class="aisw-controls">
<label>Patch size <select id="emb-size"><option value="16" selected>16 × 16</option><option value="32">32 × 32</option><option value="64">64 × 64</option></select></label>
<label>Positional information <select id="emb-pos"><option value="off" selected>Not added</option><option value="on">Added to each slot</option></select></label>
<button type="button" id="emb-shuffle">Shuffle patches</button>
<button type="button" id="emb-reset">Reset</button>
</div>
<div class="architecture-graph-scroll">
<svg class="architecture-graph" viewBox="0 0 600 235" aria-hidden="true">
<text class="graph-heading" x="85" y="22">Slot 1</text><text class="graph-heading" x="230" y="22">Slot 2</text><text class="graph-heading" x="375" y="22">Slot 3</text><text class="graph-heading" x="520" y="22">Slot 4</text>
<rect id="emb-patch-1" x="55" y="34" width="60" height="56" rx="6" fill="#ffffff" stroke="#aab8c8" stroke-width="2"/>
<rect id="emb-patch-2" x="200" y="34" width="60" height="56" rx="6" fill="#ffffff" stroke="#aab8c8" stroke-width="2"/>
<rect id="emb-patch-3" x="345" y="34" width="60" height="56" rx="6" fill="#ffffff" stroke="#aab8c8" stroke-width="2"/>
<rect id="emb-patch-4" x="490" y="34" width="60" height="56" rx="6" fill="#ffffff" stroke="#aab8c8" stroke-width="2"/>
<text id="emb-graph-content-1" class="graph-caption" x="85" y="110"></text><text id="emb-graph-content-2" class="graph-caption" x="230" y="110"></text><text id="emb-graph-content-3" class="graph-caption" x="375" y="110"></text><text id="emb-graph-content-4" class="graph-caption" x="520" y="110"></text>
<text id="emb-graph-pos-1" class="graph-caption" x="85" y="132"></text><text id="emb-graph-pos-2" class="graph-caption" x="230" y="132"></text><text id="emb-graph-pos-3" class="graph-caption" x="375" y="132"></text><text id="emb-graph-pos-4" class="graph-caption" x="520" y="132"></text>
<line class="graph-input-edge" x1="85" y1="140" x2="85" y2="156"/><line class="graph-input-edge" x1="230" y1="140" x2="230" y2="156"/><line class="graph-input-edge" x1="375" y1="140" x2="375" y2="156"/><line class="graph-input-edge" x1="520" y1="140" x2="520" y2="156"/>
<g class="graph-cell"><rect x="51" y="158" width="68" height="40" rx="8"/><text id="emb-graph-token-1" class="graph-value" x="85" y="184"></text></g>
<g class="graph-cell"><rect x="196" y="158" width="68" height="40" rx="8"/><text id="emb-graph-token-2" class="graph-value" x="230" y="184"></text></g>
<g class="graph-cell"><rect x="341" y="158" width="68" height="40" rx="8"/><text id="emb-graph-token-3" class="graph-value" x="375" y="184"></text></g>
<g class="graph-cell"><rect x="486" y="158" width="68" height="40" rx="8"/><text id="emb-graph-token-4" class="graph-value" x="520" y="184"></text></g>
<text class="graph-caption" x="85" y="220">token</text><text class="graph-caption" x="230" y="220">token</text><text class="graph-caption" x="375" y="220">token</text><text class="graph-caption" x="520" y="220">token</text>
</svg>
</div>
<div class="architecture-flow" aria-label="Embedding and positional-information stages">
<div><strong>1. Tokens (content + position)</strong><output id="emb-tokens"></output></div>
<div><strong>2. Pooled attention output</strong><output id="emb-output"></output></div>
<div><strong>3. Compared with original order</strong><output id="emb-compare"></output></div>
</div>
<p class="aisw-hint">Each patch's hand-set brightness becomes one token value. A simple attention step (score = 2 × token value) pools the four tokens into one output. Without positional information, the pooled output is the same for every patch order, because attention treats its input as an unordered set. Adding a fixed position value to each slot makes the output depend on the order. The patch-size control only changes the token count for a 640 × 640 image. Values are dimensionless; this is not a trained model.</p>
<div id="emb-stats" class="aisw-stats" aria-live="polite"></div>
</div>
```

#### 3.5.5.2 Self-attention and cross-attention

Each token is projected into a query, a key and a value using three learned matrices (Section 3.2.9): $Q = XW^Q$, $K = XW^K$, $V = XW^V$. The output is the weighted mix of values:

$$
\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

> **Worked example.** One token has query $q=(1,0)$ and attends to three tokens with keys $k_1=(1,0)$, $k_2=(0,1)$, $k_3=(1,1)$ and values $v_1=(1,0)$, $v_2=(0,1)$, $v_3=(2,2)$, with $d_k=2$.
>
> - Scores $q\cdot k_j = 1,\ 0,\ 1$; scaled by $1/\sqrt{2}$: $0.71,\ 0,\ 0.71$.
> - Softmax gives weights $0.40,\ 0.20,\ 0.40$, which sum to 1.
> - Output $= 0.40\,v_1 + 0.20\,v_2 + 0.40\,v_3 \approx (1.20,\ 1.00)$.
>
> Tokens 1 and 3 match the query best, so they dominate the result.

The two forms of attention differ only in where $Q$, $K$ and $V$ come from:

| Form | $Q$ comes from | $K$ and $V$ come from | Typical use |
|---|---|---|---|
| **Self-attention** | Input X | The same input X | Relating image patches, objects or map elements to each other |
| **Cross-attention** | Input A (for example, queries) | Input B (for example, image features) | DETR object queries reading image features; BEVFormer BEV queries reading camera features |

**Interactive: attention weights.** Switch between self-attention and cross-attention, pick a query row, and turn the $\sqrt{d_k}$ scaling on or off. With self-attention, scaling and row 1, the widget reproduces the worked example above.

```{=html}
<div id="attn-explorer" class="aisafety-widget">
<div class="aisw-controls">
<label>Mode <select id="attn-mode"><option value="self" selected>Self-attention</option><option value="cross">Cross-attention</option></select></label>
<label>Query row <select id="attn-row"><option value="1" selected>1</option><option value="2">2</option><option value="3">3</option></select></label>
<label>Score scaling <select id="attn-scale"><option value="on" selected>Divide by √d_k</option><option value="off">No scaling</option></select></label>
</div>
<div class="architecture-graph-scroll">
<svg class="architecture-graph" viewBox="0 0 600 250" aria-hidden="true">
<text class="graph-heading" x="300" y="22">Attention weights (each row sums to 1)</text>
<text id="attn-collabel-1" class="graph-caption" x="212" y="52"></text><text id="attn-collabel-2" class="graph-caption" x="322" y="52"></text><text id="attn-collabel-3" class="graph-caption" x="432" y="52"></text>
<text id="attn-rowlabel-1" class="graph-caption" x="80" y="96"></text><text id="attn-rowlabel-2" class="graph-caption" x="80" y="154"></text><text id="attn-rowlabel-3" class="graph-caption" x="80" y="212"></text>
<g id="attn-row-1" class="attn-row" data-status="selected">
<g class="attn-cell"><rect id="attn-cell-1-1" x="160" y="64" width="104" height="54" fill="#ffffff"/><text id="attn-w-1-1" x="212" y="96"></text></g>
<g class="attn-cell"><rect id="attn-cell-1-2" x="270" y="64" width="104" height="54" fill="#ffffff"/><text id="attn-w-1-2" x="322" y="96"></text></g>
<g class="attn-cell"><rect id="attn-cell-1-3" x="380" y="64" width="104" height="54" fill="#ffffff"/><text id="attn-w-1-3" x="432" y="96"></text></g>
</g>
<g id="attn-row-2" class="attn-row" data-status="active">
<g class="attn-cell"><rect id="attn-cell-2-1" x="160" y="122" width="104" height="54" fill="#ffffff"/><text id="attn-w-2-1" x="212" y="154"></text></g>
<g class="attn-cell"><rect id="attn-cell-2-2" x="270" y="122" width="104" height="54" fill="#ffffff"/><text id="attn-w-2-2" x="322" y="154"></text></g>
<g class="attn-cell"><rect id="attn-cell-2-3" x="380" y="122" width="104" height="54" fill="#ffffff"/><text id="attn-w-2-3" x="432" y="154"></text></g>
</g>
<g id="attn-row-3" class="attn-row" data-status="active">
<g class="attn-cell"><rect id="attn-cell-3-1" x="160" y="180" width="104" height="54" fill="#ffffff"/><text id="attn-w-3-1" x="212" y="212"></text></g>
<g class="attn-cell"><rect id="attn-cell-3-2" x="270" y="180" width="104" height="54" fill="#ffffff"/><text id="attn-w-3-2" x="322" y="212"></text></g>
<g class="attn-cell"><rect id="attn-cell-3-3" x="380" y="180" width="104" height="54" fill="#ffffff"/><text id="attn-w-3-3" x="432" y="212"></text></g>
</g>
</svg>
</div>
<div class="architecture-flow" aria-label="Attention calculation for the selected query">
<div><strong>1. Selected query</strong><output id="attn-query"></output></div>
<div><strong>2. Attention weights over the keys</strong><output id="attn-weights"></output></div>
<div><strong>3. Output (weighted mix of values)</strong><output id="attn-output"></output></div>
</div>
<p class="aisw-hint">Hand-set two-dimensional vectors: the three keys are (1, 0), (0, 1) and (1, 1), and the three values are (1, 0), (0, 1) and (2, 2). In self-attention the queries are the keys themselves; in cross-attention two BEV-cell queries, (0, 2) and (2, 0), read the three camera features. Darker cells mean larger weights; the weights are also printed as numbers. This is a teaching model, not a trained network.</p>
<div id="attn-stats" class="aisw-stats" aria-live="polite"></div>
</div>
```

#### 3.5.5.3 Multi-head attention

One attention operation produces one set of weights, so it can only emphasise one kind of relationship at a time. **Multi-head attention** runs $h$ attention operations in parallel, each with its own projections $W_i^Q$, $W_i^K$, $W_i^V$, and combines the results:

$$
\text{MultiHead}(X) = \text{Concat}(\text{head}_1,\dots,\text{head}_h)\,W^O, \qquad \text{head}_i = \text{Attention}(XW_i^Q,\ XW_i^K,\ XW_i^V)
$$

For example, with $d_{model}=256$ and $h=8$ heads, each head works with $d_k = 256/8 = 32$ dimensions, so the total cost is similar to one large head. Different heads can learn to focus on different relations, such as nearby objects, objects in the same lane or the same object at earlier time steps.

Every token is compared with every other token, so the attention matrix has $n^2$ entries per head and layer. For the 1 600 patch tokens in Section 3.5.5.1 this is $1\,600^2 = 2\,560\,000$ entries, which is why high-resolution inputs are costly (Section 3.5.5.5).

**Interactive: two heads, two kinds of relationship.** Choose a query token and compare what a proximity head and a same-type head attend to.

```{=html}
<div id="mh-explorer" class="aisafety-widget">
<div class="aisw-controls">
<label>Query token <select id="mh-query"><option value="1" selected>Car A</option><option value="2">Pedestrian A</option><option value="3">Car B</option><option value="4">Pedestrian B</option></select></label>
<label>Number of heads <select id="mh-heads"><option value="2" selected>2</option><option value="1">1</option></select></label>
</div>
<div class="architecture-graph-scroll">
<svg class="architecture-graph" viewBox="0 0 600 230" aria-hidden="true">
<text class="graph-heading" x="300" y="18">Attention weights of the query token over all tokens</text>
<text class="graph-caption" x="201" y="40">Car A</text><text class="graph-caption" x="293" y="40">Pedestrian A</text><text class="graph-caption" x="385" y="40">Car B</text><text class="graph-caption" x="477" y="40">Pedestrian B</text>
<text class="graph-caption" x="201" y="56">x = 0 · v = 0.8</text><text class="graph-caption" x="293" y="56">x = 1 · v = 0.2</text><text class="graph-caption" x="385" y="56">x = 4 · v = 0.6</text><text class="graph-caption" x="477" y="56">x = 5 · v = 0.1</text>
<g id="mh-row-1" class="attn-row" data-status="active">
<text class="graph-heading" x="82" y="94">Head 1</text><text class="graph-caption" x="82" y="110">favours nearby</text>
<g class="attn-cell"><rect id="mh-h1-1" x="157" y="70" width="88" height="52" fill="#ffffff"/><text id="mh-h1-w-1" x="201" y="101"></text></g>
<g class="attn-cell"><rect id="mh-h1-2" x="249" y="70" width="88" height="52" fill="#ffffff"/><text id="mh-h1-w-2" x="293" y="101"></text></g>
<g class="attn-cell"><rect id="mh-h1-3" x="341" y="70" width="88" height="52" fill="#ffffff"/><text id="mh-h1-w-3" x="385" y="101"></text></g>
<g class="attn-cell"><rect id="mh-h1-4" x="433" y="70" width="88" height="52" fill="#ffffff"/><text id="mh-h1-w-4" x="477" y="101"></text></g>
</g>
<g id="mh-row-2" class="attn-row" data-status="active">
<text class="graph-heading" x="82" y="158">Head 2</text><text class="graph-caption" x="82" y="174">favours same type</text>
<g class="attn-cell"><rect id="mh-h2-1" x="157" y="134" width="88" height="52" fill="#ffffff"/><text id="mh-h2-w-1" x="201" y="165"></text></g>
<g class="attn-cell"><rect id="mh-h2-2" x="249" y="134" width="88" height="52" fill="#ffffff"/><text id="mh-h2-w-2" x="293" y="165"></text></g>
<g class="attn-cell"><rect id="mh-h2-3" x="341" y="134" width="88" height="52" fill="#ffffff"/><text id="mh-h2-w-3" x="385" y="165"></text></g>
<g class="attn-cell"><rect id="mh-h2-4" x="433" y="134" width="88" height="52" fill="#ffffff"/><text id="mh-h2-w-4" x="477" y="165"></text></g>
</g>
<text class="graph-caption" x="339" y="214">Head outputs are concatenated, then multiplied by W^O</text>
</svg>
</div>
<div class="architecture-flow" aria-label="Multi-head attention outputs">
<div><strong>1. Head 1 output</strong><output id="mh-head1"></output></div>
<div><strong>2. Head 2 output</strong><output id="mh-head2"></output></div>
<div><strong>3. Concatenated</strong><output id="mh-concat"></output></div>
</div>
<p class="aisw-hint">Four road users with hand-set positions x and speeds v. Head 1 scores tokens by closeness (−|x<sub>i</sub> − x<sub>j</sub>|); head 2 gives a score of 2 to tokens of the same type and 0 otherwise. Each head outputs the weighted average of the speeds. In a real transformer, each head learns its own projections, and the relations are not hand-set. Darker cells mean larger weights; the weights are also printed as numbers.</p>
<div id="mh-stats" class="aisw-stats" aria-live="polite"></div>
</div>
```

#### 3.5.5.4 Transformer block: attention, feed-forward network, residual connections and normalisation

A transformer block combines four components that were introduced in Section 3.2:

```
x -> LayerNorm -> Multi-head attention -> (+ x) -> LayerNorm -> Feed-forward network -> (+ x) -> output
```

$$
\mathbf{x}' = \mathbf{x} + \text{MultiHead}\big(\text{LN}(\mathbf{x})\big), \qquad \mathbf{y} = \mathbf{x}' + \text{FFN}\big(\text{LN}(\mathbf{x}')\big)
$$

- **Attention** mixes information *between* tokens (Sections 3.5.5.2 and 3.5.5.3).
- **Feed-forward network (FFN)** is a small MLP (Section 3.5.1) applied to each token separately, usually with a hidden layer four times as wide and a GELU activation (Section 3.2.4). It processes each token *individually*.
- **Residual connections** add the input to each sub-layer's output (Section 3.2.8), so deep stacks remain trainable.
- **Layer normalisation** (LN, Section 3.2.6) keeps the values in a stable range. The form above applies it *before* each sub-layer (**pre-LN**), which is generally easier to train than the original *post-LN* form, which applies it after the addition.

> **Parameter count.** For $d_{model}=256$ and a hidden FFN width of 1 024, ignoring biases and LayerNorm: attention has $4\times256^2 = 262\,144$ weights ($W^Q$, $W^K$, $W^V$, $W^O$), and the FFN has $2\times256\times1\,024 = 524\,288$. One block therefore has about $786\,000$ parameters. A network stacks $N$ such blocks.

Transformers are usually trained with the techniques from Section 3.3: AdamW (Section 3.3.6), learning-rate warm-up (Section 3.3.7) and gradient clipping (Section 3.3.8). In an encoder–decoder transformer, the decoder block additionally uses masked self-attention and a cross-attention layer that reads the encoder output.

**Interactive: one pass through a pre-LN block.** Step through the block for a single three-value token, or move a slider to recalculate the whole block.

```{=html}
<div id="blk-explorer" class="aisafety-widget">
<div class="aisw-controls">
<label>x<sub>1</sub> <input type="range" id="blk-x1" min="0" max="4" step="0.5" value="1"> <span id="blk-x1-value"></span></label>
<label>x<sub>2</sub> <input type="range" id="blk-x2" min="0" max="4" step="0.5" value="3"> <span id="blk-x2-value"></span></label>
<label>x<sub>3</sub> <input type="range" id="blk-x3" min="0" max="4" step="0.5" value="2"> <span id="blk-x3-value"></span></label>
<button type="button" id="blk-step">Next step</button>
<button type="button" id="blk-reset">Reset</button>
</div>
<div class="architecture-graph-scroll">
<svg class="architecture-graph" viewBox="0 0 600 205" aria-hidden="true">
<text class="graph-caption" x="125" y="42">residual connection</text>
<text class="graph-caption" x="406" y="188">residual connection</text>
<path class="graph-input-edge" fill="none" d="M 8 108 L 8 50 L 242 50 L 242 80"/>
<path class="graph-input-edge" fill="none" d="M 289 108 L 289 168 L 524 168 L 524 136"/>
<g class="graph-edges"><line x1="0" y1="108" x2="14" y2="108"/><line x1="94" y1="108" x2="108" y2="108"/><line x1="188" y1="108" x2="202" y2="108"/><line x1="282" y1="108" x2="296" y2="108"/><line x1="376" y1="108" x2="390" y2="108"/><line x1="470" y1="108" x2="484" y2="108"/><line x1="564" y1="108" x2="598" y2="108"/></g>
<g id="blk-box-1" class="graph-cell" data-status="pending"><rect x="14" y="80" width="80" height="56" rx="8"/><text class="graph-caption" x="54" y="112">LayerNorm</text></g>
<g id="blk-box-2" class="graph-cell" data-status="pending"><rect x="108" y="80" width="80" height="56" rx="8"/><text class="graph-caption" x="148" y="112">Attention</text></g>
<g id="blk-box-3" class="graph-cell" data-status="pending"><rect x="202" y="80" width="80" height="56" rx="8"/><text class="graph-caption" x="242" y="112">Add (+ x)</text></g>
<g id="blk-box-4" class="graph-cell" data-status="pending"><rect x="296" y="80" width="80" height="56" rx="8"/><text class="graph-caption" x="336" y="112">LayerNorm</text></g>
<g id="blk-box-5" class="graph-cell" data-status="pending"><rect x="390" y="80" width="80" height="56" rx="8"/><text class="graph-caption" x="430" y="112">FFN</text></g>
<g id="blk-box-6" class="graph-cell" data-status="pending"><rect x="484" y="80" width="80" height="56" rx="8"/><text class="graph-caption" x="524" y="112">Add (+ x')</text></g>
</svg>
</div>
<div class="architecture-flow" aria-label="Transformer block values">
<div><strong>1. Input x</strong><output id="blk-input"></output></div>
<div><strong>2. After attention + residual</strong><output id="blk-mid"></output></div>
<div><strong>3. Block output</strong><output id="blk-output"></output></div>
</div>
<p class="aisw-hint">A single three-value token with hand-set, untrained weight matrices: the attention step is a fixed 3 × 3 linear map (a real block would mix information between tokens), and the feed-forward network expands to four values, applies ReLU (real transformers often use GELU) and contracts back. LayerNorm uses scale 1 and shift 0. Moving a slider recalculates all stages. This is a teaching model, not a trained network.</p>
<div id="blk-stats" class="aisw-stats" aria-live="polite"></div>
</div>
```

#### 3.5.5.5 Transformer variants

| Model | Key idea | Automotive relevance |
|---|---|---|
| **Transformer** | Original attention-based encoder–decoder architecture for language | Basis of the variants below |
| **ViT** | Treats an image as a sequence of patches | Camera backbone |
| **Swin** | Computes attention within shifted local windows, so cost grows linearly with image size | Backbone for high-resolution images |
| **DETR** | Uses learned object queries that cross-attend to image features | Object detection without hand-designed anchors or NMS |
| **Deformable DETR** | Each query attends only to a few sampled locations | Faster training and better small-object detection |
| **BEVFormer** | BEV queries cross-attend to multi-camera features (Section 3.5.8) | Camera-based BEV perception |

Variants also differ in how the blocks are arranged: **encoder-only** models (ViT) produce features for a downstream head, **decoder-only** models generate sequences token by token, and **encoder–decoder** models (DETR) map one set of tokens to another. To reduce the quadratic attention cost, efficient variants restrict each token to a local window (Swin), a few sampled positions (Deformable DETR) or a low-rank approximation (linear attention).

Transformers capture long-range relationships and are used in vision, detection, trajectory prediction and sensor fusion. They are often data- and compute-intensive, and their memory use and latency are important deployment constraints (Chapter 6). Attention weights show where the model looked, but they are not a reliable explanation of why it produced a particular output.

### 3.5.6 Graph Neural Networks (GNN)

Some driving data is neither a grid nor a sequence but a set of **entities and their relationships**: vehicles, pedestrians, lane segments, traffic lights, and the connections between them. A **graph neural network** represents this as a graph $G=(V,E)$ with a feature vector on every node and an edge wherever two entities are related, for example by proximity or lane connectivity.

A GNN layer updates each node by **message passing**: every node collects information from its neighbours and combines it with its own state.

$$
\mathbf{h}_v^{(l+1)} = \phi\Big(\mathbf{h}_v^{(l)},\ \underset{u \in \mathcal{N}(v)}{\text{AGG}}\ \psi\big(\mathbf{h}_u^{(l)}\big)\Big)
$$

where [$\mathbf{h}_v^{(l)}$](#notation-graph) is the feature vector of node $v$ after layer $l$, $\mathcal{N}(v)$ is its set of neighbours, $\psi$ builds a message from a neighbour, AGG combines the messages (for example sum, mean or max, so the result does not depend on neighbour order), and $\phi$ updates the node. After $L$ layers, a node has received information from nodes up to $L$ hops away.

Attention (Section 3.5.5) can be seen as message passing on a fully connected graph. GNNs restrict the neighbourhood to the edges that matter, which is cheaper and builds in structure such as lane connectivity.

```
Agents + map elements -> Graph (nodes, edges) -> Message passing × L -> Per-node heads -> Future trajectories
```

**Well-known examples.**

| Model | Key idea |
|---|---|
| **GCN** | Averages neighbour features with fixed weights |
| **GAT** | Learns an attention weight for each neighbour |
| **VectorNet** | Encodes map and agent polylines as nodes of a graph, with attention between them |
| **LaneGCN** | Applies graph convolutions along the lane graph to capture map topology |

GNNs are used for trajectory prediction and for modelling interactions between road users and the map. The graph construction (which nodes, which edges) is a design choice that affects results, and stacking many layers can make node features too similar (*over-smoothing*).

#### Interactive: message passing on a small driving graph

Choose which node starts with a signal, then press **Next layer** to watch it spread along the edges.

```{=html}
<div id="gnn-explorer" class="aisafety-widget">
<div class="aisw-controls">
<label>Initial signal at <select id="gnn-source"><option value="0" selected>Pedestrian</option><option value="1">Lane segment</option><option value="2">Vehicle</option><option value="3">Ego vehicle</option><option value="4">Traffic light</option></select></label>
<button type="button" id="gnn-step">Next layer</button>
<button type="button" id="gnn-reset">Reset</button>
</div>
<div class="architecture-graph-scroll">
<svg class="architecture-graph" viewBox="0 0 540 230" aria-hidden="true">
<text class="graph-heading" x="270" y="20">new value = ½ × own value + ½ × mean of neighbours</text>
<g class="graph-edges"><line x1="70" y1="160" x2="200" y2="160"/><line x1="200" y1="160" x2="330" y2="160"/><line x1="330" y1="160" x2="460" y2="160"/><line x1="200" y1="160" x2="200" y2="50"/></g>
<circle id="gnn-node-0" cx="70" cy="160" r="28" fill="#ffffff" stroke="#aab8c8" stroke-width="2"/><text id="gnn-val-0" class="graph-value" x="70" y="165"></text>
<circle id="gnn-node-1" cx="200" cy="160" r="28" fill="#ffffff" stroke="#aab8c8" stroke-width="2"/><text id="gnn-val-1" class="graph-value" x="200" y="165"></text>
<circle id="gnn-node-2" cx="330" cy="160" r="28" fill="#ffffff" stroke="#aab8c8" stroke-width="2"/><text id="gnn-val-2" class="graph-value" x="330" y="165"></text>
<circle id="gnn-node-3" cx="460" cy="160" r="28" fill="#ffffff" stroke="#aab8c8" stroke-width="2"/><text id="gnn-val-3" class="graph-value" x="460" y="165"></text>
<circle id="gnn-node-4" cx="200" cy="50" r="28" fill="#ffffff" stroke="#aab8c8" stroke-width="2"/><text id="gnn-val-4" class="graph-value" x="200" y="55"></text>
<text class="graph-caption" x="70" y="206">Pedestrian</text><text class="graph-caption" x="200" y="206">Lane segment</text><text class="graph-caption" x="330" y="206">Vehicle</text><text class="graph-caption" x="460" y="206">Ego vehicle</text>
<text class="graph-caption" x="262" y="55">Traffic light</text>
</svg>
</div>
<div class="architecture-flow" aria-label="Message-passing progress">
<div><strong>1. Layer</strong><output id="gnn-layer"></output></div>
<div><strong>2. Nodes holding information</strong><output id="gnn-reached"></output></div>
<div><strong>3. Ego vehicle value</strong><output id="gnn-ego"></output></div>
</div>
<p class="aisw-hint">A hand-set graph with five nodes and four edges (pedestrian–lane, lane–vehicle, vehicle–ego, lane–traffic light). Each node holds one dimensionless number; the source node starts at 1 and all others at 0. Each layer replaces a node's value with half its own value plus half the mean of its neighbours' values. A darker orange fill means a larger value. The ego vehicle, three hops from the pedestrian, receives information only after the third layer. This is a teaching model, not a trained GNN.</p>
<div id="gnn-stats" class="aisw-stats" aria-live="polite"></div>
</div>
```

<script src="architecture-widgets.js"></script>

### 3.5.7 Point-Cloud Networks: PointNet and PointPillars

LiDAR produces an unordered, sparse [point cloud](#glossary-point-cloud), unlike an image's regular grid. **PointNet** applies the same small network to each point and combines the results without depending on point order. **PointPillars** bins points into vertical columns, converts those columns to a pseudo-image, and uses a 2D CNN to detect 3D objects.

```
Point cloud -> Pillars -> PointNet per pillar -> Pseudo-image -> 2D CNN -> 3D boxes
```

Other LiDAR detectors include **SECOND**, which uses sparse 3D convolutions, and **CenterPoint**, which predicts object centres on a BEV grid. These models support 3D detection of vehicles, pedestrians and cyclists.

### 3.5.8 Bird's-Eye-View (BEV) Networks

Bird's-eye view (**BEV**) represents the surroundings in a shared top-down coordinate frame, making it useful for combining sensors and supporting detection, mapping and planning. Camera-based systems must estimate depth to transform perspective images into BEV features.

**Main approaches.**

| Model | How it builds the BEV |
|---|---|
| **Lift-Splat-Shoot (LSS)** | Lifts image features into 3D using estimated depth, then aggregates them into BEV cells |
| **BEVFormer** | Uses BEV queries to gather spatial and temporal information with attention |
| **BEVFusion** | Combines camera and LiDAR features in BEV |

```
Camera images (multiple views)  ->  image backbone  ->  view transform  ->  BEV features -> heads
LiDAR point cloud               ->  PointPillars-style encoder ------------>  BEV features ↗
                                                                    (fuse)       (detection, segmentation, ...)
```

BEV is used for multi-camera or camera–LiDAR fusion, 3D detection, lane mapping and as an input to motion prediction.

### 3.5.9 Other Architectures (Brief Overview)

Other families you may encounter include:

- **Occupancy networks:** predict which cells in the surrounding 3D space are occupied.
- **End-to-end driving models:** map sensor inputs directly to plans or controls (Chapter 5).
- **Generative and vision-language models:** generate data or connect visual input with text.

## 3.6 Putting It Together: A Modern Perception Network

Most modern perception networks, whatever the task, are built from the same three parts:

| Part | Role | Typical building blocks |
|---|---|---|
| **Backbone** | Reads the raw input and extracts features | ResNet, EfficientNet, ViT; PointPillars encoder for LiDAR |
| [**Neck**](#glossary-backbone-neck-head) | Combines features from different depths or scales, so that both small (far-away) and large (nearby) objects are handled | [Feature Pyramid Network (FPN)](#glossary-backbone-neck-head), [PAN](#glossary-backbone-neck-head), BEV view transform |
| [**Head**](#glossary-backbone-neck-head) | Produces the final task output | Detection head (boxes + classes), segmentation head (per-pixel labels), regression head |

### Worked example: a YOLO-style camera detector

The detector's final post-processing step can use [**Non-Maximum Suppression (NMS)**](#glossary-nms) to remove duplicate overlapping detections.

```
Input image            3 × 640 × 640
   │
   ▼  BACKBONE (CNN: conv + normalisation + activation + residual blocks)
Feature maps           at strides 8, 16, 32  →  80×80, 40×40, 20×20 grids
   │
   ▼  NECK (FPN/PAN: mixes fine detail from large maps with meaning from small maps)
Fused feature maps     at the same three scales
   │
   ▼  HEAD (small convolutions per scale)
Predictions            for each grid cell: box (x, y, w, h), "is there an object?", class probabilities
   │
   ▼  POST-PROCESSING (remove duplicate boxes with Non-Maximum Suppression)
Final detections       e.g. "car, 92%, box (…)"
```

Every item from this chapter appears:

- **Building blocks** (Section 3.2): convolutions, normalisation, activations, residual connections.
- **Training mechanics** (Section 3.3): a loss that combines box-overlap (IoU), [objectness](#glossary-objectness) and classification terms, minimised with an optimiser and a learning-rate schedule.
- **Generalisation** (Section 3.4): data augmentation, weight decay and early stopping; hyperparameters chosen using a validation set.

The same backbone–neck–head pattern also describes a PointPillars detector (the pillar encoder and 2D CNN form the backbone, and an SSD-style head produces 3D boxes) and a BEV network (image backbone and view transform, then BEV heads).

## 3.7 Comparison of Architectures

| Architecture | Typical input | Main strength | Main limitation | Typical automotive use |
|---|---|---|---|---|
| **MLP** | Vector of numbers | Simple and flexible | Inefficient for images; ignores structure | Output heads, small regressors |
| **CNN** | Images (regular grid) | Efficient detection of local patterns; fast | Limited global context | Object detection, segmentation, sign classification |
| **RNN / LSTM / GRU** | Sequences | Built-in memory of the past | Slow to train; weak on very long sequences | Trajectory prediction, tracking |
| **Encoder–decoder / autoencoder** | Image, sequence | Compact representations; same-size outputs | Needs a well-designed bottleneck | Segmentation, anomaly detection, feature learning |
| **Transformer** | Tokens (patches, objects, queries) | Captures long-range relations; scales well | Compute grows with square of tokens; data-hungry | Backbones, BEV, prediction, fusion |
| **GNN** | Graph of entities (agents, lane segments) | Models relationships and map structure explicitly | Graph design is manual; deep stacks over-smooth | Trajectory prediction, interaction modelling |
| **PointNet / PointPillars** | LiDAR point cloud | Works directly on 3D data; PointPillars is fast | Sparse data; resolution limited by grid | 3D object detection from LiDAR |
| **BEV networks** | Multi-camera and/or LiDAR | Common top-down frame for fusion and planning | Complex; depth estimation from cameras is hard | 3D detection, mapping, fusion |

## 3.8 Summary

A neural network is built from simple parts — neurons with weights and biases, arranged in layers and made expressive by activation functions — plus specialised pieces such as convolutions, normalisation, residual connections and attention. It learns by repeating a loop: make a prediction (forward propagation), measure the error (loss), find how each weight contributed (backpropagation), and adjust the weights with an optimiser such as SGD or Adam.

Good training means more than a low training loss: regularisation techniques, a careful train/validation/test split, and well-chosen hyperparameters are what allow a network to generalise to new data.

Different data types call for different architectures: MLPs for vectors, CNNs for images, LSTMs for sequences, encoder–decoders for compression and segmentation, transformers for flexible relationships across tokens, graph neural networks for entities and their relationships, PointPillars for LiDAR point clouds, and BEV networks for a unified top-down view that fuses multiple sensors. In practice they are combined in a backbone–neck–head design. The following chapters show where these models are used in a vehicle (Chapter 4), how they fit into complete driving systems (Chapter 5), and how they are deployed on vehicle hardware (Chapter 6).

## Further Reading

**Textbooks and courses**
- Goodfellow, I., Bengio, Y., Courville, A. — *Deep Learning* (MIT Press) — a comprehensive introductory textbook.
- Zhang, A. et al. — *Dive into Deep Learning* (d2l.ai) — free, interactive textbook with code.
- Stanford CS231n — *Convolutional Neural Networks for Visual Recognition* (course notes).

**Building blocks and training**
- Glorot, X., Bengio, Y. — *Understanding the Difficulty of Training Deep Feedforward Neural Networks* (Xavier initialisation).
- He, K. et al. — *Delving Deep into Rectifiers* (He initialisation).
- Ioffe, S., Szegedy, C. — *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*.
- Ba, J. L., Kiros, J. R., Hinton, G. E. — *Layer Normalization*.
- Kingma, D., Ba, J. — *Adam: A Method for Stochastic Optimization*.
- Loshchilov, I., Hutter, F. — *Decoupled Weight Decay Regularization* (AdamW).
- Srivastava, N. et al. — *Dropout: A Simple Way to Prevent Neural Networks from Overfitting*.
- Lin, T.-Y. et al. — *Focal Loss for Dense Object Detection*.
- Bergstra, J., Bengio, Y. — *Random Search for Hyper-Parameter Optimization*.

**Architectures**
- He, K. et al. — *Deep Residual Learning for Image Recognition* (ResNet).
- Tan, M., Le, Q. — *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*.
- Redmon, J. et al. — *You Only Look Once: Unified, Real-Time Object Detection* (YOLO).
- Ronneberger, O. et al. — *U-Net: Convolutional Networks for Biomedical Image Segmentation*.
- Lin, T.-Y. et al. — *Feature Pyramid Networks for Object Detection*.
- Hochreiter, S., Schmidhuber, J. — *Long Short-Term Memory*.
- Cho, K. et al. — *Learning Phrase Representations using RNN Encoder–Decoder* (GRU).
- Vaswani, A. et al. — *Attention Is All You Need* (Transformer).
- Dosovitskiy, A. et al. — *An Image Is Worth 16×16 Words* (ViT).
- Carion, N. et al. — *End-to-End Object Detection with Transformers* (DETR).
- Qi, C. R. et al. — *PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation*.
- Lang, A. H. et al. — *PointPillars: Fast Encoders for Object Detection from Point Clouds*.
- Yan, Y. et al. — *SECOND: Sparsely Embedded Convolutional Detection*.
- Yin, T. et al. — *Center-based 3D Object Detection and Tracking* (CenterPoint).
- Philion, J., Fidler, S. — *Lift, Splat, Shoot: Encoding Images from Arbitrary Camera Rigs by Implicitly Unprojecting to 3D*.
- Li, Z. et al. — *BEVFormer: Learning Bird's-Eye-View Representation from Multi-Camera Images via Spatiotemporal Transformers*.
- Liu, Z. et al. — *BEVFusion: Multi-Task Multi-Sensor Fusion with Unified Bird's-Eye View Representation*.
- Gao, J. et al. — *VectorNet: Encoding HD Maps and Agent Dynamics from Vectorized Representation*.

## Glossary and notation

The glossary definitions below are **paraphrases**, not verbatim quotations. The source column distinguishes three cases:

- **Standard definition (paraphrased):** the cited clause contains a definition of the term or a directly equivalent term.
- **Standard context only:** the standard discusses or gives an example of the concept, but does not define the glossary term itself.
- **No formal definition identified:** the selected standards do not define the term. The short explanatory description is retained for teaching purposes and must not be presented as an ISO/IEC definition.

Clause references identify the relevant entry or technical discussion; they are not requirement numbers unless explicitly stated. The mathematical notation section is retained as chapter-specific notation and is not attributed to a standard.

### Neural-network fundamentals

| Term | Definition (paraphrased) | Standard source / status |
|---|---|---|
| <span id="glossary-neural-network"><strong>Neural network</strong></span> | A network of one or more layers of neurons connected through weighted links, with adjustable weights, that receives input data and produces an output. | **Standard definition:** [ISO/IEC 22989:2022, 3.4.8](https://www.iso.org/standard/74296.html). Also defined for the robustness context in [ISO/IEC TR 24029-1:2021, 3.4](https://www.iso.org/obp/ui?_escaped_fragment_=iso%3Astd%3Aiso-iec%3Atr%3A24029%3A-1%3Aed-1%3Av1%3Aen). |
| <span id="glossary-model-architecture"><strong>Model architecture</strong></span> | In this chapter, the architecture is the arrangement of a model's computational elements and their connections, which determines how information is transformed from input to output. | **Standard context only:** [ISO/PAS 8800:2024, 6.3–6.4](https://www.iso.org/standard/83303.html) discusses abstraction layers and an example AI-system architecture. The selected standards do not provide a standalone Clause 3 definition of *model architecture*. |
| <span id="glossary-linear-regression"><strong>Linear regression</strong></span> | A machine-learning method that determines the intercept and weights of a linear function relating an input to a numerical output. | **Standard context only:** [ISO/PAS 8800:2024, 3.1.30](https://www.iso.org/standard/83303.html) uses a trained univariate linear function as an example when describing an ML algorithm; it does not provide a separate glossary definition of *linear regression*, but specifies that the process of determining the intercept and weights for a linear function is known as *linear regression*. |
| <span id="glossary-model-parameters"><strong>Model parameters, weights and biases</strong></span> | A model parameter is an internal variable that affects how the model computes its outputs. Neural-network weights are an explicit example; this chapter also treats the bias values in its equations as model parameters. | **Standard definition:** [ISO/IEC 22989:2022, 3.3.8](https://www.iso.org/standard/74296.html). The standard explicitly gives neural-network weights as an example; the grouping with biases follows the chapter's model equations. |
| <span id="glossary-neuron"><strong>Neuron</strong></span> | A primitive processing element that combines one or more input values and applies an activation function to produce an output value. | **Standard definition:** [ISO/IEC 22989:2022, 3.4.9](https://www.iso.org/standard/74296.html). |
| <span id="glossary-activation-function"><strong>Activation function</strong></span> | A function applied to the weighted combination of a neuron's inputs. Activation functions are typically nonlinear and allow a neural network to learn more complex features. | **Standard definition:** [ISO/IEC 22989:2022, 3.4.1](https://www.iso.org/standard/74296.html). The standard defines the general term, not each named function (ReLU, sigmoid, tanh, GELU or SiLU). |
| <span id="glossary-layer"><strong>Layer</strong></span> | A stage in a neural network. In the chapter's examples, layers receive inputs, apply a transformation and pass their outputs to the next stage. | **Standard context only:** [ISO/IEC 22989:2022, 3.4.8](https://www.iso.org/standard/74296.html) defines the *artificial neural network* as comprising one or more *layers* of neurons, but the selected standards do not give a specific  definition of *layer*. |
| <span id="glossary-deep-learning"><strong>Deep learning</strong></span> | An approach that learns hierarchical representations by training neural networks with many hidden layers; it is a subset of machine learning. | **Standard definition:** [ISO/IEC 22989:2022, 3.4.4](https://www.iso.org/standard/74296.html). |

### Network operations and components

| Term | Definition (paraphrased) | Standard source / status |
|---|---|---|
| <span id="glossary-convolution"><strong>Convolution, filter, kernel, feature map, stride and padding</strong></span> | Convolution is a mathematical operation that applies a sliding dot product or cross-correlation to input data. In this chapter, *filter/kernel* refers to the values applied in the sliding operation; the resulting responses are shown as a *feature map*. *Stride* is the step between positions, and *padding* adds values around the input boundary. | **Standard definition for convolution only:** [ISO/IEC 22989:2022, 3.4.3](https://www.iso.org/standard/74296.html). **Not separately defined in the selected standards:** filter/kernel, feature map, stride and padding; their explanations are retained as educational descriptions. |
| <span id="glossary-pooling"><strong>Pooling</strong></span> | An operation that summarises values in a local region of a feature map, often reducing its spatial dimensions. Max pooling retains the largest value in each region. | **No formal definition identified** in the selected standards. This is an educational description of a common CNN operation. |
| <span id="glossary-normalisation"><strong>Normalisation layers (BatchNorm and LayerNorm)</strong></span> | Layers that transform activation values using statistics of a batch or of an individual example. Batch Normalisation uses batch-level statistics; Layer Normalisation uses statistics across the features of an example. | **No formal definition identified** in the selected standards. The description is an educational summary; BatchNorm and LayerNorm are not separately defined in the cited standards. |
| <span id="glossary-weight-initialisation"><strong>Weight initialisation</strong></span> | The procedure for assigning initial values to a model's learnable weights before training. Xavier/Glorot and He are named initialisation methods discussed in this chapter. | **No formal definition identified** in the selected standards. The selected standards' model-parameter and training terminology does not define initialisation methods. |
| <span id="glossary-residual-connection"><strong>Residual or skip connection</strong></span> | A network connection that adds a block's input to the block's transformed output, creating a shorter information path through the network. | **No formal definition identified** in the selected standards. This is an architectural concept explained in the chapter; see the ResNet paper in Further Reading. |
| <span id="glossary-attention"><strong>Attention, query, key and value</strong></span> | Attention assigns different importance to parts of an input when computing an output. In the query–key–value formulation, a query is compared with keys to calculate weights, and those weights are used to combine values. | **No published definition identified in the selected edition.** A definition of *attention* appears in proposed [ISO/IEC 22989:2022/FDAmd 1, 3.3.18](https://www.iso.org/standard/88145.html), which is still under approval as of 20 November 2026 and is therefore not cited here as a published standard. Query, key and value are not separately defined in the selected standards. |

### Training and optimisation

| Term | Definition (paraphrased) | Standard source / status |
|---|---|---|
| <span id="glossary-hyperparameter"><strong>Hyperparameter</strong></span> | A parameter of the AI technology that affects model performance and the learning process. Hyperparameters are selected before training and can be used to help determine model parameters. | **Standard definition:** [ISO/PAS 8800:2024, 3.1.27](https://www.iso.org/standard/83303.html). |
| <span id="glossary-forward-pass"><strong>Forward pass or forward propagation</strong></span> | The calculation that carries input values through successive network operations to produce an output or prediction. | **No separate definition identified** for *forward pass/forward propagation*. **Standard context only:** [ISO/IEC 22989:2022, 3.4.6](https://www.iso.org/standard/74296.html) defines a feed-forward neural network as one in which information flows from input to output in one direction. |
| <span id="glossary-inference"><strong>Inference</strong></span> | Reasoning by which conclusions are derived from known premises. In AI, the premises can include facts, rules, models, features or raw data; in this chapter, the term is used for obtaining an output from a trained model. | **Standard definition:** [ISO/IEC 22989:2022, 3.1.17](https://www.iso.org/standard/74296.html). For the output of an AI system, see also *prediction* in ISO/IEC 22989:2022, 3.1.27. |
| <span id="glossary-loss-function"><strong>Loss function and common losses</strong></span> | In this chapter, a loss function is the numerical measure used during training to express the discrepancy between a model's output and the target. The chapter introduces cross-entropy, MSE, L1, Huber/Smooth-L1, IoU/GIoU, focal and Dice losses. | **No formal definition identified** for *loss function* or the listed loss variants in the selected standards. **Standard context only:** [ISO/PAS 8800:2024, 3.1.32](https://www.iso.org/standard/83303.html) refers to a cost function as part of the definition of *ML model training* which   can adapt during model training. |
| <span id="glossary-gradient"><strong>Gradient</strong></span> | The collection of partial derivatives of a quantity, such as the loss, with respect to model parameters. It indicates how that quantity changes locally as the parameters change. | **No general definition identified** in the selected standards. [ISO/IEC 22989:2022, 3.4.5](https://www.iso.org/standard/74296.html) defines *exploding gradient*, a related training phenomenon, but not the general term *gradient*. |
| <span id="glossary-backpropagation"><strong>Backpropagation</strong></span> | A neural-network training method that uses the error at the output layer to adjust the weights of connections in preceding layers. | **Standard definition:** [ISO/IEC 23053:2022, 3.2.1](https://www.iso.org/standard/74438.html). |
| <span id="glossary-chain-rule"><strong>Chain rule</strong></span> | A calculus rule for differentiating a composition of functions. In neural-network training, it allows derivatives to be combined across successive operations. | **No formal definition identified** in the selected standards. This is a mathematical concept used to explain backpropagation. |
| <span id="glossary-automatic-differentiation"><strong>Automatic differentiation</strong></span> | A computational technique that evaluates derivatives by applying differentiation rules to the operations in a program. | **No formal definition identified** in the selected standards. This is a supporting computational technique described in the chapter. |
| <span id="glossary-gradient-descent"><strong>Gradient descent</strong></span> | An iterative optimisation method that updates model parameters using the loss gradient, generally moving in the direction that reduces the loss. | **No standalone definition identified** for *gradient descent*. **Standard context only:** [ISO/IEC 23053:2022, 3.2.2](https://www.iso.org/standard/74438.html) defines learning rate as the step size for a gradient method. |
| <span id="glossary-learning-rate"><strong>Learning rate</strong></span> | The step size used by a gradient-based method. For neural networks, it is an important hyperparameter influencing whether and how quickly training converges. | **Standard definition:** [ISO/IEC 23053:2022, 3.2.2](https://www.iso.org/standard/74438.html). |
| <span id="glossary-sgd"><strong>Mini-batch and stochastic gradient descent (SGD)</strong></span> | A mini-batch is a subset of training examples used for one update. SGD estimates an update from one example or a subset of examples rather than using the complete training dataset for every update. | **No formal definition identified** for *mini-batch* or *SGD* in the selected standards. ISO/IEC 23053:2022, Clause 7 describes ML learning approaches, but does not provide a definition for these two terms. |
| <span id="glossary-optimiser"><strong>Optimiser</strong></span> | An algorithm that uses gradients to determine updates to model parameters. Examples discussed in this chapter include SGD with momentum, Adam and AdamW. | **No formal definition identified** in the selected standards. The entry is a chapter-level explanation of a common training component. |
| <span id="glossary-learning-rate-schedule"><strong>Learning-rate schedule</strong></span> | A rule that changes the learning rate during training, for example by reducing it as training progresses. | **No formal definition identified** in the selected standards. |
| <span id="glossary-gradient-clipping"><strong>Gradient clipping</strong></span> | A training technique that limits gradient magnitude or norm before an optimisation update, reducing the effect of unusually large gradients. | **No formal definition identified** in the selected standards. |
| <span id="glossary-mixed-precision"><strong>Mixed-precision training</strong></span> | Training that uses more than one numerical precision, commonly using lower precision for selected computations while retaining higher precision where needed. | **No formal definition identified** in the selected standards. |

### Generalisation and regularisation

| Term | Definition (paraphrased) | Standard source / status |
|---|---|---|
| <span id="glossary-generalisation"><strong>Generalisation</strong></span> | The ability of a trained model to make correct predictions on input data that it has not previously seen. | **Standard definition:** [ISO/IEC 23053:2022, 3.1.3](https://www.iso.org/standard/74438.html). Automotive AI-specific wording is also given in [ISO/PAS 8800:2024, 3.1.5](https://www.iso.org/standard/83303.html). |
| <span id="glossary-overfitting"><strong>Overfitting and underfitting</strong></span> | Overfitting describes a model that fits its training data too closely and consequently fails to generalise well to new data. Underfitting describes a model that does not fit the training data sufficiently and therefore also produces incorrect predictions on new data. | **Standard definitions:** [ISO/IEC 23053:2022, 3.1.4 and 3.1.5](https://www.iso.org/standard/74438.html). |
| <span id="glossary-regularisation"><strong>Regularisation, dropout, weight decay and early stopping</strong></span> | In this chapter, regularisation refers to techniques used to reduce overfitting and improve performance on unseen data. Dropout, weight decay and early stopping are examples of such techniques. | **No formal definitions identified** for these terms in the selected standards. The descriptions are educational summaries, not ISO/IEC definitions. |
| <span id="glossary-data-augmentation"><strong>Data augmentation</strong></span> | Creating modified versions of training examples, for example through geometric or appearance transformations, to increase the variety of examples used during training. | **No standalone definition identified** in the selected standards. The selected documents address dataset development and lifecycle activities (e.g. [ISO/PAS 8800:2024, Clause 11](https://www.iso.org/standard/83303.html)), but this entry is an educational explanation rather than a paraphrase of a defined term. |

### Architecture families and perception

| Term | Definition (paraphrased) | Standard source / status |
|---|---|---|
| <span id="glossary-mlp"><strong>Multi-layer perceptron (MLP)</strong></span> | A feed-forward neural-network architecture arranged in an input layer, one or more hidden layers and an output layer. | **No separate MLP definition identified** in the selected standards. [ISO/IEC 22989:2022, 3.4.6 and 3.4.8](https://www.iso.org/standard/74296.html) provide related definitions for feed-forward neural networks and neural networks, but do not define *MLP* in the cited entries. |
| <span id="glossary-cnn"><strong>Convolutional neural network (CNN)</strong></span> | A feed-forward neural network that uses convolution in at least one of its layers. | **Standard definition:** [ISO/IEC 22989:2022, 3.4.2](https://www.iso.org/standard/74296.html). |
| <span id="glossary-rnn"><strong>Recurrent neural network (RNN), LSTM and GRU</strong></span> | An RNN feeds information from a previous processing step into the current step. LSTM is a type of RNN intended to handle both short- and long-span dependencies. GRU is another gated RNN variant discussed in this chapter. | **Standard definitions:** [ISO/IEC 22989:2022, 3.4.10 (RNN) and 3.4.7 (LSTM)](https://www.iso.org/standard/74296.html). **No separate GRU definition identified** in the selected standards; the GRU description is educational. |
| <span id="glossary-encoder-decoder"><strong>Encoder–decoder, autoencoder and latent representation</strong></span> | An encoder maps input data to an internal representation; a decoder maps that representation to an output. An autoencoder is trained to reconstruct its input, using the intermediate representation as a compact encoding. | **No formal definitions identified** in the selected standards. The entry is an educational explanation of common architecture patterns. |
| <span id="glossary-transformer"><strong>Transformer and tokens</strong></span> | A Transformer is a neural-network architecture built around attention mechanisms. It operates on a sequence of tokens, which can represent words, image patches or other input units depending on the application. | **No published Transformer or token definition identified** in the selected editions. A token definition is proposed in [ISO/IEC 22989:2022/FDAmd 1, 3.1.41](https://www.iso.org/standard/88145.html), which remains under approval as of 20 November 2026 and is not treated here as a published definition. |
| <span id="glossary-attention-patterns"><strong>Positional encoding, self-attention, cross-attention and multi-head attention</strong></span> | Positional encoding adds information about sequence order or position. Self-attention relates elements within one input sequence; cross-attention relates elements from different inputs; multi-head attention computes several attention relationships in parallel. | **No formal definitions identified** for these variants in the selected published standards. The proposed [ISO/IEC 22989:2022/FDAmd 1, 3.3.18](https://www.iso.org/standard/88145.html) addresses *attention* generally but remains under approval, not a published standard definition. |
| <span id="glossary-gnn"><strong>Graph neural network (GNN) and message passing</strong></span> | A GNN is a neural network that operates on a graph of nodes and edges. In message passing, each node combines information received from its neighbours with its own state to compute an updated feature vector. | **No formal definitions identified** in the selected standards. The description is an educational summary of a common architecture pattern. |
| <span id="glossary-point-cloud"><strong>Point cloud, LiDAR and voxels</strong></span> | A point cloud is a set of points represented in three-dimensional space. LiDAR is a sensing technology that uses laser light to measure distances; a voxel is a volumetric cell used to discretise 3D space. | **No formal definitions identified** in the selected standards for these three terms in the context used here. The descriptions are explanatory; the selected standards do not define this architecture-specific vocabulary. |
| <span id="glossary-bev"><strong>Bird's-eye view (BEV)</strong></span> | A top-down spatial representation around a vehicle. Information from camera, LiDAR or other sensors can be transformed into this representation and combined. | **No formal definition identified** in the selected standards. This is an explanatory term used in automotive perception literature. |
| <span id="glossary-backbone-neck-head"><strong>Backbone, neck and head</strong></span> | Common functional stages in a perception network: the backbone extracts features, the neck combines or redistributes features, and the head produces task-specific outputs. | **No formal definitions identified** in the selected standards. These are architecture-convention terms used in computer-vision literature. |
| <span id="glossary-yolo"><strong>You Only Look Once (YOLO)</strong></span> | A family of object-detection architectures that predict object locations and classes in a single network evaluation. | **No formal definition identified** in the selected standards. This is the name and concept of a research architecture; the original YOLO paper is listed in Further Reading. |
| <span id="glossary-nms"><strong>Non-Maximum Suppression (NMS)</strong></span> | A post-processing operation that suppresses low-relevance or duplicate bounding-box candidates, typically retaining the higher-scoring detection. | **Standard context only:** [ISO/PAS 8800:2024, 3.1.9](https://www.iso.org/standard/83303.html) gives non-maximum suppression as an example of AI post-processing and describes its use to remove low-relevance and duplicate bounding boxes. It does not provide a standalone definition of *NMS*. |
| <span id="glossary-objectness"><strong>Objectness</strong></span> | A detector output or score estimating whether a candidate region contains an object, distinct from the predicted object class. | **No formal definition identified** in the selected standards. This is a detector-specific explanatory term. |

### Standards reviewed and scope notes

The references below are standards-level sources for the entries above. The glossary uses only clauses that directly define a term or explicitly discuss the concept; it does not infer a definition merely because a standard is relevant to AI safety in general.

- [ISO/IEC 22989:2022 — Artificial intelligence concepts and terminology](https://www.iso.org/standard/74296.html): the primary terminology source for neural networks, neurons, activation functions, convolution, deep learning, parameters, RNNs and LSTMs.
- [ISO/IEC 23053:2022 — Framework for AI systems using machine learning](https://www.iso.org/standard/74438.html): the source for backpropagation, learning rate, generalisation, overfitting and underfitting. It was included as an additional relevant standard because it was identified during the preceding discussion.
- [ISO/PAS 8800:2024 — Road vehicles — Safety and artificial intelligence](https://www.iso.org/standard/83303.html): the source for hyperparameters and AI-specific generalisation; it also provides context for model architecture, linear regression, cost functions, and NMS as an AI post-processing example.
- [ISO/IEC TR 24029-1:2021 — Assessment of the robustness of neural networks — Part 1: Overview](https://www.iso.org/obp/ui?_escaped_fragment_=iso%3Astd%3Aiso-iec%3Atr%3A24029%3A-1%3Aed-1%3Av1%3Aen): relevant to neural networks and robustness terminology. Part 2, [ISO/IEC 24029-2:2023](https://www.iso.org/standard/79804.html), is a methodology for applying formal methods to assess neural-network robustness; it is not used as a source for the architecture definitions in this chapter.
- [ISO/IEC TR 5469:2024 — Functional safety and AI systems](https://www.iso.org/standard/81283.html): its Clause 3 uses the terminology in ISO/IEC 22989 and adds functional-safety concepts. Those safety terms are more appropriate to the later safety chapters than to this neural-network architecture glossary.
- [ISO/TR 4804:2020 — Safety and cybersecurity for automated driving systems](https://www.iso.org/standard/80363.html) is withdrawn and has been superseded by [ISO/TS 5083:2025](https://committee.iso.org/cms/live/live/en/sites/isoorg/contents/data/standard/08/19/81920.html). These documents address automated-driving-system safety, verification and validation, rather than defining most of the neural-network architecture terms in this chapter.

### Mathematical notation

The same symbol can have different meanings in different contexts. The definitions below follow the usage in this chapter; in particular, \(p\) is padding in the convolution equation and the dropout probability in the regularisation discussion, while \(s\) is stride in the convolution equation and a moving estimate in the Adam update.

| Symbol | Meaning in this chapter |
|---|---|
| <span id="notation-f-theta">\(f_\theta\)</span> | The model function, parameterised by \(\theta\). |
| <span id="notation-theta">\(\theta\), \(\theta^*\)</span> | The set of learnable model parameters and, with the asterisk, an optimal parameter setting for the stated objective. |
| <span id="notation-data">\(x_i\), \(y_i\), \(\hat y\)</span> | An input example, its target value, and a model prediction, respectively. |
| <span id="notation-weight-bias">\(w\), \(b\)</span> | A scalar weight and bias in the simple linear model or neuron example. |
| <span id="notation-weight-matrix">\(W\), \(\mathbf b\)</span> | A layer's weight matrix and bias vector. |
| <span id="notation-activation">\(\phi\)</span> | The activation function applied to a neuron's pre-activation value. |
| <span id="notation-loss">\(\mathcal{L}\)</span> | The loss function. |
| <span id="notation-dataset-size">\(N\)</span> | The number of examples in the dataset or objective being averaged. |
| <span id="notation-attention">\(Q\), \(K\), \(V\), \(d_k\)</span> | Query, key and value representations, and the dimension of the key used in the attention scaling term. |
| <span id="notation-transformer">\(d_{model}\), \(h\), \(W_E\), \(W^Q\), \(W^K\), \(W^V\), \(W^O\)</span> | Token embedding size, number of attention heads, the input-embedding projection, and the query, key, value and output projection matrices of (multi-head) attention. |
| <span id="notation-graph">\(G\), \(V\), \(E\), \(\mathcal{N}(v)\), \(\mathbf{h}_v^{(l)}\)</span> | A graph with node set \(V\) and edge set \(E\); the neighbours of node \(v\); and the feature vector of node \(v\) after GNN layer \(l\). |
| <span id="notation-layer-size">\(n_{in}\), \(n_{out}\)</span> | The number of inputs and the number of output neurons in a layer. |
| <span id="notation-normalisation">\(\mu\), \(\sigma^2\), \(\epsilon\), \(\gamma\), \(\beta\)</span> | Mean, variance, a small numerical-stability constant, and learnable scale and shift parameters in the normalisation equation. The optimiser sections also use \(\beta\)-subscripts for Adam's moving averages. |
| <span id="notation-learning-rate">\(\eta\)</span> | Learning rate, the step size used in parameter updates. |
| <span id="notation-gradient">\(g\)</span> | A gradient used in the optimiser update equations. |
| <span id="notation-weight-decay">\(\lambda\)</span> | The regularisation or weight-decay coefficient in the equations where it appears. |
| <span id="notation-convolution">\(k\), \(s\), \(p\)</span> | Kernel size, stride and padding in the convolution output-size equation. |
| <span id="notation-focal-probability">\(p_t\)</span> | The model probability assigned to the target class in the focal-loss expression. |
| <span id="notation-dice-regions">\(A\), \(B\)</span> | The predicted and target regions used in the Dice-loss expression. |
| <span id="notation-regression-metrics">\(R^2\), \(\mathrm{IoU}\)</span> | Coefficient of determination in the linear-regression widget, and intersection over union for comparing regions or boxes. |