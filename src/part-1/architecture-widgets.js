(function () {
  "use strict";

  const el = (id) => document.getElementById(id);
  const format = (values) => `[${values.map((value) => value.toFixed(2)).join(", ")}]`;

  function mlpExplorer() {
    if (!el("mlp-explorer")) return;
    const speed = el("mlp-speed"), proximity = el("mlp-proximity");
    let stage = 0;

    function draw() {
      const x = Number(speed.value), y = Number(proximity.value);
      const hidden = [Math.max(0, x + y - 0.5), Math.max(0, x - y + 0.2)];
      const output = 0.7 * hidden[0] - 0.4 * hidden[1] + 0.1;
      el("mlp-explorer").setAttribute("data-stage", String(stage));
      [x, y].forEach((value, i) => { el(`mlp-graph-input-${i + 1}`).textContent = value.toFixed(2); });
      hidden.forEach((value, i) => { el(`mlp-graph-hidden-${i + 1}`).textContent = stage >= 1 ? value.toFixed(2) : "?"; });
      el("mlp-graph-output").textContent = stage >= 2 ? output.toFixed(2) : "?";
      el("mlp-speed-value").textContent = x.toFixed(1);
      el("mlp-proximity-value").textContent = y.toFixed(1);
      el("mlp-input").textContent = format([x, y]);
      el("mlp-hidden").textContent = stage >= 1 ? format(hidden) : "Not computed";
      el("mlp-output").textContent = stage >= 2 ? output.toFixed(2) : "Not computed";
      el("mlp-stats").textContent = stage === 0
        ? "Press Next layer to calculate the hidden activations."
        : stage === 1
          ? `Hidden = ReLU([speed + proximity - 0.5, speed - proximity + 0.2]) = ${format(hidden)}.`
          : `Output = 0.7 × ${hidden[0].toFixed(2)} - 0.4 × ${hidden[1].toFixed(2)} + 0.1 = ${output.toFixed(2)}.`;
      el("mlp-step").disabled = stage === 2;
    }

    function reset() { stage = 0; draw(); }
    function updateInput() { stage = 2; draw(); }
    el("mlp-step").addEventListener("click", () => { if (stage < 2) stage++; draw(); });
    el("mlp-reset").addEventListener("click", reset);
    speed.addEventListener("input", updateInput);
    proximity.addEventListener("input", updateInput);
    reset();
  }

  function rnnExplorer() {
    if (!el("rnn-explorer")) return;
    const sequence = el("rnn-sequence"), memory = el("rnn-memory");
    const sequences = {
      approach: [0.2, 0.4, 0.6, 0.8],
      recede: [0.8, 0.6, 0.4, 0.2],
      alternating: [0.8, -0.8, 0.8, -0.8]
    };
    let step = 0, state = 0, previous = 0, history = [];

    function draw() {
      const values = sequences[sequence.value];
      values.forEach((value, i) => {
        el(`rnn-graph-input-${i + 1}`).textContent = `x = ${value.toFixed(1)}`;
        el(`rnn-graph-state-${i + 1}`).textContent = i < step ? history[i].toFixed(2) : "?";
        const status = i === step - 1 ? "current" : i < step ? "done" : "pending";
        el(`rnn-graph-cell-${i + 1}`).setAttribute("data-status", status);
      });
      el("rnn-memory-value").textContent = Number(memory.value).toFixed(1);
      el("rnn-input").textContent = format(values);
      el("rnn-previous").textContent = step ? previous.toFixed(3) : "0.000 (initial)";
      el("rnn-state").textContent = step ? state.toFixed(3) : "Not computed";
      el("rnn-stats").textContent = step
        ? `Step ${step} of ${values.length}: tanh(${values[step - 1].toFixed(1)} + ${Number(memory.value).toFixed(1)} × ${previous.toFixed(3)}) = ${state.toFixed(3)}.`
        : "Press Next time step to process the first measurement.";
      el("rnn-step").disabled = step === values.length;
    }

    function advance() {
      const values = sequences[sequence.value];
      if (step < values.length) {
        previous = state;
        state = Math.tanh(values[step] + Number(memory.value) * previous);
        history.push(state);
        step++;
      }
    }

    function clear() { step = 0; state = 0; previous = 0; history = []; }
    function reset() { clear(); draw(); }
    function updateMemory() {
      clear();
      while (step < sequences[sequence.value].length) advance();
      draw();
    }
    el("rnn-step").addEventListener("click", () => {
      advance();
      draw();
    });
    el("rnn-reset").addEventListener("click", reset);
    sequence.addEventListener("change", reset);
    memory.addEventListener("input", updateMemory);
    reset();
  }

  function encoderExplorer() {
    if (!el("encoder-explorer")) return;
    const inputs = [1, 2, 3, 4].map((i) => el(`encoder-input-${i}`));
    let stage = 0;

    function draw() {
      const values = inputs.map((input) => Number(input.value));
      const latent = [(values[0] + values[1]) / 2, (values[2] + values[3]) / 2];
      const reconstructed = [latent[0], latent[0], latent[1], latent[1]];
      const error = values.reduce((sum, value, i) => sum + (value - reconstructed[i]) ** 2, 0) / values.length;
      el("encoder-explorer").setAttribute("data-stage", String(stage));
      values.forEach((value, i) => { el(`encoder-graph-input-${i + 1}`).textContent = value.toFixed(2); });
      latent.forEach((value, i) => { el(`encoder-graph-latent-${i + 1}`).textContent = stage >= 1 ? value.toFixed(2) : "?"; });
      reconstructed.forEach((value, i) => { el(`encoder-graph-output-${i + 1}`).textContent = stage >= 2 ? value.toFixed(2) : "?"; });
      values.forEach((value, i) => { el(`encoder-value-${i + 1}`).textContent = value.toFixed(1); });
      el("encoder-input").textContent = format(values);
      el("encoder-latent").textContent = stage >= 1 ? format(latent) : "Not computed";
      el("encoder-output").textContent = stage >= 2 ? format(reconstructed) : "Not computed";
      el("encoder-stats").textContent = stage === 0
        ? "Press Next stage to encode the input."
        : stage === 1
          ? `Encoder averages adjacent input pairs: ${format(latent)}.`
          : `Decoder repeats the two averages. Reconstruction MSE = ${error.toFixed(4)}.`;
      el("encoder-step").disabled = stage === 2;
    }

    function reset() { stage = 0; draw(); }
    function updateInput() { stage = 2; draw(); }
    el("encoder-step").addEventListener("click", () => { if (stage < 2) stage++; draw(); });
    el("encoder-reset").addEventListener("click", reset);
    inputs.forEach((input) => input.addEventListener("input", updateInput));
    reset();
  }

  function softmax(scores) {
    const max = Math.max(...scores);
    const exps = scores.map((score) => Math.exp(score - max));
    const total = exps.reduce((sum, value) => sum + value, 0);
    return exps.map((value) => value / total);
  }

  function blue(weight) {
    const k = Math.min(1, Math.max(0, weight));
    return `rgb(${Math.round(255 - k * 135)},${Math.round(255 - k * 85)},${Math.round(255 - k * 15)})`;
  }

  function embeddingExplorer() {
    if (!el("emb-explorer")) return;
    const content = [0.9, 0.1, 0.6, 0.3];
    const orders = [[0, 1, 2, 3], [2, 3, 0, 1], [3, 2, 1, 0], [1, 0, 3, 2]];
    let orderIndex = 0;

    const tokensFor = (order, withPosition) => order.map((patch, slot) => content[patch] + (withPosition ? 0.3 * slot : 0));
    function pool(tokens) {
      const weights = softmax(tokens.map((token) => 2 * token));
      return tokens.reduce((sum, token, i) => sum + weights[i] * token, 0);
    }

    function draw() {
      const withPosition = el("emb-pos").value === "on";
      const patchSize = Number(el("emb-size").value) || 16;
      const side = 640 / patchSize, count = side * side;
      const order = orders[orderIndex];
      const tokens = tokensFor(order, withPosition);
      const output = pool(tokens);
      const reference = pool(tokensFor(orders[0], withPosition));
      const same = output.toFixed(4) === reference.toFixed(4);
      order.forEach((patch, slot) => {
        const grey = Math.round(255 - content[patch] * 200);
        el(`emb-patch-${slot + 1}`).setAttribute("fill", `rgb(${grey},${grey},${grey})`);
        el(`emb-graph-content-${slot + 1}`).textContent = `patch ${patch + 1}`;
        el(`emb-graph-pos-${slot + 1}`).textContent = withPosition ? `+ position ${(0.3 * slot).toFixed(1)}` : "+ no position";
        el(`emb-graph-token-${slot + 1}`).textContent = tokens[slot].toFixed(2);
      });
      el("emb-tokens").textContent = format(tokens);
      el("emb-output").textContent = output.toFixed(3);
      el("emb-compare").textContent = orderIndex === 0 ? "Original order" : same ? "Identical" : "Changed";
      el("emb-stats").textContent = `640 × 640 image with ${patchSize} × ${patchSize} patches: ${side} × ${side} = ${count} tokens; ` +
        `the attention matrix has ${count * count} entries per head and layer. ` +
        (orderIndex === 0
          ? "Press Shuffle patches to reorder the patches."
          : same
            ? "Without positional information, the pooled output cannot tell that the patches were reordered."
            : "Because position is added to each slot, the pooled output depends on the patch order.");
    }

    el("emb-shuffle").addEventListener("click", () => { orderIndex = (orderIndex + 1) % orders.length; draw(); });
    el("emb-reset").addEventListener("click", () => { orderIndex = 0; draw(); });
    el("emb-pos").addEventListener("change", draw);
    el("emb-size").addEventListener("change", draw);
    draw();
  }

  function attentionExplorer() {
    if (!el("attn-explorer")) return;
    const keys = [[1, 0], [0, 1], [1, 1]];
    const values = [[1, 0], [0, 1], [2, 2]];
    const queries = { self: [[1, 0], [0, 1], [1, 1]], cross: [[0, 2], [2, 0]] };

    function draw() {
      const mode = el("attn-mode").value === "cross" ? "cross" : "self";
      const rows = queries[mode];
      const scale = el("attn-scale").value === "off" ? 1 : Math.sqrt(2);
      const selected = Math.min(Math.max(Number(el("attn-row").value) || 1, 1), rows.length) - 1;
      const weights = rows.map((q) => softmax(keys.map((k) => (q[0] * k[0] + q[1] * k[1]) / scale)));
      for (let r = 0; r < 3; r++) {
        const active = r < rows.length;
        el(`attn-row-${r + 1}`).setAttribute("data-status", !active ? "hidden" : r === selected ? "selected" : "active");
        el(`attn-rowlabel-${r + 1}`).textContent = active ? `${mode === "self" ? "token" : "query"} ${r + 1}` : "";
        for (let c = 0; c < 3; c++) {
          el(`attn-cell-${r + 1}-${c + 1}`).setAttribute("fill", active ? blue(weights[r][c]) : "#ffffff");
          el(`attn-w-${r + 1}-${c + 1}`).textContent = active ? weights[r][c].toFixed(2) : "";
        }
      }
      for (let c = 0; c < 3; c++) {
        el(`attn-collabel-${c + 1}`).textContent = `${mode === "self" ? "token" : "camera feature"} ${c + 1}`;
      }
      const w = weights[selected];
      const output = [0, 1].map((d) => w.reduce((sum, weight, j) => sum + weight * values[j][d], 0));
      el("attn-query").textContent = `(${rows[selected][0]}, ${rows[selected][1]})`;
      el("attn-weights").textContent = format(w);
      el("attn-output").textContent = `(${output[0].toFixed(2)}, ${output[1].toFixed(2)})`;
      el("attn-stats").textContent = (mode === "self"
        ? "Self-attention: queries, keys and values all come from the same three tokens. "
        : "Cross-attention: queries come from BEV cells; keys and values come from three camera features. ") +
        (scale === 1 ? "Scores are not divided by √d_k." : "Scores are divided by √d_k = √2.");
    }

    ["attn-mode", "attn-row", "attn-scale"].forEach((id) => el(id).addEventListener("change", draw));
    draw();
  }

  function multiHeadExplorer() {
    if (!el("mh-explorer")) return;
    const position = [0, 1, 4, 5];
    const type = [0, 1, 0, 1];
    const speed = [0.8, 0.2, 0.6, 0.1];
    const names = ["Car A", "Pedestrian A", "Car B", "Pedestrian B"];
    const mix = (weights) => weights.reduce((sum, weight, j) => sum + weight * speed[j], 0);

    function draw() {
      const query = Math.min(Math.max(Number(el("mh-query").value) || 1, 1), 4) - 1;
      const twoHeads = el("mh-heads").value !== "1";
      const head1 = softmax(position.map((x) => -Math.abs(position[query] - x)));
      const head2 = softmax(type.map((t) => (t === type[query] ? 2 : 0)));
      el("mh-row-1").setAttribute("data-status", "active");
      el("mh-row-2").setAttribute("data-status", twoHeads ? "active" : "hidden");
      for (let c = 0; c < 4; c++) {
        el(`mh-h1-${c + 1}`).setAttribute("fill", blue(head1[c]));
        el(`mh-h1-w-${c + 1}`).textContent = head1[c].toFixed(2);
        el(`mh-h2-${c + 1}`).setAttribute("fill", twoHeads ? blue(head2[c]) : "#ffffff");
        el(`mh-h2-w-${c + 1}`).textContent = twoHeads ? head2[c].toFixed(2) : "";
      }
      const out1 = mix(head1), out2 = mix(head2);
      el("mh-head1").textContent = out1.toFixed(2);
      el("mh-head2").textContent = twoHeads ? out2.toFixed(2) : "Not used";
      el("mh-concat").textContent = twoHeads ? `[${out1.toFixed(2)}, ${out2.toFixed(2)}]` : `[${out1.toFixed(2)}]`;
      el("mh-stats").textContent = `Query token: ${names[query]}. Head 1 favours nearby tokens; ` +
        (twoHeads ? "head 2 favours tokens of the same type, so the two heads gather different information." : "a single head can express only one such preference at a time.");
    }

    ["mh-query", "mh-heads"].forEach((id) => el(id).addEventListener("change", draw));
    draw();
  }

  function blockExplorer() {
    if (!el("blk-explorer")) return;
    const inputs = [1, 2, 3].map((i) => el(`blk-x${i}`));
    const attention = [[0.5, 0.2, -0.3], [-0.2, 0.4, 0.1], [0.3, -0.1, 0.2]];
    const expand = [[1, -1, 0], [0, 1, -1], [-1, 0, 1], [0.5, 0.5, 0.5]];
    const contract = [[0.3, 0, 0, 0.2], [0, 0.3, 0, 0.2], [0, 0, 0.3, 0.2]];
    const boxStage = [1, 2, 2, 3, 4, 4];
    let stage = 0;

    const matVec = (m, v) => m.map((row) => row.reduce((sum, weight, j) => sum + weight * v[j], 0));
    const add = (a, b) => a.map((value, i) => value + b[i]);
    function layerNorm(v) {
      const mean = v.reduce((sum, value) => sum + value, 0) / v.length;
      const variance = v.reduce((sum, value) => sum + (value - mean) ** 2, 0) / v.length;
      return v.map((value) => (value - mean) / Math.sqrt(variance + 1e-5));
    }

    function draw() {
      const x = inputs.map((input) => Number(input.value));
      const norm1 = layerNorm(x);
      const attended = matVec(attention, norm1);
      const mid = add(x, attended);
      const norm2 = layerNorm(mid);
      const ffn = matVec(contract, matVec(expand, norm2).map((value) => Math.max(0, value)));
      const out = add(mid, ffn);
      x.forEach((value, i) => { el(`blk-x${i + 1}-value`).textContent = value.toFixed(1); });
      boxStage.forEach((s, i) => {
        el(`blk-box-${i + 1}`).setAttribute("data-status", stage > s ? "done" : stage === s ? "current" : "pending");
      });
      el("blk-input").textContent = format(x);
      el("blk-mid").textContent = stage >= 2 ? format(mid) : "Not computed";
      el("blk-output").textContent = stage >= 4 ? format(out) : "Not computed";
      el("blk-stats").textContent = [
        "Press Next step to start with the first LayerNorm.",
        `LayerNorm rescales the input to mean 0 and variance 1: ${format(norm1)}.`,
        `Attention output ${format(attended)} is added to the input (residual connection): ${format(mid)}.`,
        `The second LayerNorm rescales the intermediate result: ${format(norm2)}.`,
        `The feed-forward output ${format(ffn)} is added to the intermediate result (residual connection): ${format(out)}.`
      ][stage];
      el("blk-step").disabled = stage === 4;
    }

    el("blk-step").addEventListener("click", () => { if (stage < 4) stage++; draw(); });
    el("blk-reset").addEventListener("click", () => { stage = 0; draw(); });
    inputs.forEach((input) => input.addEventListener("input", () => { stage = 4; draw(); }));
    draw();
  }

  function gnnExplorer() {
    if (!el("gnn-explorer")) return;
    const count = 5;
    const edges = [[0, 1], [1, 2], [2, 3], [1, 4]];
    const neighbours = Array.from({ length: count }, (_, v) =>
      edges.filter((edge) => edge.includes(v)).map((edge) => (edge[0] === v ? edge[1] : edge[0])));
    const maxLayers = 4;
    let layer = 0;

    function run(source, layers) {
      let h = Array.from({ length: count }, (_, v) => (v === source ? 1 : 0));
      for (let l = 0; l < layers; l++) {
        const previous = h;
        h = previous.map((value, v) => 0.5 * value + 0.5 * neighbours[v].reduce((sum, u) => sum + previous[u], 0) / neighbours[v].length);
      }
      return h;
    }

    function draw() {
      const source = Math.min(Math.max(Number(el("gnn-source").value) || 0, 0), count - 1);
      const h = run(source, layer);
      h.forEach((value, v) => {
        const k = Math.sqrt(value);
        el(`gnn-node-${v}`).setAttribute("fill", `rgb(255,${Math.round(255 - k * 120)},${Math.round(255 - k * 200)})`);
        el(`gnn-val-${v}`).textContent = value.toFixed(2);
      });
      const reached = h.filter((value) => value > 0).length;
      el("gnn-layer").textContent = `${layer} of ${maxLayers}`;
      el("gnn-reached").textContent = `${reached} of ${count} nodes`;
      el("gnn-ego").textContent = h[3] > 0 ? h[3].toFixed(3) : "0.000 (no information yet)";
      el("gnn-stats").textContent = layer === 0
        ? "Press Next layer: each node averages its own value with the mean of its neighbours."
        : `After ${layer} layer${layer === 1 ? "" : "s"}, information has travelled at most ${layer} hop${layer === 1 ? "" : "s"} from the source node.`;
      el("gnn-step").disabled = layer === maxLayers;
    }

    el("gnn-step").addEventListener("click", () => { if (layer < maxLayers) layer++; draw(); });
    el("gnn-reset").addEventListener("click", () => { layer = 0; draw(); });
    el("gnn-source").addEventListener("change", () => { layer = 0; draw(); });
    draw();
  }

  mlpExplorer();
  rnnExplorer();
  encoderExplorer();
  embeddingExplorer();
  attentionExplorer();
  multiHeadExplorer();
  blockExplorer();
  gnnExplorer();
})();
