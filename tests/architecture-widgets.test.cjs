const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const script = fs.readFileSync(path.join(__dirname, "../src/part-1/architecture-widgets.js"), "utf8");

function setup() {
  const defaults = {
    "mlp-speed": "0.4", "mlp-proximity": "0.6",
    "rnn-sequence": "approach", "rnn-memory": "0.5",
    "encoder-input-1": "0.2", "encoder-input-2": "0.8",
    "encoder-input-3": "0.4", "encoder-input-4": "0.6",
    "emb-size": "16", "emb-pos": "off",
    "attn-mode": "self", "attn-row": "1", "attn-scale": "on",
    "mh-query": "1", "mh-heads": "2",
    "blk-x1": "1", "blk-x2": "3", "blk-x3": "2",
    "gnn-source": "0"
  };
  const elements = new Map();
  const document = {
    getElementById(id) {
      if (!elements.has(id)) {
        elements.set(id, {
          value: defaults[id] || "", textContent: "", disabled: false, listeners: {}, attributes: {},
          setAttribute(name, value) { this.attributes[name] = value; },
          addEventListener(type, handler) { this.listeners[type] = handler; }
        });
      }
      return elements.get(id);
    }
  };
  vm.runInNewContext(script, { document });
  const get = (id) => document.getElementById(id);
  const trigger = (id, type, value) => {
    const element = get(id);
    if (value !== undefined) element.value = value;
    element.listeners[type]();
  };
  return { get, trigger };
}

test("MLP computes each dense layer and recalculates on input changes", () => {
  const { get, trigger } = setup();
  assert.equal(get("mlp-hidden").textContent, "Not computed");
  trigger("mlp-step", "click");
  assert.equal(get("mlp-hidden").textContent, "[0.50, 0.00]");
  assert.equal(get("mlp-output").textContent, "Not computed");
  trigger("mlp-step", "click");
  assert.equal(get("mlp-output").textContent, "0.45");
  assert.equal(get("mlp-step").disabled, true);
  trigger("mlp-proximity", "input", "0");
  assert.equal(get("mlp-hidden").textContent, "[0.00, 0.60]");
  assert.equal(get("mlp-output").textContent, "-0.14");
  assert.equal(get("mlp-step").disabled, true);
  trigger("mlp-reset", "click");
  assert.equal(get("mlp-hidden").textContent, "Not computed");
  assert.equal(get("mlp-step").disabled, false);
});

test("RNN carries state across time and resets when its settings change", () => {
  const { get, trigger } = setup();
  trigger("rnn-step", "click");
  assert.equal(get("rnn-previous").textContent, "0.000");
  assert.equal(get("rnn-state").textContent, Math.tanh(0.2).toFixed(3));
  trigger("rnn-step", "click");
  assert.equal(get("rnn-previous").textContent, Math.tanh(0.2).toFixed(3));
  assert.equal(get("rnn-state").textContent, Math.tanh(0.4 + 0.5 * Math.tanh(0.2)).toFixed(3));
  trigger("rnn-step", "click");
  trigger("rnn-step", "click");
  assert.equal(get("rnn-step").disabled, true);
  trigger("rnn-memory", "input", "0");
  assert.equal(get("rnn-step").disabled, true);
  assert.equal(get("rnn-state").textContent, Math.tanh(0.8).toFixed(3));
  trigger("rnn-reset", "click");
  assert.equal(get("rnn-state").textContent, "Not computed");
  assert.equal(get("rnn-step").disabled, false);
  trigger("rnn-step", "click");
  trigger("rnn-step", "click");
  assert.equal(get("rnn-state").textContent, Math.tanh(0.4).toFixed(3));
  trigger("rnn-sequence", "change", "alternating");
  assert.equal(get("rnn-state").textContent, "Not computed");
  trigger("rnn-step", "click");
  trigger("rnn-step", "click");
  assert.equal(get("rnn-state").textContent, Math.tanh(-0.8).toFixed(3));
});

test("autoencoder shows information loss and exact reconstructions", () => {
  const { get, trigger } = setup();
  trigger("encoder-step", "click");
  assert.equal(get("encoder-latent").textContent, "[0.50, 0.50]");
  trigger("encoder-step", "click");
  assert.equal(get("encoder-output").textContent, "[0.50, 0.50, 0.50, 0.50]");
  assert.match(get("encoder-stats").textContent, /MSE = 0\.0500/);
  assert.equal(get("encoder-step").disabled, true);
  trigger("encoder-input-2", "input", "0.2");
  trigger("encoder-input-4", "input", "0.4");
  assert.equal(get("encoder-output").textContent, "[0.20, 0.20, 0.40, 0.40]");
  assert.match(get("encoder-stats").textContent, /MSE = 0\.0000/);
});

test("graphs reveal and reset calculated node values by stage", () => {
  const { get, trigger } = setup();
  assert.equal(get("mlp-graph-input-1").textContent, "0.40");
  assert.equal(get("mlp-graph-hidden-1").textContent, "?");
  assert.equal(get("mlp-explorer").attributes["data-stage"], "0");
  trigger("mlp-step", "click");
  assert.equal(get("mlp-graph-hidden-1").textContent, "0.50");
  assert.equal(get("mlp-graph-output").textContent, "?");
  assert.equal(get("mlp-explorer").attributes["data-stage"], "1");
  trigger("mlp-step", "click");
  assert.equal(get("mlp-graph-output").textContent, "0.45");
  assert.equal(get("mlp-explorer").attributes["data-stage"], "2");
  trigger("mlp-speed", "input", "1");
  assert.equal(get("mlp-graph-input-1").textContent, "1.00");
  assert.equal(get("mlp-graph-hidden-1").textContent, "1.10");
  assert.equal(get("mlp-graph-output").textContent, "0.63");
  assert.equal(get("mlp-explorer").attributes["data-stage"], "2");
  trigger("mlp-reset", "click");
  assert.equal(get("mlp-graph-hidden-1").textContent, "?");
  assert.equal(get("mlp-explorer").attributes["data-stage"], "0");

  assert.equal(get("encoder-graph-latent-1").textContent, "?");
  trigger("encoder-step", "click");
  assert.equal(get("encoder-graph-latent-1").textContent, "0.50");
  assert.equal(get("encoder-graph-output-1").textContent, "?");
  trigger("encoder-step", "click");
  assert.equal(get("encoder-graph-output-4").textContent, "0.50");
  assert.equal(get("encoder-explorer").attributes["data-stage"], "2");
  trigger("encoder-reset", "click");
  assert.equal(get("encoder-graph-output-4").textContent, "?");
});

test("RNN graph retains each computed state and highlights the current step", () => {
  const { get, trigger } = setup();
  assert.equal(get("rnn-graph-input-1").textContent, "x = 0.2");
  assert.equal(get("rnn-graph-cell-1").attributes["data-status"], "pending");
  trigger("rnn-step", "click");
  assert.equal(get("rnn-graph-state-1").textContent, Math.tanh(0.2).toFixed(2));
  assert.equal(get("rnn-graph-cell-1").attributes["data-status"], "current");
  trigger("rnn-step", "click");
  assert.equal(get("rnn-graph-state-1").textContent, Math.tanh(0.2).toFixed(2));
  assert.equal(get("rnn-graph-state-2").textContent, Math.tanh(0.4 + 0.5 * Math.tanh(0.2)).toFixed(2));
  assert.equal(get("rnn-graph-cell-1").attributes["data-status"], "done");
  assert.equal(get("rnn-graph-cell-2").attributes["data-status"], "current");
  trigger("rnn-sequence", "change", "recede");
  assert.equal(get("rnn-graph-input-1").textContent, "x = 0.8");
  assert.equal(get("rnn-graph-state-1").textContent, "?");
  assert.equal(get("rnn-graph-cell-2").attributes["data-status"], "pending");
});

test("sliders update every diagram immediately, including from the reset state", () => {
  const { get, trigger } = setup();
  trigger("mlp-speed", "input", "0");
  assert.equal(get("mlp-graph-input-1").textContent, "0.00");
  assert.equal(get("mlp-graph-hidden-1").textContent, "0.10");
  assert.equal(get("mlp-graph-output").textContent, "0.17");

  trigger("encoder-input-1", "input", "1");
  assert.equal(get("encoder-graph-input-1").textContent, "1.00");
  assert.equal(get("encoder-graph-latent-1").textContent, "0.90");
  assert.equal(get("encoder-graph-output-2").textContent, "0.90");
  assert.equal(get("encoder-output").textContent, "[0.90, 0.90, 0.50, 0.50]");

  trigger("rnn-memory", "input", "1");
  let state = 0;
  for (const [index, value] of [0.2, 0.4, 0.6, 0.8].entries()) {
    state = Math.tanh(value + state);
    assert.equal(get(`rnn-graph-state-${index + 1}`).textContent, state.toFixed(2));
  }
  assert.equal(get("rnn-state").textContent, state.toFixed(3));
  trigger("rnn-memory", "input", "0");
  assert.equal(get("rnn-graph-state-2").textContent, Math.tanh(0.4).toFixed(2));
  assert.equal(get("rnn-graph-state-4").textContent, Math.tanh(0.8).toFixed(2));
  assert.equal(get("rnn-graph-cell-4").attributes["data-status"], "current");
});

function pooled(tokens) {
  const exps = tokens.map((token) => Math.exp(2 * token));
  const total = exps.reduce((sum, value) => sum + value, 0);
  return tokens.reduce((sum, token, i) => sum + (exps[i] / total) * token, 0);
}

test("embedding widget: position makes the pooled output depend on patch order", () => {
  const { get, trigger } = setup();
  assert.equal(get("emb-tokens").textContent, "[0.90, 0.10, 0.60, 0.30]");
  assert.equal(get("emb-compare").textContent, "Original order");
  assert.match(get("emb-stats").textContent, /1600 tokens/);
  trigger("emb-shuffle", "click");
  assert.equal(get("emb-tokens").textContent, "[0.60, 0.30, 0.90, 0.10]");
  assert.equal(get("emb-output").textContent, pooled([0.9, 0.1, 0.6, 0.3]).toFixed(3));
  assert.equal(get("emb-compare").textContent, "Identical");
  trigger("emb-pos", "change", "on");
  assert.equal(get("emb-tokens").textContent, "[0.60, 0.60, 1.50, 1.00]");
  assert.equal(get("emb-compare").textContent, "Changed");
  trigger("emb-reset", "click");
  assert.equal(get("emb-compare").textContent, "Original order");
  assert.equal(get("emb-graph-pos-2").textContent, "+ position 0.3");
  trigger("emb-size", "change", "32");
  assert.match(get("emb-stats").textContent, /400 tokens/);
});

test("attention widget reproduces the worked example and switches to cross-attention", () => {
  const { get, trigger } = setup();
  assert.equal(get("attn-weights").textContent, "[0.40, 0.20, 0.40]");
  assert.equal(get("attn-output").textContent, "(1.20, 1.00)");
  assert.equal(get("attn-row-1").attributes["data-status"], "selected");
  trigger("attn-scale", "change", "off");
  assert.equal(get("attn-weights").textContent, "[0.42, 0.16, 0.42]");
  trigger("attn-scale", "change", "on");
  trigger("attn-mode", "change", "cross");
  assert.equal(get("attn-weights").textContent, "[0.11, 0.45, 0.45]");
  assert.equal(get("attn-output").textContent, "(1.00, 1.34)");
  assert.equal(get("attn-row-3").attributes["data-status"], "hidden");
  assert.equal(get("attn-rowlabel-1").textContent, "query 1");
  assert.equal(get("attn-collabel-1").textContent, "camera feature 1");
  trigger("attn-row", "change", "3");
  assert.equal(get("attn-row-2").attributes["data-status"], "selected");
  trigger("attn-mode", "change", "self");
  assert.equal(get("attn-row-3").attributes["data-status"], "selected");
  assert.equal(get("attn-w-3-1").textContent !== "", true);
});

test("multi-head widget shows different heads and a single-head fallback", () => {
  const { get, trigger } = setup();
  assert.equal(get("mh-h1-w-1").textContent, "0.72");
  assert.equal(get("mh-h2-w-1").textContent, "0.44");
  assert.equal(get("mh-h2-w-2").textContent, "0.06");
  assert.equal(get("mh-concat").textContent, "[0.64, 0.63]");
  trigger("mh-heads", "change", "1");
  assert.equal(get("mh-row-2").attributes["data-status"], "hidden");
  assert.equal(get("mh-head2").textContent, "Not used");
  assert.equal(get("mh-concat").textContent, "[0.64]");
  trigger("mh-query", "change", "2");
  assert.equal(get("mh-h1-w-2").textContent, "0.70");
});

test("transformer block steps through LayerNorm, attention, residual and FFN", () => {
  const { get, trigger } = setup();
  assert.equal(get("blk-input").textContent, "[1.00, 3.00, 2.00]");
  assert.equal(get("blk-mid").textContent, "Not computed");
  assert.equal(get("blk-box-1").attributes["data-status"], "pending");
  trigger("blk-step", "click");
  assert.equal(get("blk-box-1").attributes["data-status"], "current");
  assert.match(get("blk-stats").textContent, /\[-1\.22, 1\.22, 0\.00\]/);
  trigger("blk-step", "click");
  assert.equal(get("blk-box-1").attributes["data-status"], "done");
  assert.equal(get("blk-box-2").attributes["data-status"], "current");
  assert.equal(get("blk-box-3").attributes["data-status"], "current");
  assert.equal(get("blk-mid").textContent, "[0.63, 3.73, 1.51]");
  trigger("blk-step", "click");
  trigger("blk-step", "click");
  assert.equal(get("blk-output").textContent, "[0.63, 4.25, 1.71]");
  assert.equal(get("blk-box-6").attributes["data-status"], "current");
  assert.equal(get("blk-step").disabled, true);
  trigger("blk-reset", "click");
  assert.equal(get("blk-output").textContent, "Not computed");
  assert.equal(get("blk-step").disabled, false);
  trigger("blk-x1", "input", "2");
  assert.equal(get("blk-x1-value").textContent, "2.0");
  assert.notEqual(get("blk-output").textContent, "Not computed");
});

test("GNN widget spreads information one hop per layer", () => {
  const { get, trigger } = setup();
  assert.equal(get("gnn-val-0").textContent, "1.00");
  assert.equal(get("gnn-reached").textContent, "1 of 5 nodes");
  trigger("gnn-step", "click");
  assert.equal(get("gnn-val-0").textContent, "0.50");
  assert.equal(get("gnn-val-1").textContent, "0.17");
  assert.equal(get("gnn-reached").textContent, "2 of 5 nodes");
  trigger("gnn-step", "click");
  assert.equal(get("gnn-val-2").textContent, "0.04");
  assert.equal(get("gnn-reached").textContent, "4 of 5 nodes");
  assert.equal(get("gnn-ego").textContent, "0.000 (no information yet)");
  trigger("gnn-step", "click");
  assert.equal(get("gnn-ego").textContent, "0.021");
  assert.equal(get("gnn-reached").textContent, "5 of 5 nodes");
  trigger("gnn-step", "click");
  assert.equal(get("gnn-step").disabled, true);
  trigger("gnn-source", "change", "3");
  assert.equal(get("gnn-layer").textContent, "0 of 4");
  assert.equal(get("gnn-val-3").textContent, "1.00");
  assert.equal(get("gnn-step").disabled, false);
});
