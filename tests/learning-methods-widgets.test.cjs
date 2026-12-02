const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const script = fs.readFileSync(path.join(__dirname, "../src/part-1/learning-methods-widgets.js"), "utf8");

function setup() {
  const defaults = {
    "supervised-threshold": "0", "supervised-labels": "clean", "supervised-point-class": "0",
    "self-task": "mask", "self-strength": "0.4",
    "cluster-count": "3", "cluster-point-color": "0",
    "pseudo-threshold": "0.65", "pseudo-seeds": "clean",
    "rl-penalty": "5",
    "imitation-method": "cloning", "imitation-error": "0.5"
  };
  const elements = new Map();
  const context = new Proxy({}, {
    get(target, key) {
      if (!(key in target)) target[key] = (...args) => {
        for (const arg of args) {
          if (typeof arg === "number") assert.ok(Number.isFinite(arg), `${String(key)} received ${arg}`);
        }
      };
      return target[key];
    }
  });
  const document = {
    getElementById(id) {
      if (!elements.has(id)) {
        elements.set(id, {
          value: defaults[id] || "", textContent: "", disabled: false, listeners: {},
          width: id.includes("rl-") ? 520 : 620,
          height: 300,
          getContext: () => context,
          getBoundingClientRect() { return { left: 0, top: 0, width: this.width, height: this.height }; },
          addEventListener(type, handler) { this.listeners[type] = handler; }
        });
      }
      return elements.get(id);
    }
  };
  const timers = [];
  const setInterval = (fn) => timers.push(fn) && timers.length;
  const clearInterval = () => timers.length = 0;
  vm.runInNewContext(script, { document, Math, Number, Infinity, NaN, setInterval, clearInterval });
  const get = (id) => document.getElementById(id);
  const trigger = (id, type, value, event) => {
    const element = get(id);
    if (value !== undefined) element.value = value;
    element.listeners[type](event);
  };
  return { get, trigger, tick: () => timers.forEach((fn) => fn()) };
}

test("supervised example learns w and b by gradient descent and improves accuracy", () => {
  const { get, trigger, tick } = setup();
  assert.match(get("supervised-stats").textContent, /Epoch = 0 \| w = 1\.00 \| b = 0\.00.*Accuracy against true labels = 50%.*Incorrect training labels = 0\/10/);
  trigger("supervised-step", "click");
  assert.match(get("supervised-stats").textContent, /Epoch = 1 /);
  trigger("supervised-train", "click");
  assert.equal(get("supervised-train").textContent, "Pause");
  for (let i = 0; i < 200; i++) tick();
  const stats = get("supervised-stats").textContent;
  assert.match(stats, /Epoch = 600 /);
  assert.match(stats, /Accuracy against true labels = 100%/);
  assert.match(stats, /Threshold \(-b\/w\) = 0\.4\d/);
  assert.equal(get("supervised-train").textContent, "Training finished");
  trigger("supervised-labels", "change", "three-flipped");
  assert.match(get("supervised-stats").textContent, /Incorrect training labels = 3\/10/);
  trigger("supervised-reset", "click");
  assert.match(get("supervised-stats").textContent, /Epoch = 0 /);
  assert.equal(get("supervised-train").textContent, "Train");

  trigger("supervised-canvas", "click", undefined, { clientX: 310, clientY: 80 });
  assert.match(get("supervised-stats").textContent, /Points = 11/);
  trigger("supervised-canvas", "click", undefined, { clientX: 95.6, clientY: 214.8 });
  assert.match(get("supervised-stats").textContent, /Point 1 is selected/);
  trigger("supervised-point-class", "change", "1");
  assert.match(get("supervised-stats").textContent, /Point 1 is selected/);
  trigger("supervised-canvas", "dblclick", undefined, { clientX: 310, clientY: 80 });
  assert.match(get("supervised-stats").textContent, /Points = 10/);
});

test("self-supervised tasks derive masking or contrastive targets without labels", () => {
  const { get, trigger } = setup();
  assert.match(get("self-task-output").textContent, /Recover 2 hidden image columns/);
  trigger("self-train", "click");
  assert.match(get("self-stats").textContent, /Round 1/);
  trigger("self-task", "change", "contrast");
  assert.match(get("self-task-output").textContent, /Pull two views together/);
  assert.match(get("self-stats").textContent, /positive-pair similarity/);
});

test("k-means iteration assigns points and decreases within-cluster distance", () => {
  const { get, trigger } = setup();
  assert.match(get("cluster-stats").textContent, /Run an iteration/);
  trigger("cluster-step", "click");
  const first = Number(get("cluster-stats").textContent.match(/distance = (\d+\.\d+)/)[1]);
  trigger("cluster-step", "click");
  const second = Number(get("cluster-stats").textContent.match(/distance = (\d+\.\d+)/)[1]);
  assert.ok(second <= first, `${second} should not exceed ${first}`);
  trigger("cluster-count", "input", "4");
  assert.match(get("cluster-stats").textContent, /k = 4 \| Iteration = 0/);

  trigger("cluster-point-color", "change", "1");
  trigger("unsupervised-canvas", "click", undefined, { clientX: 310, clientY: 250 });
  assert.match(get("cluster-stats").textContent, /Points = 16/);
  trigger("unsupervised-canvas", "click", undefined, { clientX: 100.24, clientY: 224.24 });
  trigger("cluster-point-color", "change", "2");
  assert.match(get("cluster-stats").textContent, /Point 1 is selected/);
  trigger("unsupervised-canvas", "dblclick", undefined, { clientX: 310, clientY: 250 });
  assert.match(get("cluster-stats").textContent, /Points = 15/);
  trigger("cluster-restore", "click");
  assert.match(get("cluster-stats").textContent, /Points = 15 \| k = 4 \| Iteration = 0/);
});

test("pseudo-labelling rounds expose a bad seed and stricter thresholds", () => {
  const { get, trigger } = setup();
  trigger("pseudo-round", "click");
  const clean = get("pseudo-stats").textContent;
  assert.match(clean, /Pseudo-labels accepted = 1 \| Correct = 1/);
  trigger("pseudo-seeds", "change", "noisy");
  assert.match(get("pseudo-stats").textContent, /Seed-label error = 1 of 6/);
  trigger("pseudo-threshold", "input", "0.95");
  trigger("pseudo-round", "click");
  assert.match(get("pseudo-stats").textContent, /Pseudo-labels accepted = 0/);
});

test("reinforcement training accumulates episodes and responds to reward penalties", () => {
  const { get, trigger } = setup();
  assert.match(get("rl-stats").textContent, /Episodes trained = 0/);
  trigger("rl-train", "click");
  assert.match(get("rl-stats").textContent, /Episodes trained = 50.*Hazard penalty = 5\.0/);
  trigger("rl-penalty", "change", "20");
  assert.match(get("rl-stats").textContent, /Episodes trained = 0.*Hazard penalty = 20\.0/);
});

test("DAgger-style corrections reduce final imitation rollout drift", () => {
  const { get, trigger } = setup();
  for (let step = 0; step < 16; step++) trigger("imitation-step", "click");
  const cloned = Number(get("imitation-stats").textContent.match(/Final offset = (-?\d+\.\d+)/)[1]);
  trigger("imitation-method", "change", "dagger");
  for (let step = 0; step < 16; step++) trigger("imitation-step", "click");
  const corrected = Number(get("imitation-stats").textContent.match(/Final offset = (-?\d+\.\d+)/)[1]);
  assert.ok(Math.abs(corrected) < Math.abs(cloned), `${corrected} should be smaller than ${cloned}`);
  assert.equal(get("imitation-step").disabled, true);
});
