"use strict";

const byId = (id) => document.getElementById(id);
const fixed = (value) => value.toFixed(3);
const signed = (value) => `${value >= 0 ? "+" : ""}${fixed(value)}`;
const percent = (value) => `${Math.round(value * 100)}%`;
const focusName = (value) => value === "in_focus" ? "In focus" : "Out of focus";
const algorithmNames = {
  otsu_components: "Otsu + connected components",
  otsu_watershed: "Otsu + watershed",
};
const escapeRows = (values) => values.map((value) => {
  const row = document.createElement("tr");
  value.forEach((text, index) => {
    const cell = document.createElement(index ? "td" : "th");
    if (!index) cell.scope = "row";
    cell.textContent = text;
    row.append(cell);
  });
  return row;
});

function options(select, pairs, selected) {
  select.replaceChildren(...pairs.map(([value, label]) => new Option(label, value)));
  if (selected !== undefined && pairs.some(([value]) => String(value) === String(selected))) {
    select.value = selected;
  }
}

function showImage(img, field, source, description) {
  const [width, height] = field.size;
  img.width = width;
  img.height = height;
  img.alt = description;
  if (img.getAttribute("src") !== source) img.src = source;
}

function caption(figure, title, ...lines) {
  const text = figure.querySelector("figcaption");
  text.replaceChildren(document.createTextNode(title));
  for (const line of lines) {
    const span = document.createElement("span");
    span.textContent = line;
    text.append(span);
  }
}

function change(select, offset) {
  select.selectedIndex = (select.selectedIndex + offset + select.length) % select.length;
}

function setupSummary(data) {
  const seg = data.segmentation;
  const focus = data.focus;
  const plates = new Set(seg.map((x) => x.plate)).size;
  const wells = new Set(focus.map((x) => x.well)).size;
  const mixed = data.summary.composed;
  const interval = mixed.paired_interval;
  const interpretation = interval === null ? "Too few plates for a grouped interval."
    : interval[0] > 0 ? "The interval favors the mix in this pilot."
    : interval[1] < 0 ? "The interval favors the fixed recipe in this pilot."
    : "The interval includes zero, so this pilot did not establish an improvement.";
  const range = interval === null ? "" : ` (95% plate interval ${interval.map(signed).join(" to ")})`;
  byId("conclusion").textContent = `On ${seg.length} fields from ${plates} held-out plates, the mix chosen on validation scored ${fixed(mixed.segmentation_f1)} instance F1. The fixed recipe scored ${fixed(data.summary.fixed.segmentation_f1)}. The paired difference was ${signed(mixed.paired_delta)}${range}. ${interpretation} Focus was tested separately on ${focus.length} images from ${wells} wells.`;
  document.querySelector("#summary tbody").replaceChildren(
    ...escapeRows(Object.entries(data.summary).map(([name, score]) => [
      data.models[name], fixed(score.segmentation_f1), fixed(score.focus_f1),
    ])),
  );
  byId("snapshot-id").textContent = `Frozen metrics SHA-256: ${data.metrics_sha256}.`;
}

function setupSegmentation(data, models) {
  const sample = byId("seg-sample");
  const left = byId("seg-left");
  const right = byId("seg-right");
  const toggle = byId("seg-reference");
  const fields = data.segmentation;
  const hardest = fields.reduce((best, row, i) => (
    row.oracle_f1 - row.choices.composed.instance_f1 >
    fields[best].oracle_f1 - fields[best].choices.composed.instance_f1 ? i : best
  ), 0);
  options(sample, fields.map((f, i) => [i, `Field ${i + 1} · plate ${f.plate} · ${f.id.split("_w1")[0]}`]), hardest);
  options(left, models, "fixed");
  options(right, models, "composed");

  function choiceView(figure, field, name) {
    const saved = field.choices[name];
    const [base, predicted, reference] = figure.querySelectorAll("img");
    showImage(base, field, field.image, `DNA in ${field.id}`);
    showImage(predicted, field, saved.outline, `Orange outlines from ${data.models[name]}`);
    if (toggle.checked) showImage(reference, field, field.reference, "Green reference overlay");
    reference.hidden = !toggle.checked;
    const params = saved.parameters;
    const decision = `${algorithmNames[saved.algorithm]} · threshold ×${params.threshold_scale} · min area ${params.min_area} px²`;
    const confidence = `Confidence: algorithm ${percent(saved.algorithm_confidence)}, settings ${percent(saved.parameter_confidence)}`;
    const gated = Math.min(saved.algorithm_confidence, saved.parameter_confidence) < 0.5;
    const score = `Instance F1 ${fixed(saved.instance_f1)}${gated ? " · demo would ask for review" : ""}`;
    caption(figure, data.models[name], decision, score, confidence);
  }

  function update() {
    const field = fields[Number(sample.value)];
    byId("seg-status").textContent = `Field ${Number(sample.value) + 1} of ${fields.length} · ${field.id} · plate ${field.plate}. Best tested grid choice: F1 ${fixed(field.oracle_f1)}.`;
    for (const id of ["seg-input", "seg-human"]) {
      showImage(byId(id).querySelector("img"), field, field.image, `DNA in ${field.id}`);
    }
    showImage(byId("seg-human").querySelector(".outline"), field, field.reference, "Green independent human annotation");
    choiceView(byId("seg-a"), field, left.value);
    choiceView(byId("seg-b"), field, right.value);
  }

  for (const input of [sample, left, right, toggle]) input.addEventListener("change", update);
  for (const [id, step] of [["seg-previous", -1], ["seg-next", 1]]) {
    byId(id).addEventListener("click", () => { change(sample, step); update(); });
  }
  update();
}

function setupFocus(data, models) {
  const well = byId("focus-well");
  const plane = byId("focus-plane");
  const model = byId("focus-model");
  const floor = byId("confidence");
  const wells = new Map();
  for (const field of data.focus) {
    if (!wells.has(field.well)) wells.set(field.well, []);
    wells.get(field.well).push(field);
  }
  options(well, [...wells.keys()].map((key) => [key, key.toUpperCase()]));
  options(model, models, "composed");

  function call(field) {
    const saved = field.choices[model.value];
    const abstained = saved.confidence < Number(floor.value);
    return {
      label: abstained ? `Review manually (top choice: ${focusName(saved.choice)})` : focusName(saved.choice),
      confidence: percent(saved.confidence),
      state: abstained ? "" : saved.choice === field.reference ? "good" : "bad",
    };
  }

  function update() {
    const stack = wells.get(well.value);
    const current = stack.find((field) => field.id === plane.value);
    const reference = stack.find((field) => field.reference === "in_focus");
    byId("confidence-value").value = percent(Number(floor.value));
    const currentFigure = byId("focus-current");
    const saved = call(current);
    showImage(currentFigure.querySelector("img"), current, current.image, `Hoechst well ${current.well}, plane ${current.plane}`);
    caption(currentFigure, `Well ${well.value.toUpperCase()} · plane z${String(current.plane).padStart(2, "0")}`,
      `Reference: ${focusName(current.reference)}`,
      `${data.models[model.value]}: ${saved.label} · ${saved.confidence} confidence`,
      current.condition === "held_out_z" ? "Focal offset absent from training and validation" : "Focal offset also used during development");
    const refFigure = byId("focus-in");
    refFigure.hidden = !reference;
    if (reference) {
      showImage(refFigure.querySelector("img"), reference, reference.image, `Known in-focus plane ${reference.plane} of the same well`);
      caption(refFigure, `In-focus reference in this well · z${String(reference.plane).padStart(2, "0")}`);
    }
    const rows = escapeRows(stack.map((field) => {
      const result = call(field);
      return [String(field.plane).padStart(2, "0"), focusName(field.reference), result.label, result.confidence];
    }));
    rows.forEach((row, i) => { row.cells[2].className = call(stack[i]).state; });
    document.querySelector("#plane-results tbody").replaceChildren(...rows);
  }

  function updatePlanes() {
    const stack = wells.get(well.value);
    const selected = stack.find((field) => field.condition === "held_out_z") || stack[0];
    options(plane, stack.map((field) => [field.id, `z${String(field.plane).padStart(2, "0")}`]), selected.id);
    update();
  }

  for (const [id, step] of [["plane-previous", -1], ["plane-next", 1]]) {
    byId(id).addEventListener("click", () => { change(plane, step); update(); });
  }
  well.addEventListener("change", updatePlanes);
  plane.addEventListener("change", update);
  model.addEventListener("change", update);
  floor.addEventListener("input", update);
  updatePlanes();
}

try {
  const data = JSON.parse(byId("report-data").textContent);
  const models = Object.entries(data.models);
  setupSummary(data);
  setupSegmentation(data, models);
  setupFocus(data, models);
  byId("explorer").hidden = false;
  byId("load-message").hidden = true;
} catch (error) {
  byId("load-message").textContent = "The report could not read its saved data. Check that the full report was built.";
  console.error(error);
}
