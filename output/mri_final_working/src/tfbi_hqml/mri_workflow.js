const MAX_ITEMS = 12;
const MAX_BYTES = 8 * 1024 * 1024;
const MIN_EDGE = 16;
const byId = id => document.getElementById(id);

async function uploadImage(path, file) {
  if (!file.size || file.size > MAX_BYTES) throw new Error("Choose an image up to 8 MiB.");
  const response = await fetch(path, {
    method: "POST", headers: {"Content-Type": "application/octet-stream"}, body: file,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The image could not be processed.");
  return data;
}

async function classifyItems(items, results, status) {
  results.replaceChildren();
  let complete = 0;
  for (const [index, item] of items.entries()) {
    status.textContent = `Processing ${index + 1} of ${items.length}…`;
    const card = document.createElement("article");
    card.className = "result";
    const heading = document.createElement("h3");
    heading.textContent = item.name;
    card.append(heading);
    results.append(card);
    if (item.bounds) {
      card.dataset.sourceSha256 = item.sourceSha256;
      const position = document.createElement("p");
      position.className = "detail";
      position.textContent = `Source pixels (left, top, right, bottom) · ${item.bounds.join(", ")}`;
      card.append(position);
    }
    try {
      if (item.error) throw new Error(item.error);
      if (item.pngUrl) {
        const panel = document.createElement("img");
        panel.className = "outline";
        panel.alt = "Extracted slice";
        panel.src = item.pngUrl;
        const download = document.createElement("a");
        download.href = item.pngUrl;
        download.download = item.downloadName;
        download.textContent = "Save extracted PNG";
        card.append(panel, download);
      }
      const data = await uploadImage("/predict", item.file);
      if (item.sha256 && data.input_sha256 !== item.sha256) throw new Error("The panel upload did not match the reviewed crop.");
      renderPrediction(card, data);
      complete++;
    } catch (error) {
      const message = document.createElement("p");
      message.className = "error";
      message.textContent = error.message || "The prediction could not be completed.";
      card.append(message);
    }
  }
  status.textContent = `Classified ${complete} of ${items.length} ${items.length === 1 ? "slice" : "slices"}.`;
}

const batch = byId("upload");
const batchInput = byId("image");
const fileResults = byId("file-results");
const fileStatus = byId("status");
batchInput.addEventListener("change", () => {
  fileResults.replaceChildren();
  fileStatus.textContent = "";
});
batch.addEventListener("submit", async event => {
  event.preventDefault();
  const files = Array.from(batchInput.files);
  if (files.length < 1 || files.length > MAX_ITEMS) {
    fileStatus.textContent = `Select between 1 and ${MAX_ITEMS} individual slices.`;
    return;
  }
  batch.querySelector("fieldset").disabled = true;
  try {
    await classifyItems(files.map((file, index) => ({file, name: `${index + 1}. ${file.name}`})), fileResults, fileStatus);
  } finally {
    batch.querySelector("fieldset").disabled = false;
  }
});

const montageForm = byId("montage-upload");
const montageInput = byId("montage-file");
const montageStatus = byId("montage-status");
const panelResults = byId("panel-results");
const review = byId("panel-review");
const preview = byId("montage-preview");
const overlay = byId("panel-overlay");
const originalSize = byId("original-size");
const addButton = byId("add-panel");
const classifyButton = byId("classify-panels");
const coordLabels = ["Left (x)", "Top (y)", "Right (x)", "Bottom (y)"];
let source;
let boxes = [];
let drag;
let extracting = false;

function updateScale() {
  preview.parentElement.style.width = originalSize.checked ? `${source.width}px` : "100%";
}
originalSize.addEventListener("change", updateScale);

function validBounds(bounds) {
  const [left, top, right, bottom] = bounds;
  return bounds.every(Number.isInteger) && left >= 0 && top >= 0 && right <= source.width && bottom <= source.height
    && right - left >= MIN_EDGE && bottom - top >= MIN_EDGE;
}

function updateOverlay() {
  const shapes = [];
  for (const [index, box] of [...boxes, ...(drag ? [{bounds: drag.bounds}] : [])].entries()) {
    if (!validBounds(box.bounds)) continue;
    const [left, top, right, bottom] = box.bounds;
    const ns = "http://www.w3.org/2000/svg";
    const rect = document.createElementNS(ns, "rect");
    for (const [name, value] of Object.entries({x: left, y: top, width: right - left, height: bottom - top})) {
      rect.setAttribute(name, value);
    }
    if (box.confirmed) rect.classList.add("confirmed");
    const text = document.createElementNS(ns, "text");
    const textSize = Math.max(12, source.width / 30);
    text.setAttribute("x", left + 4);
    text.setAttribute("y", top + textSize);
    text.setAttribute("font-size", textSize);
    text.textContent = index + 1;
    shapes.push(rect, text);
  }
  overlay.replaceChildren(...shapes);
}

function updateReview() {
  addButton.disabled = boxes.length >= MAX_ITEMS;
  classifyButton.disabled = !boxes.length || boxes.some(box => !box.confirmed || !validBounds(box.bounds));
  updateOverlay();
}

function showPanelEditors() {
  const editors = boxes.map((box, index) => {
    const editor = document.createElement("fieldset");
    editor.className = "panel";
    const legend = document.createElement("legend");
    legend.textContent = `Panel ${index + 1}`;
    const bounds = document.createElement("div");
    bounds.className = "bounds";
    const confirmLabel = document.createElement("label");
    confirmLabel.className = "confirm";
    const confirm = document.createElement("input");
    confirm.type = "checkbox";
    confirm.checked = box.confirmed;
    confirm.disabled = !validBounds(box.bounds);
    confirm.addEventListener("change", () => {
      box.confirmed = confirm.checked;
      panelResults.replaceChildren();
      updateReview();
    });
    confirmLabel.append(confirm, "I checked that this box contains one complete slice");
    for (const [coordinate, name] of coordLabels.entries()) {
      const label = document.createElement("label");
      label.textContent = name;
      const input = document.createElement("input");
      input.type = "number";
      input.min = 0;
      input.max = coordinate % 2 === 0 ? source.width : source.height;
      input.value = Number.isNaN(box.bounds[coordinate]) ? "" : box.bounds[coordinate];
      input.addEventListener("input", () => {
        box.bounds[coordinate] = input.valueAsNumber;
        box.confirmed = confirm.checked = false;
        confirm.disabled = !validBounds(box.bounds);
        panelResults.replaceChildren();
        updateReview();
      });
      label.append(input);
      bounds.append(label);
    }
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = `Remove panel ${index + 1}`;
    remove.addEventListener("click", () => {
      boxes.splice(index, 1);
      panelResults.replaceChildren();
      showPanelEditors();
      addButton.focus();
    });
    editor.append(legend, bounds, confirmLabel, remove);
    return editor;
  });
  byId("panel-list").replaceChildren(...editors);
  updateReview();
}

function addPanel(bounds) {
  boxes.push({bounds, confirmed: false});
  panelResults.replaceChildren();
  showPanelEditors();
}
addButton.addEventListener("click", () => {
  addPanel([NaN, NaN, NaN, NaN]);
  byId("panel-list").lastElementChild.querySelector("input").focus();
});

function pixelPoint(event) {
  const rect = overlay.getBoundingClientRect();
  const clamp = (value, limit) => Math.max(0, Math.min(limit, Math.round(value * limit)));
  return [clamp((event.clientX - rect.left) / rect.width, source.width),
    clamp((event.clientY - rect.top) / rect.height, source.height)];
}
overlay.addEventListener("pointerdown", event => {
  if (extracting || !source || boxes.length >= MAX_ITEMS || drag || event.button !== 0) return;
  overlay.setPointerCapture(event.pointerId);
  const start = pixelPoint(event);
  drag = {pointer: event.pointerId, start, bounds: [...start, ...start]};
});
function trackBox(event) {
  const [x, y] = pixelPoint(event);
  const [left, top] = drag.start;
  drag.bounds = [Math.min(left, x), Math.min(top, y), Math.max(left, x), Math.max(top, y)];
}
overlay.addEventListener("pointermove", event => {
  if (drag?.pointer !== event.pointerId) return;
  trackBox(event);
  updateOverlay();
});
overlay.addEventListener("pointerup", event => {
  if (drag?.pointer !== event.pointerId) return;
  trackBox(event);
  const {bounds} = drag;
  drag = undefined;
  if (validBounds(bounds)) addPanel(bounds);
  else updateOverlay();
});
overlay.addEventListener("lostpointercapture", () => {
  if (!drag) return;
  drag = undefined;
  updateOverlay();
});

function clearReview() {
  source = undefined;
  drag = undefined;
  boxes = [];
  review.hidden = true;
  preview.removeAttribute("src");
  byId("panel-list").replaceChildren();
  overlay.replaceChildren();
  panelResults.replaceChildren();
  montageStatus.textContent = "";
}
montageInput.addEventListener("change", clearReview);
montageForm.addEventListener("submit", async event => {
  event.preventDefault();
  clearReview();
  const file = montageInput.files[0];
  montageForm.querySelector("fieldset").disabled = true;
  montageStatus.textContent = "Preparing the original-resolution preview…";
  try {
    const data = await uploadImage("/montage/inspect", file);
    source = {file, width: data.width, height: data.height, sha256: data.sha256};
    preview.src = "data:image/png;base64," + data.preview;
    overlay.setAttribute("viewBox", `0 0 ${source.width} ${source.height}`);
    originalSize.checked = false;
    updateScale();
    byId("source-info").textContent = `${file.name} · ${source.width} × ${source.height} source pixels`;
    if (data.suggestions.length && data.suggestions.length <= MAX_ITEMS) {
      boxes = data.suggestions.map(bounds => ({bounds, confirmed: false}));
    }
    showPanelEditors();
    review.hidden = false;
    montageStatus.textContent = boxes.length ? `Review ${boxes.length} suggested panel boxes.` : "Draw or enter panel boxes manually.";
  } catch (error) {
    montageStatus.textContent = error.message || "The montage could not be opened.";
  } finally {
    montageForm.querySelector("fieldset").disabled = false;
  }
});

review.addEventListener("submit", async event => {
  event.preventDefault();
  if (!source || extracting || classifyButton.disabled) return;
  extracting = true;
  montageForm.querySelector("fieldset").disabled = review.querySelector("fieldset").disabled = true;
  panelResults.replaceChildren();
  montageStatus.textContent = "Extracting confirmed source pixels…";
  try {
    const query = new URLSearchParams({source: source.sha256, bounds: JSON.stringify(boxes.map(box => box.bounds))});
    const data = await uploadImage("/montage/extract?" + query, source.file);
    const items = data.panels.map((panel, index) => ({
      ...panel,
      name: `${source.file.name} · Panel ${index + 1}`,
      downloadName: `${source.file.name.replace(/\.[^.]+$/, "")}-panel-${index + 1}.png`,
      sourceSha256: data.source_sha256,
      pngUrl: panel.png ? "data:image/png;base64," + panel.png : null,
    }));
    for (const item of items) {
      if (item.pngUrl) item.file = await (await fetch(item.pngUrl)).blob();
    }
    await classifyItems(items, panelResults, montageStatus);
  } catch (error) {
    montageStatus.textContent = error.message || "The confirmed panels could not be extracted.";
  } finally {
    extracting = false;
    montageForm.querySelector("fieldset").disabled = review.querySelector("fieldset").disabled = false;
  }
});
