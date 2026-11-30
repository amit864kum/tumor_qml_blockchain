// Run with Node.js and Playwright. Pass the montage and two individual MRI files.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || "playwright");

const [montage, first, second, evidencePath] = process.argv.slice(2);
const baseURL = process.env.MRI_APP_URL || "http://127.0.0.1:8505";
const hash = bytes => crypto.createHash("sha256").update(bytes).digest("hex");
const freeze = JSON.parse(fs.readFileSync(path.join(__dirname, "../reproducibility/mri_research_freeze.json")));
const tolerance = 2e-6;

function compare(reference, actual) {
  assert.equal(actual.input_sha256, reference.input_sha256);
  assert.equal(actual.abstained, reference.abstained);
  assert.equal(actual.score_threshold, reference.score_threshold);
  assert.equal(actual.run_id, freeze.installed_application.run_id);
  assert.equal(actual.checkpoint_sha256, freeze.file_sha256[freeze.installed_application.checkpoint]);
  assert.deepEqual(Object.keys(actual.scores), Object.keys(reference.scores));
  const ranked = data => Object.entries(data.scores).sort((a, b) => b[1] - a[1])[0][0];
  assert.equal(ranked(actual), ranked(reference));
  const maxDifference = Math.max(...Object.keys(actual.scores).map(key => Math.abs(actual.scores[key] - reference.scores[key])));
  assert.ok(maxDifference <= tolerance);
  return {sha256: actual.input_sha256, top_class: ranked(actual), abstained: actual.abstained, max_score_difference: maxDifference};
}

(async () => {
  assert.ok(montage && first && second && evidencePath, "Pass the montage, two slice paths and an evidence output path.");
  const browser = await chromium.launch({executablePath: process.env.CHROME_EXECUTABLE || undefined});
  try {
    const page = await browser.newPage({viewport: {width: 420, height: 900}});
    page.setDefaultTimeout(90_000);
    const problems = [];
    const predictions = [];
    const medicineRequests = [];
    page.on("request", request => {
      if (new URL(request.url()).pathname === "/medicine") medicineRequests.push(request.url());
    });
    const montageResponses = new Map();
    // Stream the real server response to Chrome and keep a copy outside its DevTools cache.
    await page.route("**/montage/**", async route => {
      const response = await route.fetch();
      montageResponses.set(new URL(route.request().url()).pathname, await response.json());
      await route.fulfill({response});
    });
    page.on("pageerror", error => problems.push(error.message));
    page.on("response", response => {
      if (response.url() === baseURL + "/predict" && response.ok()) predictions.push(response.json());
    });
    await page.goto(baseURL);
    await page.getByText("Loaded checkpoint · resnet50_M8_seed53 · matches the frozen checkpoint").waitFor();
    const identity = await (await page.request.get(baseURL + "/status")).json();
    assert.equal(identity.matches_frozen_checkpoint, true);
    assert.equal(identity.matches_frozen_policy, true);
    assert.equal(identity.policy_sha256, freeze.file_sha256[freeze.installed_application.policy_file]);
    await page.locator("#diagnosis").selectOption("glioblastoma");
    const upload = async (pathname, data) => page.request.post(baseURL + pathname, {
      data, headers: {"Content-Type": "application/octet-stream"},
    });

    // The whole montage is still blocked at the single-slice endpoint.
    const original = fs.readFileSync(montage);
    const blocked = await upload("/predict", original);
    assert.equal(blocked.status(), 422);
    assert.equal((await blocked.json()).error_code, "montage_input");
    await page.locator("#montage-file").setInputFiles(montage);
    await Promise.all([
      page.waitForResponse(baseURL + "/montage/inspect"),
      page.getByRole("button", {name: "Open panel review"}).click(),
    ]);
    const inspection = montageResponses.get("/montage/inspect");
    assert.equal(inspection.sha256, hash(original));
    const submitPanels = page.getByRole("button", {name: "Classify confirmed panels"});
    await submitPanels.waitFor();
    assert.equal(await page.locator(".panel").count(), 8);
    assert.equal(await submitPanels.isDisabled(), true);
    assert.equal(predictions.length, 0);
    await page.locator("#original-size").check();
    const previewWidth = await page.locator("#montage-preview").evaluate(el => el.getBoundingClientRect().width);
    assert.equal(previewWidth, inspection.width);
    await page.locator("#original-size").uncheck();

    // Edit a confirmed box and verify that the edit revokes its confirmation.
    const editors = page.locator(".panel");
    const firstConfirmation = editors.first().getByRole("checkbox");
    await firstConfirmation.check();
    const leftEdge = editors.first().getByRole("spinbutton", {name: "Left (x)"});
    const editedLeft = Number(await leftEdge.inputValue()) + 1;
    await leftEdge.fill(String(editedLeft));
    assert.equal(await firstConfirmation.isChecked(), false);
    await page.getByRole("button", {name: "Add panel box"}).click();
    assert.equal(await editors.count(), 9);
    await page.getByRole("button", {name: "Remove panel 9"}).click();
    const overlay = page.locator("#panel-overlay");
    await overlay.scrollIntoViewIfNeeded();
    const frame = await overlay.boundingBox();
    await page.mouse.move(frame.x + frame.width * 0.1, frame.y + frame.height * 0.1);
    await page.mouse.down();
    await page.mouse.move(frame.x + frame.width * 0.3, frame.y + frame.height * 0.3);
    await page.mouse.up();
    assert.equal(await editors.count(), 9);
    assert.ok(Math.abs(Number(await editors.last().getByRole("spinbutton", {name: "Left (x)"}).inputValue()) - inspection.width * 0.1) <= 6);
    await page.getByRole("button", {name: "Remove panel 9"}).click();
    for (const editor of await editors.all()) await editor.getByRole("checkbox").check();
    await Promise.all([
      page.waitForResponse(response => response.url().startsWith(baseURL + "/montage/extract?")),
      submitPanels.click(),
    ]);
    const extraction = montageResponses.get("/montage/extract");
    assert.equal(extraction.source_sha256, inspection.sha256);
    assert.equal(extraction.panels[0].bounds[0], editedLeft);
    await page.getByText("Classified 8 of 8 slices.", {exact: true}).waitFor();
    const montageResults = await Promise.all(predictions.splice(0));
    assert.equal(montageResults.length, 8);
    const panelRecords = [];
    for (const [index, panel] of extraction.panels.entries()) {
      const png = Buffer.from(panel.png, "base64");
      const card = page.locator("#panel-results article").nth(index);
      assert.equal(await card.getByRole("heading", {level: 3}).textContent(), `${path.basename(montage)} · Panel ${index + 1}`);
      assert.equal(await card.getAttribute("data-source-sha256"), inspection.sha256);
      assert.equal(await card.getAttribute("data-input-sha256"), hash(png));
      assert.equal(await card.getByRole("link", {name: "Save extracted PNG"}).getAttribute("href"), "data:image/png;base64," + panel.png);
      assert.match(await card.locator(".prediction").textContent(), montageResults[index].abstained ? /Uncertain/ : /Predicted class/);
      const individual = await upload("/predict", png);
      assert.equal(individual.status(), 200);
      panelRecords.push({panel: index + 1, bounds: panel.bounds, ...compare(await individual.json(), montageResults[index])});
    }

    // Mix original JPEGs, an invalid item and the exact extracted PNG in one batch.
    const png = Buffer.from(extraction.panels[0].png, "base64");
    const extractedFile = {name: "reviewed-panel-1.png", mimeType: "image/png", buffer: png};
    const invalidFile = {name: "invalid.png", mimeType: "image/png", buffer: Buffer.from("invalid")};
    const originalFile = file => ({name: path.basename(file), mimeType: "image/jpeg", buffer: fs.readFileSync(file)});
    await page.locator("#image").setInputFiles([originalFile(first), invalidFile, originalFile(second), extractedFile]);
    await page.getByRole("button", {name: "Classify slices"}).click();
    await page.getByText("Classified 3 of 4 slices.", {exact: true}).waitFor();
    const batchResults = await Promise.all(predictions.splice(0));
    const cards = page.locator("#file-results article");
    assert.equal(await cards.count(), 4);
    assert.equal(await cards.nth(1).getByRole("heading").textContent(), "2. invalid.png");
    assert.match(await cards.nth(1).locator(".error").textContent(), /readable JPEG or PNG/);
    const batchRecords = [];
    for (const [index, file] of [originalFile(first), originalFile(second), extractedFile].entries()) {
      const individual = await upload("/predict", file.buffer);
      const record = compare(await individual.json(), batchResults[index]);
      const cardIndex = index ? index + 1 : 0;
      assert.equal(await cards.nth(cardIndex).getByRole("heading", {level: 3}).textContent(), `${cardIndex + 1}. ${file.name}`);
      assert.equal(await cards.nth(cardIndex).getAttribute("data-input-sha256"), hash(file.buffer));
      batchRecords.push({filename: file.name, ...record});
    }
    // Replay the reviewed PNG through the browser's one-file interface as well.
    await page.locator("#image").setInputFiles(extractedFile);
    await page.getByRole("button", {name: "Classify slices"}).click();
    await page.getByText("Classified 1 of 1 slice.", {exact: true}).waitFor();
    const [browserSingle] = await Promise.all(predictions.splice(0));
    const allPathParity = compare(browserSingle, montageResults[0]);
    assert.deepEqual(medicineRequests, []);
    assert.equal(await page.locator("#clinician-confirmed").isChecked(), false);
    assert.equal(await page.locator("#medicine-info a").count(), 0);
    assert.deepEqual(problems, []);
    const evidence = {identity, tolerance, montage: {sha256: inspection.sha256, width: inspection.width,
      height: inspection.height, panels: panelRecords}, batch: batchRecords, isolated_invalid_items: 1,
      first_panel_browser_single_parity: allPathParity, threshold: browserSingle.score_threshold,
      no_medicine_lookup_from_image_workflows: true};
    fs.writeFileSync(evidencePath, JSON.stringify(evidence, null, 2) + "\n");
    console.log("Chrome passed eight reviewed panels, batch and individual parity, and per-item error isolation.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
