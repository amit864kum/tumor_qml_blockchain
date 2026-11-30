// Run the final build workflow against generated nonpatient fixtures.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || "playwright");

const output = process.argv[2];
const base = process.env.MRI_APP_URL;
const blank = path.join(output, "examples/synthetic-blank.png");
const valid = path.join(output, "examples/synthetic-a.jpg");
const montage = path.join(output, "examples/synthetic-mixed-montage.png");
const boxes = [[0, 0, 112, 224], [112, 0, 224, 224], [224, 0, 336, 224]];

function verifyBlank(data) {
  assert.deepEqual(Object.keys(data).filter(key => key !== "bounds").sort(), ["error", "error_code", "state"]);
  assert.equal(data.state, "INPUT_REJECTED");
  assert.equal(data.error_code, "constant_image");
}

(async () => {
  const reference = JSON.parse(fs.readFileSync(path.join(output, "browser_reference.json"))).case;
  const browser = await chromium.launch({executablePath: process.env.CHROME_EXECUTABLE || undefined});
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(45_000);
    const calls = [];
    const errors = [];
    const predictions = [];
    let panels;
    page.on("request", request => calls.push(new URL(request.url()).pathname));
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/predict", async route => {
      const response = await route.fetch();
      predictions.push({status: response.status(), data: await response.json()});
      await route.fulfill({response});
    });
    await page.route(url => url.pathname === "/montage/extract", async route => {
      const response = await route.fetch();
      panels = (await response.json()).panels;
      await route.fulfill({response});
    });
    await page.goto(base);
    await page.getByText("Research Use Only — Not for Clinical Diagnosis", {exact: true}).waitFor();
    const status = await (await page.request.get(base + "/status")).json();
    assert.equal(status.app_release, "mri-final-research-v1");
    assert.equal(status.guard_build, "mri-input-staging-v1");
    assert.equal(status.input_guard, 1);
    assert.equal(status.matches_frozen_checkpoint, true);
    assert.equal(status.matches_frozen_policy, true);
    assert.equal(status.checkpoint_sha256, reference.runtime.checkpoint_sha256);
    assert.equal(status.policy_sha256, reference.runtime.policy_sha256);

    const form = page.locator("#image");
    const button = page.getByRole("button", {name: "Classify slices"});
    const cards = page.locator("#file-results article");
    await form.setInputFiles(blank);
    await button.click();
    await page.getByText("Classified 0 of 1 slice.", {exact: true}).waitFor();
    const [rejection] = predictions.splice(0);
    assert.equal(rejection.status, 422);
    verifyBlank(rejection.data);
    assert.equal(await cards.locator(".prediction, .scores, .outline").count(), 0);

    await form.setInputFiles([valid, blank, valid]);
    await button.click();
    await page.getByText("Classified 2 of 3 slices.", {exact: true}).waitFor();
    const batch = predictions.splice(0);
    assert.deepEqual(batch.map(reply => reply.status), [200, 422, 200]);
    verifyBlank(batch[1].data);
    assert.equal(await cards.nth(1).locator(".prediction, .scores, .outline").count(), 0);
    for (const {data} of [batch[0], batch[2]]) {
      assert.equal(data.input_sha256, reference.audit_record.file_sha256);
      assert.equal(data.score_threshold, reference.threshold);
      assert.deepEqual(data.scores, reference.live_scaled_scores);
      assert.equal(data.abstained, reference.abstained);
    }
    assert.match(await cards.first().locator(".prediction").textContent(),
      reference.abstained ? /Uncertain/ : /Predicted class/);

    await page.locator("#montage-file").setInputFiles(montage);
    await page.getByRole("button", {name: "Open panel review"}).click();
    const submit = page.getByRole("button", {name: "Classify confirmed panels"});
    await submit.waitFor();
    const editors = page.locator(".panel");
    while (await editors.count()) {
      await editors.last().getByRole("button", {name: /Remove panel/}).click();
    }
    const labels = ["Left (x)", "Top (y)", "Right (x)", "Bottom (y)"];
    for (const box of boxes) {
      await page.getByRole("button", {name: "Add panel box"}).click();
      const editor = editors.last();
      for (const [index, label] of labels.entries()) {
        await editor.getByRole("spinbutton", {name: label}).fill(String(box[index]));
      }
    }
    assert.equal(await submit.isDisabled(), true);
    for (const editor of await editors.all()) await editor.getByRole("checkbox").check();
    const start = calls.length;
    await submit.click();
    await page.locator("#montage-status").filter({hasText: /^Classified 2 of 3 slices\.$/}).waitFor();
    assert.deepEqual(panels.map(panel => panel.bounds), boxes);
    verifyBlank(panels[1]);
    const panelCards = page.locator("#panel-results article");
    assert.equal(await panelCards.nth(1).locator(".prediction, .scores, .outline, a").count(), 0);
    assert.equal(calls.slice(start).filter(route => route === "/predict").length, 2);
    assert.equal(calls.filter(route => route === "/medicine").length, 0);
    assert.deepEqual(errors, []);
    fs.writeFileSync(path.join(output, "release-browser.json"), JSON.stringify({
      identity: status, banner_verified: true, blank_status: 422, batch_statuses: [200, 422, 200],
      mixed_montage_scored: 2, mixed_montage_rejected_before_prediction: 1,
      automatic_medicine_requests: 0, exact_frozen_synthetic_score_parity: true,
      synthetic_abstained: reference.abstained,
    }, null, 2) + "\n");
    console.log("Final browser guard, notice, and score-parity checks passed.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
