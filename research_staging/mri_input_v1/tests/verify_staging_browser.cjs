// Run with the staging launcher, Playwright, and the artifacts produced by the input audit.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || "playwright");

const evidenceDir = process.argv[2];
const base = process.env.MRI_APP_URL || "http://127.0.0.1:8506";
const root = path.resolve(__dirname, "../../..");
const expected = JSON.parse(fs.readFileSync(path.join(evidenceDir, "development_browser_reference.json"))).case;
const valid = path.join(root, "data/raw/brisc2025/brisc2025", expected.path);
const blank = path.join(evidenceDir, "blank.png");
const montage = path.join(evidenceDir, "mixed_montage.png");
const boxes = [[0, 0, 112, 224], [112, 0, 224, 224], [224, 0, 336, 224]];

function verifyBlank(data) {
  assert.deepEqual(Object.keys(data).filter(key => key !== "bounds").sort(), ["error", "error_code", "state"]);
  assert.equal(data.state, "INPUT_REJECTED");
  assert.equal(data.error_code, "constant_image");
  assert.match(data.error, /blank or uniform/);
}

(async () => {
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
    // Read no-store response bodies before forwarding them to the browser.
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
    await page.getByText("RESEARCH ONLY — NOT FOR CLINICAL DIAGNOSIS").waitFor();
    const status = await (await page.request.get(base + "/status")).json();
    assert.equal(status.app_release, "mri-input-staging-v1");
    assert.equal(status.matches_frozen_checkpoint, true);
    assert.equal(status.matches_frozen_policy, true);
    assert.equal(status.checkpoint_sha256, expected.runtime.checkpoint_sha256);
    assert.equal(status.policy_sha256, expected.runtime.policy_sha256);
    assert.match(status.module_path, /mri_input_v1[\\/]server\.py$/);

    const form = page.locator("#image");
    const button = page.getByRole("button", {name: "Classify slices"});
    const cards = page.locator("#file-results article");
    await form.setInputFiles(blank);
    await button.click();
    await page.getByText("Classified 0 of 1 slice.", {exact: true}).waitFor();
    const [rejection] = predictions.splice(0);
    assert.equal(rejection.status, 422);
    verifyBlank(rejection.data);
    assert.match(await cards.first().locator(".error").textContent(), /blank or uniform/);
    assert.equal(await cards.locator(".prediction, .scores, .outline").count(), 0);

    await form.setInputFiles([valid, blank, valid]);
    const before = calls.length;
    await button.click();
    await page.getByText("Classified 2 of 3 slices.", {exact: true}).waitFor();
    assert.equal(calls.slice(before).filter(route => route === "/predict").length, 3);
    assert.equal(await cards.count(), 3);
    assert.match(await cards.nth(1).locator(".error").textContent(), /blank or uniform/);
    assert.equal(await cards.nth(1).locator(".prediction, .scores").count(), 0);
    const batch = predictions.splice(0);
    assert.deepEqual(batch.map(reply => reply.status), [200, 422, 200]);
    verifyBlank(batch[1].data);
    for (const {data: reply} of [batch[0], batch[2]]) {
      assert.equal(reply.input_sha256, expected.audit_record.file_sha256);
      assert.equal(reply.score_threshold, expected.threshold);
      assert.deepEqual(reply.scores, expected.live_scaled_scores);
      assert.equal(reply.abstained, expected.abstained);
    }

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
    assert.equal(await submit.isEnabled(), true);
    const start = calls.length;
    await submit.click();
    await page.locator("#montage-status").filter({hasText: /^Classified 2 of 3 slices\.$/}).waitFor();
    assert.deepEqual(panels.map(panel => panel.bounds), boxes);
    verifyBlank(panels[1]);
    assert.match(await page.locator("#montage-status").textContent(), /Classified 2 of 3 slices/);
    assert.equal(calls.slice(start).filter(route => route === "/predict").length, 2);
    const panelCards = page.locator("#panel-results article");
    assert.equal(await panelCards.count(), 3);
    assert.match(await panelCards.nth(1).locator(".error").textContent(), /blank or uniform/);
    assert.equal(await panelCards.nth(1).locator(".prediction, .scores, .outline, a").count(), 0);
    assert.equal(await panelCards.nth(0).getAttribute("data-input-sha256"), panels[0].sha256);
    assert.equal(await panelCards.nth(2).getAttribute("data-input-sha256"), panels[2].sha256);
    assert.equal(calls.filter(route => route === "/medicine").length, 0);
    assert.equal(await page.locator("#clinician-confirmed").isChecked(), false);

    const bypass = await page.request.post(base + "/predict-batch", {data: fs.readFileSync(blank),
      headers: {"Content-Type": "application/octet-stream"}});
    assert.equal(bypass.status(), 404);
    assert.equal("scores" in (await bypass.json()), false);
    assert.deepEqual(errors, []);
    const result = {identity: status, single_blank: 1, batch_scored: 2, batch_rejected: 1,
      montage_scored: 2, montage_rejected_at_extraction: 1, automatic_medicine_requests: 0,
      alternate_prediction_route_status: 404, development_score_parity: true};
    fs.writeFileSync(path.join(evidenceDir, "staging_browser.json"), JSON.stringify(result, null, 2) + "\n");
    console.log("Chrome verified staging rejection, mixed batch, reviewed montage, exact scores, and medicine separation.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
