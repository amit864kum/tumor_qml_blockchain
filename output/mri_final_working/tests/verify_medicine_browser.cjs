// Requires Playwright, the working application, and one de-identified test fixture.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const [image, evidence, expectedAudit] = process.argv.slice(2);
const base = process.env.MRI_APP_URL || "http://127.0.0.1:8505";

(async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROME_EXECUTABLE});
  try {
    const page = await browser.newPage();
    let prediction;
    await page.route("**/predict", async route => {
      const response = await route.fetch();
      prediction = await response.json();
      await route.fulfill({response});
    });
    const lookups = [];
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    page.on("request", request => {
      if (new URL(request.url()).pathname === "/medicine") lookups.push(request.url());
    });
    await page.goto(base);
    const select = page.locator("#diagnosis");
    const confirm = page.locator("#clinician-confirmed");
    const info = page.locator("#medicine-info");
    const home = await info.textContent();
    assert.equal(await confirm.isDisabled(), true);
    const checked = {
      glioma: /adult gliomas/,
      glioblastoma: /temozolomide/,
      meningioma: /observation/,
      pituitary: /management options for pituitary/,
      prolactinoma: /cabergoline and bromocriptine/,
    };
    for (const [diagnosis, expected] of Object.entries(checked)) {
      await select.selectOption(diagnosis);
      assert.equal(await confirm.isChecked(), false);
      assert.equal(await info.textContent(), home.trim());
      const [response] = await Promise.all([
        page.waitForResponse(reply => reply.url().startsWith(base + "/medicine?")), confirm.check(),
      ]);
      const data = await response.json();
      assert.equal(data.status, "EDUCATIONAL_OVERVIEW");
      assert.equal(data.clinical_recommendation_provided, false);
      assert.equal(data.reference.record_id, diagnosis);
      await info.getByText(expected).waitFor();
      assert.equal(new URL(await info.getByRole("link").first().getAttribute("href")).hostname, "www.cancer.gov");
      assert.equal(await info.getByRole("heading", {name: "Tumor management"}).count(), 1);
      assert.equal(await info.getByRole("heading", {name: "Supportive care"}).count(), 1);
      assert.match(await info.textContent(), /relieve symptoms or treatment side effects/);
      assert.equal(await info.getByRole("link", {name: /on supportive care/}).getAttribute("href"),
        "https://www.cancer.gov/types/brain/patient/adult-brain-treatment-pdq");
      await confirm.uncheck();
      assert.equal(await info.textContent(), home.trim());
    }
    const rejected = ["diagnosis=glioblastoma", "diagnosis=glioblastoma&confirmed=false",
      "diagnosis=glioblastoma&confirmed=true&confirmed=false", "diagnosis=no_tumor&confirmed=true",
      "diagnosis=glioblastoma&confirmed=true&request=dose", "diagnosis=prolactinoma&confirmed=true&request=prescribe",
      "diagnosis=glioblastoma&confirmed=true&request=overview&request=dose",
      "diagnosis=glioblastoma&diagnosis=prolactinoma&confirmed=true"];
    for (const query of rejected) {
      const data = await (await page.request.get(`${base}/medicine?${query}`)).json();
      assert.equal(data.status, "ABSTAINED");
      assert.equal(data.clinical_recommendation_provided, false);
      assert.equal("reference" in data, false);
    }
    await select.selectOption("");
    const before = lookups.length;
    await page.locator("#image").setInputFiles(image);
    const [response] = await Promise.all([
      page.waitForResponse(base + "/predict"), page.getByRole("button", {name: "Classify slices"}).click(),
    ]);
    assert.equal(response.status(), 200);
    const baseline = JSON.parse(fs.readFileSync(expectedAudit)).case;
    assert.equal(prediction.input_sha256, baseline.audit_record.file_sha256);
    assert.equal(prediction.checkpoint_sha256, baseline.runtime.checkpoint_sha256);
    assert.equal(prediction.matches_frozen_checkpoint, true);
    assert.equal(prediction.matches_frozen_policy, true);
    assert.equal(prediction.score_threshold, baseline.threshold);
    assert.deepEqual(prediction.scores, baseline.live_scaled_scores);
    assert.equal(prediction.abstained, baseline.abstained);
    await page.getByText("Classified 1 of 1 slice.").waitFor();
    assert.equal(lookups.length, before);
    assert.equal(await select.inputValue(), "");
    assert.equal(await confirm.isChecked(), false);
    assert.equal(await info.getByRole("link").count(), 0);
    assert.deepEqual(errors, []);
    fs.writeFileSync(evidence, JSON.stringify({browser: "Chrome", supported_diagnoses: Object.keys(checked),
      denied_api_scenarios: rejected.length, absence_of_automatic_lookup: true,
      confirmation_reset_verified: true, supportive_care_distinction_verified: true, classifier_matches_previous_audit: true,
      classifier: prediction.run_id, cutoff: prediction.score_threshold}, null, 2) + "\n");
    console.log("Medicine browser checks and frozen classifier parity passed.");
  } finally {
    await browser.close();
  }
})().catch(error => {console.error(error); process.exitCode = 1;});
