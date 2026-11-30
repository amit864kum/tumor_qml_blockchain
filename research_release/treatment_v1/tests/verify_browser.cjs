const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || "playwright");

const directory = process.argv[2];
const base = process.env.MRI_APP_URL;

(async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROME_EXECUTABLE || undefined});
  try {
    const page = await browser.newPage({viewport: {width: 1380, height: 980}});
    page.setDefaultTimeout(45_000);
    const calls = [];
    const errors = [];
    page.on("request", req => calls.push([req.method(), new URL(req.url()).pathname]));
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(base);
    const MRI = path.join(directory, "examples/synthetic-a.jpg");
    await page.locator("#image").setInputFiles(MRI);
    const prediction = page.waitForResponse(res => new URL(res.url()).pathname === "/predict");
    await page.getByRole("button", {name: "Classify slices", exact: true}).click();
    assert.equal((await prediction).status(), 200);
    assert.equal(calls.filter(([, route]) => route.startsWith("/treatment-options")).length, 0);
    assert.equal(calls.filter(([, route]) => route === "/medicine").length, 0);
    await page.getByRole("link", {name: "Research Treatment-Options Recommender"}).click();
    assert.equal(await page.getByRole("heading", {name: "Research Treatment-Options Recommender"}).count(), 1);
    assert.equal(await page.getByText(/No medication should be prescribed or taken/).isVisible(), true);
    await page.locator('#case-choice option[value="gbm-reference"]').waitFor({state: "attached"});
    const choice = page.locator("#case-choice");
    const confirm = page.locator("#confirmation");
    const run = page.getByRole("button", {name: "Evaluate case"});
    const results = [];
    const scenarios = [
      ["gbm-reference", "Options for clinician review", "Radiotherapy with temozolomide", "GBM-TMZ-01"],
      ["gbm-missing-mgmt", "Insufficient clinical information", "MGMT promoter", null],
      ["gbm-allergy", "Clinical review required", "Relevant drug hypersensitivity review", null],
      ["prl-reference", "Options for clinician review", "Cabergoline", "PIT-CAB-01"],
      ["prl-pregnancy-unknown", "Insufficient clinical information", "Pregnancy or lactation review", null],
      ["pituitary-nonfunctioning", "No supported tumor-directed medication", "Specialist pituitary assessment", "PIT-NF-01"],
      ["men-stable", "Options for clinician review", "Observation", "MEN-OBS-01"],
      ["men-growing", "Options for clinician review", "Surgical evaluation", "MEN-SURG-01"],
      ["men-recurrent", "Options for clinician review", "Fractionated radiotherapy", "MEN-RT-01"],
      ["no-tumor", "No supported tumor-directed medication", "independent fictional assessment", null],
      ["unsupported", "Unsupported diagnosis", "no implemented pathway", null],
    ];
    for (const [id, state, clue, rule] of scenarios) {
      await choice.selectOption(id);
      assert.equal(await confirm.isChecked(), false);
      assert.equal(await run.isDisabled(), true);
      assert.equal(await page.locator("#outcome article").count(), 0);
      await confirm.check();
      const pending = page.waitForResponse(res => res.request().method() === "POST" &&
        new URL(res.url()).pathname === "/treatment-options");
      await run.click();
      const response = await pending;
      assert.equal(response.status(), 200);
      const payload = await response.json();
      await page.getByRole("status").filter({hasText: state}).waitFor();
      assert.ok((await page.locator("#outcome").textContent()).includes(clue));
      const card = payload.options[0] || payload.rationale;
      if (rule) {
        assert.equal(card.id, rule);
        assert.equal(card.review_status, "PENDING_QUALIFIED_REVIEW");
        assert.ok(await page.locator("#outcome a").count());
      } else {
        assert.deepEqual(payload.options, []);
      }
      results.push({id, state: payload.state, rule, missing: payload.missing, concerns: payload.concerns});
      if (id === "gbm-reference" || id === "prl-pregnancy-unknown") {
        await page.screenshot({path: path.join(directory, id + ".png"), fullPage: true});
      }
    }
    assert.equal(calls.filter(([method, route]) => method === "POST" && route === "/treatment-options").length,
      scenarios.length);
    assert.deepEqual(errors, []);
    fs.writeFileSync(path.join(directory, "treatment-browser.json"), JSON.stringify({
      status: "PASS", results, independent_confirmation_reset: true, initial_automatic_case_requests: 0,
      initial_automatic_education_requests: 0, page_errors: errors,
    }, null, 2) + "\n");
    console.log("Chrome verified all synthetic case branches, required confirmation, and MRI separation.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
