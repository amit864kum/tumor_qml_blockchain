const assert = require("node:assert/strict");
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || "playwright");

async function verify() {
  const base = process.env.MRI_APP_URL;
  const browser = await chromium.launch({executablePath: process.env.CHROME_EXECUTABLE || undefined});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(base);
    const runtime = await (await page.request.get(base + "/status")).json();
    assert.equal(runtime.run_id, "resnet50_M8_seed53");
    assert.equal(runtime.matches_frozen_checkpoint, true);
    assert.equal(runtime.matches_frozen_policy, true);
    assert.equal(await page.locator("#medicine").getByRole("link", {name: "Treatment options for clinician review"}).isVisible(), true);
    await page.locator("#image").setInputFiles(process.argv[2]);
    await page.getByRole("button", {name: "Classify slices"}).click();
    await page.getByRole("link", {name: "Read about this MRI label"}).click();
    await page.getByText("65 of 65 reference scenarios").waitFor();
    assert.equal(await page.locator("#clinical-diagnosis").inputValue(), "");
    const data = await (await page.request.get(base + "/tumor-reference/catalog")).json();
    assert.deepEqual([data.scenarios.length, data.supportive.length, data.sources.length, data.papers.length], [65, 3, 69, 19]);

    await page.locator("#search").fill("AG01");
    await page.getByText("1 of 65 reference scenarios").waitFor();
    const reference = page.locator("#scenarios article");
    await reference.getByText("Conditions, limitations and evidence").click();
    await reference.getByText("Requires specialist review.").waitFor();
    await reference.getByText(/Concurrent treatment — Radiotherapy \+ Temozolomide/).waitFor();
    assert.equal(await reference.locator('a[href="https://pubmed.ncbi.nlm.nih.gov/15758009/"]').count(), 1);
    await page.locator("#search").clear();
    assert.equal(await page.locator("#research-records article").count(), 7);
    assert.equal(await page.locator("#supportive-records article").count(), 3);
    await page.locator("#evidence-index summary").first().click();
    await page.getByText("69 source records").waitFor();
    await page.getByText("19 research paper summaries").waitFor();

    const choose = async id => {
      const record = data.scenarios.find(entry => entry.record.scenario_id === id).record;
      await page.locator("#clinical-diagnosis").selectOption(record.confirmed_diagnosis);
      await page.locator("#clinical-scenario").selectOption(id);
      await page.locator("#confirmed").check();
    };
    const match = async text => {
      await page.getByRole("button", {name: "Match reference scenarios"}).click();
      await page.locator("#match-status").filter({hasText: text}).waitFor();
    };
    await choose("P04");
    await page.locator("#case-age").fill("12");
    await page.locator("#case-population").selectOption("pediatric");
    await page.locator("#case-systemic_therapy").selectOption("yes");
    await match("Insufficient information");
    assert.equal(await page.locator("#match-result article").count(), 0);
    await page.locator("#case-braf").selectOption("BRAF fusion or rearrangement");
    await match("Specialist review required");
    await page.locator("#case-braf").selectOption("V600E");
    await match("Reference scenario matched");
    await page.locator("#match-result").getByText("Conditions, limitations and evidence").click();
    assert.equal(await page.locator('#match-result a[href^="https://www.fda.gov/"]').count(), 1);

    await choose("N10");
    await page.locator("#case-pituitary_evaluation").selectOption("completed");
    await page.locator("#case-visual_assessment").selectOption("not_applicable");
    await match("Insufficient information");
    await page.locator("#case-hormone_subtype").selectOption("nonfunctioning");
    await match("No routine systemic medicine");
    assert.deepEqual(errors, []);
    console.log("Verified the imported catalog, evidence links, and fictional context outcomes in Chrome.");
  } finally {
    await browser.close();
  }
}

verify().catch(error => { console.error(error); process.exitCode = 1; });
