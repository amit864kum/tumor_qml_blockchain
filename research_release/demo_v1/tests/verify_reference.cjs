const assert = require("node:assert/strict");
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || "playwright");

async function verify() {
  const [image] = process.argv.slice(2);
  const browser = await chromium.launch({executablePath: process.env.CHROME_EXECUTABLE || undefined});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    const base = process.env.MRI_APP_URL;
    await page.goto(base);
    await page.getByRole("link", {name: "Tumor catalog and treatment reference"}).waitFor();
    await page.locator("#image").setInputFiles(image);
    await page.getByRole("button", {name: "Classify slices"}).click();
    await page.getByRole("link", {name: "Read about this MRI label"}).click();
    await page.locator("#mri-context").waitFor();
    assert.match(await page.locator("#mri-context").textContent(), /MRI model label: No tumor/);
    if (process.env.MISSING_REFERENCE === "1") {
      await page.getByText(/Reference files needed/).waitFor();
      assert.equal(await page.locator("#reference-content").isVisible(), false);
    } else {
      await page.locator("#reference-content").waitFor();
      assert.equal(await page.locator("#clinical-diagnosis").inputValue(), "");
      await page.locator("#search").fill("synthetic agent");
      await page.getByText("1 of 5 reference scenarios").waitFor();
      await page.locator("#search").clear();
      await page.locator("#clinical-diagnosis").selectOption("Synthetic pediatric diagnosis");
      await page.locator("#clinical-scenario").selectOption("SYN-COMBINATION");
      await page.locator("#confirmed").check();
      await page.getByRole("button", {name: "Match reference scenarios"}).click();
      await page.locator("#match-status").filter({hasText: "Insufficient information"}).waitFor();
      await page.locator("#case-age").fill("6");
      await page.locator("#case-braf").selectOption("V600E");
      await page.locator("#case-setting").selectOption("recurrent");
      await page.locator("#case-prior_treatment").selectOption("positive");
      await page.getByRole("button", {name: "Match reference scenarios"}).click();
      await page.locator("#match-status").filter({hasText: "Reference scenario matched"}).waitFor();
      const result = page.locator("#match-result");
      assert.equal(await result.locator("article").count(), 1);
      await result.getByText("Conditions, limitations and evidence").click();
      assert.match(await result.textContent(), /Fixture phase one — A \+ B/);
      assert.equal(await result.locator('a[href="https://example.org/paper"]').count(), 1);
      await page.locator("#clinical-scenario").selectOption("SYN-TRIAL");
      assert.equal(await page.locator("#confirmed").isChecked(), false);
      assert.equal(await page.locator("#case-fields input, #case-fields select").count(), 0);
      await page.getByText("Research-only scenarios").click();
      assert.equal(await page.locator("#research-records article").count(), 1);
      assert.equal(await page.locator("#supportive-records article").count(), 1);
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}

verify().catch(error => { console.error(error); process.exitCode = 1; });
