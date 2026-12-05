const assert = require("node:assert/strict");
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || "playwright");

async function verify() {
  const browser = await chromium.launch({executablePath: process.env.CHROME_EXECUTABLE || undefined});
  try {
    const page = await browser.newPage();
    const base = process.env.MRI_APP_URL;
    const pageErrors = [];
    let result;
    page.on("pageerror", error => pageErrors.push(error.message));
    await page.route("**/predict", async route => {
      const response = await route.fetch();
      result = await response.json();
      await route.fulfill({response});
    });
    await page.goto(base);
    const status = await (await page.request.get(base + "/status")).json();
    assert.equal(status.demo_build, "mri-core-demo-v1");
    assert.equal(status.segmentation_overlay_enabled, false);
    assert.equal(status.matches_frozen_checkpoint, true);
    assert.equal(status.matches_frozen_policy, true);

    await page.locator("#image").setInputFiles(process.argv[2]);
    await page.getByRole("button", {name: "Classify slices"}).click();

    const card = page.locator("#file-results article");
    await card.getByText("Predicted class · Pituitary tumor").waitFor();
    assert.deepEqual(pageErrors, []);
    assert.equal(result.abstained, false);
    assert.equal(Object.entries(result.scores).sort((a, b) => b[1] - a[1])[0][0], "pituitary");
    assert.equal(result.area.overlay, undefined);
    assert.equal(await card.getByText("Slice tumor area", {exact: true}).isVisible(), false);
    assert.equal(await card.locator(".outline").isVisible(), false);
    assert.equal(await page.getByRole("link", {name: "Research Treatment-Options Recommender"}).isVisible(), true);
    console.log("The demo shows the accepted tumor class with the segmentation panel hidden.");
  } finally {
    await browser.close();
  }
}

verify().catch(error => { console.error(error); process.exitCode = 1; });
