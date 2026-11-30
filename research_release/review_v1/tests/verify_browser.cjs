const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || "playwright");

const output = process.argv[2];
const base = process.env.MRI_APP_URL;
const codes = JSON.parse(process.env.PHASE11_ROLE_CODES);
const caseId = "gbm-missing-mgmt";

(async () => {
  const browser = await chromium.launch({executablePath: process.env.CHROME_EXECUTABLE || undefined});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 1000}});
    page.setDefaultTimeout(45_000);
    const calls = [];
    const errors = [];
    page.on("request", req => calls.push(new URL(req.url()).pathname));
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(base);
    await page.locator("#image").setInputFiles(path.join(output, "examples/synthetic-a.jpg"));
    const predicted = page.waitForResponse(res => new URL(res.url()).pathname === "/predict");
    await page.getByRole("button", {name: "Classify slices", exact: true}).click();
    assert.equal((await predicted).status(), 200);
    assert.equal(calls.filter(name => name.startsWith("/review-workspace") || name.startsWith("/treatment-options")).length, 0);
    const root = page.getByRole("link", {name: "Fictional Clinician Review Workspace"});
    await root.click();
    assert.equal(await page.getByText(/Review decision records completion of a simulation/i).count(), 1);

    const signIn = async actor => {
      await page.locator("#actor").selectOption(actor);
      await page.getByLabel("Current local console code").fill(codes[actor]);
      const pending = page.waitForResponse(res => new URL(res.url()).pathname.endsWith("/login"));
      await page.getByRole("button", {name: "Sign in", exact: true}).click();
      assert.equal((await pending).status(), 200);
      await page.getByRole("button", {name: "Sign out", exact: true}).waitFor();
    };
    const signOut = async () => {
      await page.getByRole("button", {name: "Sign out", exact: true}).click();
      await page.getByRole("heading", {name: "Sign in to a fictional role"}).waitFor();
    };
    const select = async id => {
      await page.getByLabel("Bundled case").selectOption(id);
      await page.getByRole("heading", {name: "Fictional evidence", exact: true}).waitFor();
    };
    const state = async text => page.locator("#state").filter({hasText: text}).waitFor();
    const click = name => page.getByRole("button", {name, exact: true}).click();
    const assess = async () => {
      assert.equal(await page.getByRole("button", {name: "Assess fictional evidence"}).isDisabled(), true);
      await page.getByRole("checkbox", {name: /independent of MRI/}).check();
      await click("Assess fictional evidence");
    };
    const record = async () => {
      const pending = page.waitForResponse(res => new URL(res.url()).pathname.endsWith("/decision"));
      await click("Record fictional review");
      assert.equal((await pending).status(), 200);
    };

    await signIn("demo-observer");
    await select(caseId);
    assert.equal(await page.locator("#actions button").count(), 0);
    const denial = await page.request.post(base + "/review-workspace/decision", {
      headers: {Origin: base},
      data: {case_id: caseId, step: 0, action: "approve", reason: "review_complete", fields: {}},
    });
    assert.equal(denial.status(), 403);
    await signOut();

    await signIn("demo-reviewer");
    await select(caseId);
    await assess();
    await page.getByRole("heading", {name: "Insufficient clinical information"}).waitFor();
    assert.match(await page.locator("#assessment").innerText(), /MGMT promoter/);
    assert.equal(await page.locator("#assessment article").count(), 0);
    await record();
    await state("Fictional review recorded with options withheld");
    await page.screenshot({path: path.join(output, "fictional-withheld.png"), fullPage: true});
    await click("Reject fictional review");
    await state("Fictional review rejected");
    await signOut();

    await signIn("demo-coordinator");
    await select(caseId);
    assert.equal(await page.getByRole("button", {name: "Approve fictional review"}).count(), 0);
    await page.getByLabel("Bundled evidence revision").selectOption("gbm-reference");
    await click("Record fictional amendment");
    await state("Awaiting fictional review");
    assert.match(await page.locator("#profile").innerText(), /Revision 2/);
    assert.match(await page.locator("#profile").innerText(), /Active evidence template\s+Glioblastoma · reference profile/);
    await signOut();

    await signIn("demo-reviewer");
    await select(caseId);
    await assess();
    await page.getByRole("heading", {name: "Radiotherapy with temozolomide"}).waitFor();
    assert.equal(await page.locator("#assessment a").count(), 3);
    await record();
    await state("Fictional review recorded");
    assert.equal(await page.getByRole("button", {name: "Approve fictional review"}).count(), 0);
    await signOut();

    await signIn("demo-supervisor");
    await select(caseId);
    await click("Approve fictional review");
    await state("Fictional review completion approved");
    assert.match(await page.locator("#assessment").innerText(), /Qualified clinical review pending/);
    await page.screenshot({path: path.join(output, "fictional-approved.png"), fullPage: true});
    const res = await page.request.get(base + "/review-workspace/case?case_id=" + caseId);
    assert.equal(res.status(), 200);
    const saved = await res.json();
    assert.deepEqual(saved.history.map(item => item.action), ["review", "reject", "amend", "review", "approve"]);
    assert.equal(saved.profile.revision, 2);
    assert.equal(saved.profile.provenance.mri_used, false);
    const absent = await page.request.post(base + "/review-workspace/prescribe", {headers: {Origin: base}, data: {}});
    assert.equal(absent.status(), 404);
    assert.deepEqual(errors, []);
    fs.writeFileSync(path.join(output, "review-browser.json"), JSON.stringify({
      status: "PASS", no_automatic_mri_review_requests: true, role_boundaries_verified: true,
      withheld_before_amendment: true, prescription_route_status: absent.status(),
      case_id: caseId, revision: saved.profile.revision, state: saved.state, history: saved.history,
      page_errors: errors,
    }, null, 2) + "\n");
    console.log("Chrome verified withheld review, rejection, amendment, second-role approval and audit history.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
