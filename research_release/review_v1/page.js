"use strict";

const prefix = "/review-workspace";
const byId = id => document.getElementById(id);
const picker = byId("case-select");
const notice = byId("notice");
let catalog = null;
let current = null;
let preview = null;
let busy = false;

const states = {
  AWAITING_FICTIONAL_REVIEW: "Awaiting fictional review",
  FICTIONAL_REVIEW_RECORDED: "Fictional review recorded",
  FICTIONAL_REVIEW_WITHHELD: "Fictional review recorded with options withheld",
  FICTIONAL_REVIEW_REJECTED: "Fictional review rejected",
  FICTIONAL_REVIEW_APPROVED: "Fictional review completion approved",
  STALE_REVIEW: "Assessment changed. Review required.",
  OPTIONS_FOR_CLINICIAN_REVIEW: "Conditional options for specialist discussion",
  INSUFFICIENT_CLINICAL_INFORMATION: "Insufficient clinical information",
  NO_SUPPORTED_TUMOR_DIRECTED_MEDICATION: "No supported tumor-directed medication",
  UNSUPPORTED_DIAGNOSIS: "Unsupported diagnosis",
  CLINICAL_REVIEW_REQUIRED: "Clinical review required",
};

function element(tag, text = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function readable(value) {
  return value.replaceAll("_", " ");
}

function fields(rows) {
  const list = element("dl");
  for (const {label, value} of rows) list.append(element("dt", label), element("dd", readable(value)));
  return list;
}

function selectOptions(select, items) {
  for (const [id, text] of items) {
    const option = element("option", text);
    option.value = id;
    select.append(option);
  }
}

async function api(path, body) {
  const response = await fetch(prefix + path, body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body),
  });
  const result = await response.json();
  if (!response.ok) {
    if (response.status === 401 && catalog) setSession(null);
    throw new Error(result.error);
  }
  return result;
}

async function run(action) {
  if (busy) return;
  busy = true;
  picker.disabled = true;
  notice.textContent = "";
  try {
    await action();
  } catch (error) {
    notice.textContent = error.message;
  } finally {
    busy = false;
    picker.disabled = false;
  }
}

function setSession(result) {
  catalog = result;
  current = null;
  preview = null;
  picker.replaceChildren();
  selectOptions(picker, [["", "Choose a fictional case"]]);
  byId("login-panel").hidden = Boolean(result);
  byId("workspace").hidden = !result;
  byId("case-panel").hidden = true;
  if (result) {
    byId("role").textContent = result.actor.label;
    selectOptions(picker, result.cases.map(item => [item.id, item.label]));
  }
}

function details(title, content, open = false) {
  const box = element("details");
  box.open = open;
  box.append(element("summary", title), content);
  return box;
}

function renderProfile() {
  const record = current.profile;
  const summary = fields([
    {label: "Case", value: record.case_id},
    {label: "Diagnosis", value: record.diagnosis},
    {label: "Subtype", value: record.subtype},
    {label: "Confirmation", value: record.confirmation},
    {label: "Active evidence template", value: current.template_label},
    {label: "Origin", value: record.provenance.catalog},
    {label: "Profile version", value: "Schema " + record.schema_version + " · Revision " + record.revision},
  ]);
  const contents = Object.entries(current.groups).filter(([, group]) => group.length)
    .map(([title, group]) => details(title, fields(group)));
  byId("profile").replaceChildren(summary, ...contents);
}

function listOf(items) {
  const list = element("ul");
  list.append(...items.map(item => element("li", item)));
  return list;
}

function optionCard(option) {
  const card = element("article");
  card.append(element("h3", option.name), element("p", option.role), element("p", option.reason));
  card.append(details("Matched evidence", fields(option.required_evidence)));
  card.append(listOf(option.limitations));
  const sources = element("ul");
  for (const source of option.sources) {
    const row = element("li");
    const link = element("a", source.title);
    link.href = source.url;
    link.rel = "noreferrer";
    row.append(link, document.createTextNode(" · " + source.version + " · " + source.location));
    sources.append(row);
  }
  card.append(sources, element("p", option.id + " · Rule " + option.version +
    " · Qualified clinical review pending"));
  return card;
}

function renderAssessment() {
  const assessment = byId("assessment");
  assessment.replaceChildren();
  const data = (preview || current.assessment)?.result;
  if (!data) {
    assessment.append(element("p", "A fictional reviewer must confirm the independent case evidence and assess it."));
    return;
  }
  assessment.append(element("h3", states[data.state]), element("p", data.reason));
  if (data.missing.length) assessment.append(element("h4", "Missing findings"), listOf(data.missing));
  if (data.concerns.length) assessment.append(element("h4", "Safety or conflict flags"), listOf(data.concerns));
  assessment.append(...data.options.map(optionCard));
  if (data.rationale) assessment.append(optionCard(data.rationale));
}

function renderHistory() {
  const panel = byId("history");
  if (!current.history.length) {
    panel.replaceChildren(element("p", "No review actions recorded."));
    return;
  }
  const history = element("ol");
  for (const event of current.history) {
    const item = element("li");
    const title = event.action === "amend" ? "Fictional amendment recorded" : states[event.state];
    item.append(element("strong", title), element("div",
      event.timestamp_utc + " · " + event.actor_id + " · " + event.reason_label +
      " · Revision " + event.profile_revision));
    const hash = element("span", event.event_sha256);
    hash.className = "hash";
    item.append(details("Audit SHA-256", hash));
    history.append(item);
  }
  panel.replaceChildren(history);
}

async function decide(action, reason, payload) {
  await api("/decision", {case_id: current.profile.case_id, step: current.step, action, reason, fields: payload});
  await loadCase();
  notice.textContent = "Fictional review action recorded.";
}

function button(label, call, primary = false) {
  const node = element("button", label);
  node.type = "button";
  if (primary) node.className = "primary";
  node.addEventListener("click", () => run(call));
  return node;
}

function labeledSelect(id, text, options) {
  const label = element("label", text);
  label.htmlFor = id;
  const select = element("select");
  select.id = id;
  selectOptions(select, options);
  const wrapper = element("div");
  wrapper.append(label, select);
  return {wrapper, select};
}

function renderActions() {
  const actions = byId("actions");
  actions.replaceChildren();
  const permissions = catalog.actor.permissions;
  if (permissions.includes("assess") && current.state === "AWAITING_FICTIONAL_REVIEW") {
    const label = element("label", " I confirm the fictional evidence is independent of MRI output.");
    const confirm = element("input");
    confirm.type = "checkbox";
    confirm.id = "independent";
    label.prepend(confirm);
    const inspect = button("Assess fictional evidence", async () => {
      const assessment = await api("/assess", {case_id: current.profile.case_id, step: current.step, confirm: confirm.checked});
      if (confirm.checked) {
        preview = assessment;
        renderAssessment();
        record.disabled = false;
      }
    }, true);
    const record = button("Record fictional review", () => decide("review", "findings_checked", {
      confirm: confirm.checked, assessment_sha256: preview.assessment_sha256,
    }));
    inspect.disabled = true;
    record.disabled = true;
    confirm.addEventListener("change", () => {
      inspect.disabled = !confirm.checked;
      preview = null;
      record.disabled = true;
      renderAssessment();
    });
    actions.append(label, inspect, record);
  }
  if (permissions.includes("approve") && current.state === "FICTIONAL_REVIEW_RECORDED") {
    actions.append(button("Approve fictional review", () => decide("approve", "review_complete", {
      assessment_sha256: current.assessment.assessment_sha256,
    }), true));
  }
  if (permissions.includes("reject") && !["FICTIONAL_REVIEW_REJECTED", "FICTIONAL_REVIEW_APPROVED"].includes(current.state)
      && current.history.at(-1)?.action !== "approve") {
    const {wrapper, select} = labeledSelect("reject-reason", "Reason to reject", Object.entries(catalog.reasons.reject));
    wrapper.append(button("Reject fictional review", () => decide("reject", select.value, {})));
    actions.append(wrapper);
  }
  if (permissions.includes("amend") && current.amendments.length) {
    const {wrapper, select} = labeledSelect("amend-template", "Bundled evidence revision",
      current.amendments.map(item => [item.id, item.label]));
    wrapper.append(button("Record fictional amendment", () => decide("amend", "new_fictional_evidence", {
      template_id: select.value,
    })));
    actions.append(wrapper);
  }
}

async function loadCase() {
  preview = null;
  byId("case-panel").hidden = true;
  current = null;
  if (!picker.value) return;
  current = await api("/case?case_id=" + encodeURIComponent(picker.value));
  byId("state").textContent = states[current.state];
  renderProfile();
  renderAssessment();
  renderActions();
  renderHistory();
  byId("case-panel").hidden = false;
}

byId("login").addEventListener("submit", event => {
  event.preventDefault();
  run(async () => {
    const code = byId("code");
    const body = {actor_id: byId("actor").value, code: code.value};
    code.value = "";
    setSession(await api("/login", body));
  });
});
byId("logout").addEventListener("click", () => run(async () => {
  await api("/logout", {});
  setSession(null);
}));
picker.addEventListener("change", () => run(loadCase));
api("/catalog").then(setSession).catch(() => {});
