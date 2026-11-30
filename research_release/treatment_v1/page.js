"use strict";

const page = "/treatment-options";
const statusText = document.querySelector("#case-status");
const choice = document.querySelector("#case-choice");
const confirmation = document.querySelector("#confirmation");
const button = document.querySelector("#run-case");
const details = document.querySelector("#case-details");
const facts = document.querySelector("#case-facts");
const outcome = document.querySelector("#outcome");
const form = document.querySelector("#case-form");
const profiles = new Map();
let revision = 0;

const states = {
  OPTIONS_FOR_CLINICIAN_REVIEW: "Options for clinician review",
  INSUFFICIENT_CLINICAL_INFORMATION: "Insufficient clinical information",
  NO_SUPPORTED_TUMOR_DIRECTED_MEDICATION: "No supported tumor-directed medication",
  UNSUPPORTED_DIAGNOSIS: "Unsupported diagnosis",
  CLINICAL_REVIEW_REQUIRED: "Clinical review required",
};

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function readable(value) {
  return value.replaceAll("_", " ");
}

function showFacts(container, fields) {
  container.replaceChildren(...fields.flatMap(({ label, value }) => [
    element("dt", label), element("dd", readable(value)),
  ]));
}

function showList(container, heading, items) {
  if (!items.length) return;
  const list = document.createElement("ul");
  list.append(...items.map(text => element("li", text)));
  container.append(element("h4", heading), list);
}

function optionCard(option) {
  const card = document.createElement("article");
  const evidence = document.createElement("details");
  const findings = document.createElement("dl");
  showFacts(findings, option.required_evidence);
  evidence.append(element("summary", "Matching findings"), findings);
  card.append(element("h3", option.name), element("p", option.role), element("p", option.reason), evidence);
  showList(card, "Limitations and safety considerations", option.limitations);
  const refs = document.createElement("ul");
  for (const source of option.sources) {
    const item = document.createElement("li");
    const link = element("a", source.title);
    link.href = source.url;
    link.rel = "noreferrer";
    item.append(link, document.createTextNode(" · " + source.version + " · " + source.location));
    refs.append(item);
  }
  card.append(refs, element("p", option.id + " · Rule " + option.version +
    " · Qualified clinical review pending. Clinician verification required."));
  return card;
}

choice.addEventListener("change", () => {
  revision += 1;
  const profile = profiles.get(choice.value);
  confirmation.checked = false;
  button.disabled = true;
  outcome.replaceChildren();
  details.hidden = !profile;
  details.open = Boolean(profile);
  statusText.textContent = profile ? "Review the selected case and confirm its independence." :
    "Choose a fictional case to begin.";
  if (profile) {
    showFacts(facts, [
      {label: "Diagnosis", value: profile.diagnosis},
      {label: "Subtype", value: profile.subtype},
      {label: "Diagnostic confirmation", value: profile.confirmation},
      ...profile.facts,
    ]);
  } else {
    facts.replaceChildren();
  }
});

confirmation.addEventListener("change", () => {
  revision += 1;
  button.disabled = !profiles.has(choice.value) || !confirmation.checked;
  outcome.replaceChildren();
  statusText.textContent = confirmation.checked ? "The fictional case is ready to evaluate." :
    "Confirm the case before evaluating it.";
});

form.addEventListener("submit", async event => {
  event.preventDefault();
  const submitted = ++revision;
  button.disabled = true;
  outcome.replaceChildren();
  statusText.textContent = "Evaluating the fictional profile…";
  try {
    const response = await fetch(page, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({case_id: choice.value, independent_confirmation: confirmation.checked}),
    });
    if (!response.ok) throw new Error("Request failed.");
    const result = await response.json();
    if (revision !== submitted) return;
    statusText.textContent = states[result.state];
    outcome.append(element("p", result.reason));
    showList(outcome, "Missing findings", result.missing);
    showList(outcome, "Review flags", result.concerns);
    if (result.state === "OPTIONS_FOR_CLINICIAN_REVIEW" && !result.medicine_option_present) {
      outcome.append(element("p", "This pathway has no routine tumor-directed medicine option."));
    }
    outcome.append(...result.options.map(optionCard));
    if (result.rationale) outcome.append(optionCard(result.rationale));
  } catch {
    if (revision === submitted) statusText.textContent = "The case result is unavailable. Retry from the local page.";
  } finally {
    if (revision === submitted) button.disabled = false;
  }
});

fetch(page + "/cases").then(response => {
  if (!response.ok) throw new Error("Case library unavailable.");
  return response.json();
}).then(({cases}) => {
  for (const profile of cases) {
    profiles.set(profile.id, profile);
    const option = element("option", profile.label);
    option.value = profile.id;
    choice.append(option);
  }
}).catch(() => {
  statusText.textContent = "The fictional case library is unavailable.";
});
