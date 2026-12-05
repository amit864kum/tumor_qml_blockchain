const byId = id => document.getElementById(id);
const label = key => key.replaceAll("_", " ").replace(/^./, letter => letter.toUpperCase());
const node = (tag, text = "") => {
  const element = document.createElement(tag);
  element.textContent = text;
  return element;
};
const option = (value, text = value) => {
  const element = node("option", text);
  element.value = value;
  return element;
};

function definitions(entries) {
  const list = node("dl");
  for (const [name, value] of entries) list.append(node("dt", name), node("dd", String(value)));
  return list;
}

function citations(items, heading) {
  const section = node("div");
  if (!items.length) return section;
  const list = node("ul");
  for (const item of items) {
    const row = node("li");
    const link = node("a", `${item.title} (${item.id})`);
    link.href = item.url;
    link.rel = "noopener noreferrer";
    link.target = "_blank";
    row.append(link);
    list.append(row);
  }
  section.append(node("strong", heading), list);
  return section;
}

function recordCard(entry, rule, supportive = false) {
  const row = entry.record;
  const article = node("article");
  const details = node("details");
  const omit = new Set(["source_titles", "source_urls", "research_paper_urls", "source_ids", "research_paper_ids"]);
  const summaryFields = ["age_group", "clinical_setting", "primary_treatment", "medicine_options", "medicine_role"];
  if (supportive) {
    article.append(definitions(Object.entries(row).filter(([key, value]) => value && !omit.has(key))
      .map(([key, value]) => [label(key), value])));
  } else {
    article.append(node("h3", row.confirmed_diagnosis), node("p", `${row.tumor_family} · ${row.scenario_id}`),
      definitions(summaryFields.map(key => [label(key), row[key]])));
    details.append(node("summary", "Conditions, limitations and evidence"),
      definitions(Object.entries(row).filter(([key, value]) => value && !omit.has(key) &&
        !summaryFields.includes(key) && !["scenario_id", "confirmed_diagnosis", "tumor_family"].includes(key))
        .map(([key, value]) => [label(key), value])));
    if (rule) {
      details.append(definitions([["Rule review", label(rule.review_status)], ["Rule review date", rule.reviewed_on]]));
      if (["disabled", "research_only"].includes(rule.mode)) details.append(node("p", "Requires specialist review."));
      if (rule.review_note) details.append(node("p", rule.review_note));
      for (const regimen of rule.regimens || []) {
        const phases = node("ol");
        for (const phase of regimen.phases) phases.append(node("li", `${phase.name} — ${phase.components.join(" + ")}`));
        details.append(node("h4", `${label(regimen.relation)} — ${regimen.name}`), phases);
      }
    } else details.append(node("p", "Requires specialist review. No matching rule is configured."));
    article.append(details);
  }
  (supportive ? article : details).append(citations(entry.sources, "Sources"), citations(entry.papers, "Research papers"));
  return article;
}

async function load() {
  const response = await fetch("/tumor-reference/catalog");
  if (!response.ok) throw Error("The reference catalog could not be loaded.");
  const data = await response.json();
  byId("mri-scope").replaceWith(definitions(Object.entries(data.mri_classes).map(([key, value]) => [label(key), value])));
  const mriLabel = new URLSearchParams(location.search).get("mri_label");
  if (Object.hasOwn(data.mri_classes, mriLabel)) {
    const advisory = byId("mri-context");
    advisory.textContent = `MRI model label: ${label(mriLabel)}. ${data.mri_classes[mriLabel]}`;
    advisory.hidden = false;
  }
  if (data.missing_files.length || data.validation_error) {
    byId("reference-status").textContent = data.missing_files.length
      ? `Reference files needed: ${data.missing_files.join(", ")}.`
      : `Reference import failed. ${data.validation_error}`;
    return;
  }
  if (data.rules_error) byId("reference-status").textContent = `Matching rules disabled. ${data.rules_error}`;
  const rows = data.scenarios;
  const entries = new Map(rows.map(entry => [entry.record.scenario_id, entry]));
  const getRule = key => Object.hasOwn(data.rules, key) ? data.rules[key] : undefined;
  const valuesFor = key => [...new Set(rows.map(entry => entry.record[key]))].sort((a, b) => a.localeCompare(b));
  const diagnosis = byId("clinical-diagnosis");
  const selection = byId("clinical-scenario");
  diagnosis.append(option("", "Select an exact diagnosis"), ...valuesFor("confirmed_diagnosis").map(value => option(value)));
  const filters = Object.fromEntries(data.filters.map(key => {
    const select = node("select");
    select.id = `filter-${key}`;
    select.append(option("", "All"), ...valuesFor(key).map(value => option(value)));
    const caption = node("label", label(key));
    caption.htmlFor = select.id;
    const wrap = node("div");
    wrap.append(caption, select);
    byId("filters").append(wrap);
    return [key, select];
  }));

  const related = (Object.hasOwn(data.mri_families, mriLabel) ? data.mri_families[mriLabel] : [])
    .filter(family => valuesFor("tumor_family").includes(family));
  for (const family of related) {
    const row = node("li");
    const link = node("a", family);
    link.href = "#catalog";
    link.addEventListener("click", () => {
      byId("search").value = "";
      Object.values(filters).forEach(select => { select.value = ""; });
      filters.tumor_family.value = family;
      browse();
    });
    row.append(link);
    byId("mri-families").append(row);
  }
  byId("mri-families").hidden = !related.length;

  function browse() {
    const query = byId("search").value.trim().toLowerCase();
    const visible = rows.filter(({record}) => Object.entries(filters).every(([key, select]) =>
      !select.value || select.value === record[key]) && (!query || Object.values(record).some(value => value.toLowerCase().includes(query))));
    const main = [];
    const research = [];
    for (const entry of visible) {
      const rule = getRule(entry.record.scenario_id);
      (entry.research_only ? research : main).push(recordCard(entry, rule));
    }
    byId("count").textContent = `${visible.length} of ${rows.length} reference scenarios`;
    byId("scenarios").replaceChildren(...main);
    byId("research").hidden = !research.length;
    byId("research-records").replaceChildren(...research);
  }

  let fields = [];
  let revision = 0;
  function clearMatch() {
    revision += 1;
    byId("match-result").replaceChildren();
    byId("match-status").textContent = "";
  }
  function contextFields() {
    clearMatch();
    byId("confirmed").checked = false;
    const rule = getRule(selection.value);
    const active = rule && !entries.get(selection.value).research_only && ["reference", "no_routine_systemic_medicine"].includes(rule.mode);
    const names = active ? rule.required_inputs : [];
    byId("rule-availability").textContent = selection.value && !active
      ? "Requires specialist review. Educational references are available for this diagnosis." : "";
    fields = names.map(name => {
      const field = data.fields[name];
      const input = node(field.type === "age" ? "input" : "select");
      input.id = `case-${name}`;
      const wrapper = node("div");
      const caption = node("label", field.label);
      caption.htmlFor = input.id;
      wrapper.append(caption);
      if (field.type === "age") {
        input.type = "number";
        input.step = "any";
        input.min = "0";
        const unit = node("select");
        unit.setAttribute("aria-label", "Age unit");
        unit.append(option("months", "Months"), option("years", "Years"));
        const pair = node("div");
        pair.className = "age";
        pair.append(input, unit);
        wrapper.append(pair);
        return {name, wrapper, value: () => input.value === "" ? "unknown" : {value: input.value, unit: unit.value}};
      }
      input.append(option("unknown", "Unknown"), ...field.values.map(value => option(value, label(value))));
      wrapper.append(input);
      return {name, wrapper, value: () => input.value};
    });
    byId("case-fields").replaceChildren(...fields.map(field => field.wrapper));
  }

  byId("match-form").addEventListener("submit", async event => {
    event.preventDefault();
    clearMatch();
    const current = revision;
    const facts = Object.fromEntries(fields.map(field => [field.name, field.value()]));
    const context = {confirmed_diagnosis: diagnosis.value, scenario_id: selection.value,
      fictional_confirmed: byId("confirmed").checked, facts};
    try {
      const reply = await fetch("/tumor-reference/match", {method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify(context)});
      const result = await reply.json();
      if (current !== revision) return;
      if (!reply.ok) throw Error(result.error);
      byId("match-status").textContent = `${label(result.state)}. ${result.reason}`;
      const output = byId("match-result");
      output.append(node("h3", "Fictional context supplied"), definitions([
        ["Confirmed diagnosis", result.context.confirmed_diagnosis], ["Selected scenario", result.context.scenario_id],
        ...Object.entries(result.context.facts).map(([key, value]) =>
          [data.fields[key].label, typeof value === "object" ? `${value.value} ${value.unit}` : label(value)]),
      ]));
      for (const [heading, names] of [["Missing", result.missing_fields], ["Conflicting", result.conflicting_fields]]) {
        if (names.length) output.append(node("p", `${heading}: ${names.map(name => data.fields[name]?.label || name).join(", ")}.`));
      }
      for (const [id, detail] of Object.entries(result.possible_scenarios || {})) {
        output.append(node("p", `${id}: ${detail.reason}`));
      }
      for (const match of result.matches) output.append(recordCard(entries.get(match.scenario_id), getRule(match.scenario_id)));
      if (result.reference_ids.length) {
        const link = node("a", "Browse educational references for this diagnosis");
        link.href = "#catalog";
        link.addEventListener("click", () => {
          byId("search").value = "";
          Object.values(filters).forEach(select => { select.value = ""; });
          filters.confirmed_diagnosis.value = context.confirmed_diagnosis;
          browse();
        });
        output.append(link);
      }
    } catch (error) {
      if (current === revision) byId("match-status").textContent = error.message;
    }
  });
  byId("search").addEventListener("input", browse);
  Object.values(filters).forEach(select => select.addEventListener("change", browse));
  function resetScenarios() {
    selection.replaceChildren(option("", "Select a reference scenario"), ...rows
      .filter(({record}) => record.confirmed_diagnosis === diagnosis.value)
      .map(({record}) => option(record.scenario_id, `${record.scenario_id} · ${record.clinical_setting}`)));
    contextFields();
  }
  diagnosis.addEventListener("change", resetScenarios);
  selection.addEventListener("change", contextFields);
  byId("case-fields").addEventListener("input", clearMatch);
  byId("confirmed").addEventListener("change", clearMatch);
  byId("supportive").hidden = !data.supportive.length;
  byId("supportive-records").replaceChildren(...data.supportive.map(entry => recordCard(entry, null, true)));
  byId("source-index").append(citations(data.sources, `${data.sources.length} source records`));
  byId("paper-index").append(node("h3", `${data.papers.length} research paper summaries`));
  for (const paper of data.papers) {
    const item = node("details");
    item.append(node("summary", paper.title), definitions(Object.entries(paper.record)
      .filter(([key, value]) => value && !["title", "url"].includes(key)).map(([key, value]) => [label(key), value])),
    citations([paper], "Paper link"));
    byId("paper-index").append(item);
  }
  byId("reference-content").hidden = false;
  resetScenarios();
  browse();
}

load().catch(error => { byId("reference-status").textContent = error.message; });
