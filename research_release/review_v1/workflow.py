"""Fictional profile revisions and append-only review decisions."""

from contextlib import closing
from datetime import UTC, datetime
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

from research_release.treatment_v1 import engine


HERE = Path(__file__).resolve().parent
READY = {engine.OPTIONS, engine.NO_MEDICINE}
AUDIT_SEED = "0" * 64


class WorkflowError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(canonical(value).encode()).hexdigest()


class ReviewWorkspace:
    def __init__(self, recommender, audit_path, *, clock=None):
        self.recommender = recommender
        self.config = json.loads((HERE / "workflow.json").read_text(encoding="utf-8"))
        self.versions = {key: self.config[key] for key in
                         ("case_schema_version", "authorization_version", "audit_schema_version")}
        if any(version != 1 for version in self.versions.values()):
            raise RuntimeError("Unsupported review workspace schema.")
        self.context = digest({
            "workflow": self.config,
            "fictional_profiles": recommender.cases,
            "fields": recommender.fields,
            "pathways": list(recommender.pathways.values()),
            "sources": recommender.sources,
            "rule_version": recommender.version,
        })
        self.audit_path = Path(audit_path)
        self.audit_path.parent.mkdir(exist_ok=True, parents=True)
        self.clock = clock or (lambda: datetime.now(UTC))
        with closing(sqlite3.connect(self.audit_path)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS case_events (
                    case_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    payload TEXT NOT NULL,
                    event_sha256 TEXT NOT NULL,
                    PRIMARY KEY(case_id, step)
                )
            """)
            db.execute("CREATE TABLE IF NOT EXISTS workspace (slot INTEGER PRIMARY KEY, context TEXT NOT NULL)")
            db.execute("INSERT OR IGNORE INTO workspace VALUES (1, ?)", (self.context,))
            self.check_context(db)
        for case_id, candidates in self.config["amendments"].items():
            original = self.case(case_id)
            for candidate in candidates:
                updated = self.case(candidate)
                if (original["diagnosis"], original["subtype"]) != (updated["diagnosis"], updated["subtype"]):
                    raise RuntimeError("A fictional amendment must stay in the same diagnosis and subtype.")

    def check_context(self, db):
        if db.execute("SELECT context FROM workspace WHERE slot = 1").fetchone() != (self.context,):
            raise WorkflowError("The audit store belongs to a different workspace version.", 503)

    def case(self, case_id):
        if type(case_id) is not str or case_id not in self.recommender.cases:
            raise WorkflowError("Choose a bundled fictional case.", 404)
        return self.recommender.cases[case_id]

    def actor(self, actor_id):
        if actor_id not in self.config["actors"]:
            raise WorkflowError("A fictional workspace session is required.", 401)
        actor = self.config["actors"][actor_id]
        return {"id": actor_id, **actor, "permissions": self.config["permissions"][actor["role"]]}

    def authorize(self, actor_id, action):
        actor = self.actor(actor_id)
        if action not in actor["permissions"]:
            raise WorkflowError("This fictional role cannot perform that action.", 403)
        return actor

    def history(self, db, case_id):
        self.check_context(db)
        events = []
        previous = AUDIT_SEED
        rows = db.execute(
            "SELECT step, payload, event_sha256 FROM case_events WHERE case_id = ? ORDER BY step", (case_id,))
        for index, (step, payload, stored) in enumerate(rows, 1):
            try:
                event = json.loads(payload)
                valid = (step == index == event["step"] and event["case_id"] == case_id
                         and event["previous_sha256"] == previous and event["context_sha256"] == self.context
                         and digest(event) == stored)
            except (KeyError, ValueError, TypeError):
                valid = False
            if not valid:
                raise WorkflowError("Audit history integrity check failed.", 503)
            events.append({**event, "event_sha256": stored})
            previous = stored
        return events

    def snapshot(self, case_id, events):
        last = events[-1] if events else None
        template = self.case(last["profile_template"] if last else case_id)
        return {
            "schema_version": self.versions["case_schema_version"], "case_id": case_id,
            "revision": last["profile_revision"] if last else 1,
            "template_id": template["id"], "diagnosis": template["diagnosis"],
            "subtype": template["subtype"], "confirmation": template["confirmation"],
            "facts": template["facts"], "provenance": {
                "source": "authored_fictional_scenario", "catalog": "Phase 10 fictional profiles",
                "context_sha256": self.context, "mri_used": False,
            },
        }

    def assessment(self, snapshot, now):
        result = self.recommender.evaluate(snapshot["template_id"], True, as_of=now.date())
        return {"result": result, "assessment_sha256": digest({"profile": snapshot, "result": result})}

    def catalog(self, actor_id):
        return {"actor": self.actor(actor_id), "versions": self.versions, "reasons": self.config["reasons"],
                "cases": [{"id": case["id"], "label": case["label"]} for case in self.recommender.cases.values()]}

    def view(self, actor_id, case_id):
        self.actor(actor_id)
        self.case(case_id)
        with closing(sqlite3.connect(self.audit_path)) as db:
            events = self.history(db, case_id)
        snapshot = self.snapshot(case_id, events)
        groups = {
            name: [{"label": self.recommender.fields[key]["label"], "value": snapshot["facts"][key]}
                   for key in keys if key in snapshot["facts"]]
            for name, keys in self.config["groups"].items()
        }
        last = events[-1] if events else {}
        state = last.get("state", "AWAITING_FICTIONAL_REVIEW")
        assessed = None
        if last.get("action") in {"review", "approve"}:
            assessed = self.assessment(snapshot, self.clock())
            if assessed["assessment_sha256"] != last["assessment_sha256"]:
                result = assessed["result"]
                assessed = {"result": {
                    **result, "state": engine.REVIEW, "options": [], "rationale": None,
                    "reason": "The saved assessment changed or its evidence expired. Option display is withheld.",
                }}
                state = "STALE_REVIEW"
        return {"step": len(events), "state": state, "profile": snapshot, "groups": groups, "history": events,
                "template_label": self.case(snapshot["template_id"])["label"],
                "assessment": assessed, "amendments": [
                    {"id": key, "label": self.case(key)["label"]}
                    for key in self.config["amendments"].get(case_id, []) if key != snapshot["template_id"]
                ]}

    def preview(self, actor_id, case_id, step, confirm):
        self.authorize(actor_id, "assess")
        if confirm is not True:
            raise WorkflowError("Confirm the fictional evidence is independent of MRI before assessing.")
        entry = self.view(actor_id, case_id)
        if type(step) is not int or step != entry["step"] or entry["state"] != "AWAITING_FICTIONAL_REVIEW":
            raise WorkflowError("Reload the case. The current record cannot be assessed.", 409)
        return self.assessment(entry["profile"], self.clock())

    def record(self, actor_id, case_id, step, action, reason, fields):
        actor = self.authorize(actor_id, action)
        self.case(case_id)
        if type(reason) is not str or reason not in self.config["reasons"][action]:
            raise WorkflowError("Choose a reason for this action.")
        expected = {"review": {"confirm", "assessment_sha256"}, "approve": {"assessment_sha256"},
                    "reject": set(), "amend": {"template_id"}}[action]
        if type(fields) is not dict or set(fields) != expected:
            raise WorkflowError("Only the structured fields for this action are accepted.")
        with closing(sqlite3.connect(self.audit_path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            events = self.history(db, case_id)
            if type(step) is not int or step != len(events):
                raise WorkflowError("The fictional record changed. Reload before taking action.", 409)
            snapshot = self.snapshot(case_id, events)
            last = events[-1] if events else {}
            now = self.clock()
            update = self.transition(actor, action, fields, snapshot, last, now)
            event = {
                **self.versions, **update, "case_id": case_id, "step": len(events) + 1,
                "action": action, "actor_id": actor["id"], "role": actor["role"],
                "timestamp_utc": now.astimezone(UTC).isoformat(timespec="microseconds"),
                "reason": reason, "reason_label": self.config["reasons"][action][reason],
                "prior_profile_revision": snapshot["revision"], "prior_profile_sha256": digest(snapshot),
                "rules_version": self.recommender.version, "context_sha256": self.context,
                "previous_sha256": last.get("event_sha256", AUDIT_SEED),
                "scope": "FICTIONAL_REVIEW_ONLY",
            }
            proof = digest(event)
            db.execute("INSERT INTO case_events VALUES (?, ?, ?, ?)", (case_id, event["step"], canonical(event), proof))
        return {**event, "event_sha256": proof}

    def transition(self, actor, action, fields, snapshot, last, now):
        previous = last.get("action")
        update = {"profile_template": snapshot["template_id"], "profile_revision": snapshot["revision"],
                  "profile_sha256": digest(snapshot)}
        if action == "amend":
            template_id = fields["template_id"]
            if (type(template_id) is not str
                    or template_id not in self.config["amendments"].get(snapshot["case_id"], [])
                    or template_id == snapshot["template_id"]):
                raise WorkflowError("Choose an approved fictional evidence update.")
            update.update(state="AWAITING_FICTIONAL_REVIEW", profile_template=template_id,
                          profile_revision=snapshot["revision"] + 1)
            update["profile_sha256"] = digest(self.snapshot(snapshot["case_id"], [update]))
            return update
        if action == "reject":
            if previous in {"reject", "approve"}:
                raise WorkflowError("Amend the closed fictional record before taking another action.", 409)
            return {**update, "state": "FICTIONAL_REVIEW_REJECTED"}
        if action == "review" and (fields["confirm"] is not True or previous not in {None, "amend"}):
            raise WorkflowError("Review requires independent confirmation and an open fictional record.", 409)
        if action == "approve" and (previous != "review" or last["actor_id"] == actor["id"]):
            raise WorkflowError("Approval requires a recorded review by a different fictional role.", 409)

        current = self.assessment(snapshot, now)
        proof = current["assessment_sha256"]
        result = current["result"]
        ready = result["state"] in READY
        if fields["assessment_sha256"] != proof:
            raise WorkflowError("The assessment changed. Reload and review the current evidence.", 409)
        if action == "approve" and (not ready or last["assessment_sha256"] != proof):
            raise WorkflowError("Withheld or stale findings cannot receive fictional approval.", 409)
        state = "FICTIONAL_REVIEW_APPROVED" if action == "approve" else (
            "FICTIONAL_REVIEW_RECORDED" if ready else "FICTIONAL_REVIEW_WITHHELD")
        references = result["options"] or ([result["rationale"]] if result.get("rationale") else [])
        return {**update, "state": state, "assessment_sha256": proof, "engine_state": result["state"],
                "rule_refs": [{"id": item["id"], "version": item["version"]} for item in references],
                "independent_confirmation": True}
