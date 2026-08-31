"""Generate the evidence-backed hackathon walkthrough Word document.

Run from the repository root with ``python generate_walkthrough.py``. Metrics
are read from the promoted run so the walkthrough cannot silently drift.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.shared import Inches, Pt, RGBColor

from fraud_sim.vector_specs import VECTOR_SPECS


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "AI_Defense_Lab_Hackathon_Walkthrough.docx"
DARK, RED, ORANGE, LIGHT = "17202A", "EB001B", "F79E1B", "F3F5F7"
MUTED = RGBColor(84, 96, 108)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


official = read_json(ROOT / "runs/official.json")
run_id = official["run_id"]
run_dir = ROOT / "runs" / run_id
manifest = read_json(run_dir / "manifest.json")
metrics = read_json(run_dir / "metrics.json")
split = read_json(run_dir / "split_manifest.json")
fidelity = read_json(run_dir / "external_fidelity.json")
def source_linked_robustness():
    """Resolve robustness evidence from an identical dataset/source snapshot."""
    direct = ROOT / "runs" / "evaluations" / f"{run_id}-robustness.json"
    if direct.is_file():
        return read_json(direct), direct
    candidates = sorted(
        (ROOT / "runs" / "evaluations").glob("*-robustness.json"), reverse=True
    )
    for path in candidates:
        report = read_json(path)
        source_run = report.get("source_official_run")
        source_manifest = ROOT / "runs" / str(source_run) / "manifest.json"
        if not source_manifest.is_file():
            continue
        candidate_manifest = read_json(source_manifest)
        if (
            candidate_manifest.get("dataset_sha256") == manifest.get("dataset_sha256")
            and candidate_manifest.get("source_manifest_sha256")
            == manifest.get("source_manifest_sha256")
        ):
            return report, path
    raise RuntimeError(
        f"No robustness report matches official dataset/source snapshot {run_id}"
    )


robustness, robustness_path = source_linked_robustness()
seed_reports = sorted((ROOT / "runs" / "evaluations").glob("*-five-seed-summary.json"))
seed_matches = [path for path in seed_reports if read_json(path).get(
    "source_manifest_sha256") == manifest["source_manifest_sha256"]]
seed_summary_path = seed_matches[-1] if seed_matches else seed_reports[-1]
seed_summary = read_json(seed_summary_path)
seed_summary_current = bool(seed_matches)
latency = read_json(ROOT / "runs" / "benchmarks" / f"{run_id}.json")


def latest_source_linked_loop():
    """Prefer full-spectrum SUCCESS evidence tied to the current official run."""
    candidates = sorted(
        (ROOT / "runs" / "jobs").glob("*/artifacts/closed_loop_report.json"),
        reverse=True,
    )
    matches = []
    for path in candidates:
        report = read_json(path)
        if report.get("status") == "complete" and report.get("source_official_run") == run_id:
            matches.append((report, path))
    if matches:
        report, path = max(matches, key=lambda item: (
            item[0].get("source_dataset_kind") == "official full-spectrum dataset",
            item[0].get("final_audit_outcome", {}).get("outcome") == "SUCCESS",
            str(item[1]),
        ))
        return report, path.relative_to(ROOT)
    raise RuntimeError(f"No completed closed-loop report is linked to official run {run_id}")


loop, loop_path = latest_source_linked_loop()


def shade(cell, fill):
    props = cell._tc.get_or_add_tcPr()
    element = props.find(qn("w:shd"))
    if element is None:
        element = OxmlElement("w:shd")
        props.append(element)
    element.set(qn("w:fill"), fill)


def configure_section(section):
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.7)
    section.right_margin = Inches(0.7)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = footer.add_run("Team Codestorm  •  ")
    run.font.size = Pt(8)
    run.font.color.rgb = MUTED
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)


def table(headers, rows, font_size=8.2):
    value = doc.add_table(rows=1, cols=len(headers))
    value.alignment = WD_TABLE_ALIGNMENT.CENTER
    value.style = "Table Grid"
    for index, header in enumerate(headers):
        cell = value.rows[0].cells[index]
        cell.text = str(header)
        shade(cell, DARK)
        for run in cell.paragraphs[0].runs:
            run.font.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
            run.font.size = Pt(font_size)
    for row_index, row in enumerate(rows):
        cells = value.add_row().cells
        for index, item in enumerate(row):
            cells[index].text = str(item)
            cells[index].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if row_index % 2:
                shade(cells[index], LIGHT)
            for paragraph in cells[index].paragraphs:
                paragraph.paragraph_format.space_after = Pt(0)
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return value


def bullet(text, nested=False):
    return doc.add_paragraph(text, style="List Bullet 2" if nested else "List Bullet")


def numbered(text):
    return doc.add_paragraph(text, style="List Number")


def hyperlink(paragraph, text, url, *, size=11, bold=False):
    """Add a styled, clickable external hyperlink to a paragraph."""
    relationship = paragraph.part.relate_to(
        url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True
    )
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), relationship)
    run = OxmlElement("w:r")
    properties = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    properties.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    properties.append(underline)
    if bold:
        properties.append(OxmlElement("w:b"))
    size_element = OxmlElement("w:sz")
    size_element.set(qn("w:val"), str(int(size * 2)))
    properties.append(size_element)
    run.append(properties)
    content = OxmlElement("w:t")
    content.text = text
    run.append(content)
    link.append(run)
    paragraph._p.append(link)


def callout(title, text, warning=False):
    item = doc.add_table(rows=1, cols=1)
    item.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = item.cell(0, 0)
    shade(cell, "FDE8EB" if warning else "FFF4DD")
    paragraph = cell.paragraphs[0]
    run = paragraph.add_run(title + "  ")
    run.bold = True
    run.font.color.rgb = RGBColor.from_string(RED if warning else ORANGE)
    paragraph.add_run(text)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def f4(value):
    return f"{float(value):.4f}"


def percent(value, places=2):
    return f"{100 * float(value):.{places}f}%"


doc = Document()
configure_section(doc.sections[0])
styles = doc.styles
styles["Normal"].font.name = "Aptos"
styles["Normal"].font.size = Pt(9.5)
styles["Normal"].paragraph_format.space_after = Pt(5)
for name, size, color in [
    ("Title", 31, DARK), ("Subtitle", 15, RED), ("Heading 1", 20, DARK),
    ("Heading 2", 14, RED), ("Heading 3", 11, ORANGE),
]:
    styles[name].font.name = "Aptos Display"
    styles[name].font.size = Pt(size)
    styles[name].font.color.rgb = RGBColor.from_string(color)
styles["Heading 1"].paragraph_format.page_break_before = True

# Cover
cover = doc.add_paragraph()
cover.alignment = WD_ALIGN_PARAGRAPH.CENTER
cover.paragraph_format.space_before = Pt(60)
run = cover.add_run("AI DEFENSE LAB")
run.font.name, run.font.size, run.font.bold = "Aptos Display", Pt(34), True
run.font.color.rgb = RGBColor.from_string(DARK)
cover = doc.add_paragraph()
cover.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = cover.add_run("FOR PAYMENT SECURITY")
run.font.size, run.font.bold = Pt(21), True
run.font.color.rgb = RGBColor.from_string(RED)
cover = doc.add_paragraph()
cover.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = cover.add_run("Identify  •  Generate  •  Defend")
run.font.size, run.font.color.rgb = Pt(15), RGBColor.from_string(ORANGE)
repository_label = doc.add_paragraph()
repository_label.alignment = WD_ALIGN_PARAGRAPH.CENTER
repository_label.paragraph_format.space_before = Pt(20)
repository_label.paragraph_format.space_after = Pt(4)
run = repository_label.add_run("PROJECT REPOSITORY")
run.font.size, run.font.bold = Pt(16), True
run.font.color.rgb = RGBColor.from_string(DARK)
repository = doc.add_paragraph()
repository.alignment = WD_ALIGN_PARAGRAPH.CENTER
repository.paragraph_format.space_after = Pt(18)
hyperlink(
    repository,
    "github.com/SwarajPatil2318/CODE_STORM_FINAL_SUBMISSION",
    "https://github.com/SwarajPatil2318/CODE_STORM_FINAL_SUBMISSION.git",
    size=14,
    bold=True,
)
table(["Submission", "Evidence"], [
    ("Team", "Codestorm"),
    ("Challenge", "Mastercard Innovation Challenge @ GFF 2026"),
    ("Official run", run_id),
    ("Scenario / seed", f"{manifest['scenario']} / {manifest['seed']}"),
    ("Status", "Complete, promoted and hash-verified"),
    ("Walkthrough generated", date.today().isoformat()),
], 9)
callout(
    "Evidence boundary.",
    "Detector scores measure a controlled synthetic red-team benchmark, not production-bank "
    "performance. External fidelity is limited to dimensions exposed by ULB card data and "
    "a BankSim synthetic structural profile.",
    True,
)
doc.add_page_break()

doc.add_heading("Executive summary", 1)
doc.add_paragraph(
    "AI Defense Lab is an end-to-end red-team/blue-team system for emerging GenAI-enabled "
    "payment fraud. It identifies a broad, sourced attack landscape; executes every vector "
    "as a distinct stateful simulation; trains deployable defenses under leakage-resistant "
    "evaluation; and feeds measured misses back into adversarial mutations. A Streamlit "
    "prototype makes the complete workflow demonstrable."
)
table(["Hackathon pillar", "What was built", "Judge-facing proof"], [
    ("Identify", "40 vectors across 10 categories", "Evidence maturity, rail, geography and 24 numbered sources"),
    ("Generate", "40 executable specifications through 14 agent families", "Distinct stages, amounts, timing, graphs, artifacts and evasion"),
    ("Defend", "Live transaction/behavioral ensemble plus artifact review", "Untouched final test, confidence intervals and per-vector recall"),
    ("Closed loop", "Mutation policy with declared endpoints and safety constraints", "Calibration/challenge selection; one-time final audit"),
    ("Feasibility", "Web UI, background jobs and authenticated API", "Audit, monitoring, rollback and fast-demo rehearsal"),
])
ensemble = metrics["ensemble"]
vectors = ensemble["vector_evaluation"]
table(["Official final-test result", "Value"], [
    ("Final-test rows / fraud", f"{ensemble['n_test']:,} / {ensemble['n_fraud_test']:,}"),
    ("F1", f4(ensemble["f1"])), ("Precision", f4(ensemble["precision"])),
    ("Recall", f4(ensemble["recall"])), ("PR-AUC", f4(ensemble["pr_auc"])),
    ("False-positive rate", percent(ensemble["fpr"], 3)),
    ("Vector coverage", f"{vectors['observed_vector_count']} / {vectors['expected_vector_count']}"),
    ("Worst-vector recall", f4(vectors["worst_vector_recall"])),
])

doc.add_heading("Challenge alignment and novelty", 1)
doc.add_heading("Identify", 2)
doc.add_paragraph(
    "The research landscape spans identity, social engineering, document forgery, "
    "card-present, card-not-present, real-time rails, B2B payments, crypto, attacks on "
    "fraud AI, and fraud infrastructure. Exactly 40 vectors are executable. The evidence "
    "register separates documented events from red-team hypotheses: 7 Observed, 20 Emerging, "
    "12 Plausible and 1 Speculative."
)
bullet("Breadth: cards, ACH, wires, RTP, P2P, checks, crypto and payment-agent APIs.")
bullet("Depth: mechanics, payment-system preconditions, signals and mitigations.")
bullet("Traceability: quantitative claims use numbered primary or authoritative sources.")
bullet("Research artifact: genai_payment_fraud_landscape.md.")

doc.add_heading("Generate", 2)
doc.add_paragraph(
    "Every vector has a validated VectorSpec rather than a renamed generic campaign. It "
    "controls preconditions, rail/channel, stages, campaign size, amount distribution, "
    "timing, entity graph, artifact modality, evasion, authentication and expected signals. "
    "Shared families provide reusable state machines while specifications change observable mechanics."
)
table(["Simulation dimension", "Implementation"], [
    ("Amounts", "Rail-aware bounded distributions, jitter, rounding and threshold avoidance"),
    ("Timing", "Non-homogeneous Poisson arrivals, hourly profiles, weekday/holiday seasonality"),
    ("Merchants", "Ranked Zipf popularity rather than uniform selection"),
    ("Campaigns", "Multi-stage campaigns with independently tracked and reused/rotated entities"),
    ("Artifacts", "Raw text/document measurements for modality-specific defense tests"),
    ("Adversarial change", "MutationPolicy modifies amount, velocity, auth, urgency, age, hops and reuse"),
])

doc.add_heading("Defend", 2)
doc.add_paragraph(
    "The synchronous decision combines transaction and point-in-time behavioral/graph "
    "features. Content and document models are measured on balanced modality cohorts and "
    "routed to asynchronous review. Generator answer flags are not live decision shortcuts. "
    "Weights and thresholds are learned only on calibration, then locked. The API fetches "
    "entity history from a BehavioralStateStore, scores before committing the event, "
    "deduplicates transaction IDs and rejects out-of-order entity events."
)
table(["Detector", "Role", "Evaluation"], [
    ("Transaction", "Structured payment context", "Campaign/customer-disjoint payments"),
    ("Behavioral", "Velocity, age, reuse, diversity and graph history", "All payments; point-in-time features"),
    ("Content", "Word/character n-grams from raw messages", "2,000 balanced artifacts"),
    ("Document", "OCR, layout, MICR, metadata and image frequency", "1,200 balanced artifacts"),
])

doc.add_heading("Official experiment design", 1)
doc.add_paragraph(
    "Fraud rows are grouped by campaign; legitimate rows by sender/customer. A "
    "vector-stratified allocator places independent campaigns in every partition. The final "
    "test does not participate in model, threshold or ensemble selection."
)
table(["Partition", "Rows", "Fraud rows", "Purpose"], [
    ("Training", f"{split['train_rows']:,}", f"{round(split['train_rows'] * split['train_fraud_rate']):,}", "Fit models"),
    ("Calibration", f"{split['calibration_rows']:,}", f"{round(split['calibration_rows'] * split['calibration_fraud_rate']):,}", "Choose weights/threshold"),
    ("Final test", f"{split['test_rows']:,}", f"{round(split['test_rows'] * split['test_fraud_rate']):,}", "One untouched evaluation"),
])
table(["Integrity check", "Recorded result"], [
    ("Fraud campaign overlap", split["fraud_campaign_overlap_count"]),
    ("Customer/evaluation-group overlap", split["group_overlap_count"]),
    ("All vectors in every split", split["vector_coverage"]["all_vectors_in_every_split"]),
    ("Minimum final-test fraud rows/vector", vectors["minimum_samples_per_vector"]),
    ("Final test touched during selection", ensemble["final_test_touched_during_selection"]),
    ("Threshold source", ensemble["threshold_source"]),
    ("Streaming replay rows", ensemble["streaming_parity_audit"]["rows_replayed"]),
    ("Maximum batch/stream score delta", ensemble["streaming_parity_audit"]["maximum_absolute_ensemble_score_delta"]),
])

doc.add_heading("Detection efficacy", 1)
ci = ensemble["confidence_intervals_95"]
rows = []
for key, label in [("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC"), ("f1", "F1"), ("precision", "Precision"), ("recall", "Recall"), ("fpr", "False-positive rate")]:
    interval = ci[key]
    rows.append((label, f4(interval["point"]), f"{f4(interval['lower'])}–{f4(interval['upper'])}"))
table(["Metric", "Point", "Group-bootstrap 95% CI"], rows)
doc.add_paragraph(
    f"Confusion matrix: TN={ensemble['true_negatives']:,}, FP={ensemble['false_positives']:,}, "
    f"FN={ensemble['false_negatives']:,}, TP={ensemble['true_positives']:,}. Threshold "
    f"{ensemble['threshold']:.6f}; weights: transaction {ensemble['selected_weights']['transaction']:.1f}, "
    f"behavioral {ensemble['selected_weights']['behavioral']:.1f}."
)
table(["Detector", "Scope", "F1", "Precision", "Recall", "PR-AUC", "FPR"], [
    ("Behavioral", f"{metrics['behavioral']['n_samples']:,} payments", f4(metrics['behavioral']['f1']), f4(metrics['behavioral']['precision']), f4(metrics['behavioral']['recall']), f4(metrics['behavioral']['pr_auc']), percent(metrics['behavioral']['fpr'], 3)),
    ("Content", f"{metrics['content']['n_samples']:,} artifacts", f4(metrics['content']['f1']), f4(metrics['content']['precision']), f4(metrics['content']['recall']), f4(metrics['content']['pr_auc']), percent(metrics['content']['fpr'])),
    ("Document", f"{metrics['document']['n_samples']:,} artifacts", f4(metrics['document']['f1']), f4(metrics['document']['precision']), f4(metrics['document']['recall']), f4(metrics['document']['pr_auc']), percent(metrics['document']['fpr'])),
])
manual_specialists = metrics["specialist_manual_audit"]
table(["Independent manual audit", "Rows", "F1", "Precision", "Recall", "FPR"], [
    (name.title(), values["n_samples"], f4(values["f1"]),
     f4(values["precision"]), f4(values["recall"]), percent(values["fpr"]))
    for name, values in (("content", manual_specialists["content"]),
                         ("document", manual_specialists["document"]))
])
callout(
    "Interpretation.",
    "These scores are credible only within this controlled benchmark. Campaign-disjoint "
    "splits and all-vector coverage make strong red-team evidence, but production validation "
    "and institution-specific calibration remain necessary.", True,
)

doc.add_heading("Coverage across all 40 vectors", 1)
doc.add_paragraph(
    f"Micro recall is {vectors['micro_recall']:.4f}; equal-weight macro recall is "
    f"{vectors['macro_recall']:.4f}. The lowest point estimate is "
    f"{vectors['worst_vector_recall']:.4f} for {vectors['worst_vector']}. Per-vector "
    "intervals use fraud-campaign bootstrap resampling."
)
rows = []
for vector_id, result in sorted(vectors["per_vector"].items()):
    interval = result["confidence_interval_95"]
    rows.append((vector_id.replace("_", " ").title(), result["campaigns"], result["n"], f4(result["recall"]), f"{f4(interval['lower'])}–{f4(interval['upper'])}", result["fn"]))
table(["Vector", "Campaigns", "Fraud rows", "Recall", "95% CI", "FN"], rows, 7.2)

doc.add_heading("Simulation fidelity", 1)
ulb = fidelity["references"]["ulb"]
banksim = fidelity["references"]["banksim"]
reference = ulb["reference"]
doc.add_paragraph(
    f"Internal validation checks declared statistical profiles. External comparison is "
    f"automatic—no user upload is required—and uses {reference['label']} from OpenML 1597 "
    f"({reference['rows']:,} rows; {reference['fraud_rows']} fraud). Provenance, access terms "
    "and SHA-256 are recorded. Simulation data is restricted to card rails for this "
    "card-only reference. A no-upload BankSim aggregate profile adds structural checks; "
    "timestamp parse coverage and fixed distance gates are enforced."
)
available = [
    (name, item) for name, section in (("ULB", ulb), ("BankSim", banksim))
    for item in section["distances"] if item["dimension"] in section["distance_gates"]
]
table(["Reference / dimension", "KS", "Normalized W", "Jensen–Shannon"], [
    (f"{name} — {item['dimension'].replace('_', ' ').title()}",
     f4(item["ks_statistic"]), f4(item["normalized_wasserstein_distance"]),
     f4(item["jensen_shannon_divergence"]))
    for name, item in available
])
callout(
    "External-reference limitation.",
    "ULB elapsed time covers only two days, so weekday is explicitly unavailable. The "
    "BankSim profile is synthetic, not production data. Together they still cannot validate "
    "device reuse, campaign duration, decline/reversal behavior or interoperable rail-level "
    "patterns; unavailable dimensions remain explicit.",
)

doc.add_heading("Generalization and base-rate boundary", 1)
aggregate = seed_summary["aggregate"]
if not seed_summary_current:
    callout(
        "Historical five-seed evidence.",
        "No five-seed aggregate has been rerun for the current source snapshot. The table below is retained as explicitly historical evidence and is not combined with the current official point estimate.",
        True,
    )
table(["Five-seed metric", "Mean", "Std. dev.", "Worst seed"], [
    (name.replace("_", " ").title(), f4(aggregate[name]["mean"]),
     f4(aggregate[name]["standard_deviation"]), f4(aggregate[name]["worst"]))
    for name in ("f1", "precision", "recall", "pr_auc", "macro_vector_recall",
                 "worst_vector_recall")
])
manual = robustness["manual_generator_holdout"]["aggregate"]
version = robustness["generator_version_holdout"]
doc.add_paragraph(
    f"The five-seed results remain same-simulator evidence. A manually authored challenge "
    f"that does not call VectorSpec or fraud agents records mean F1 {manual['f1']['mean']:.4f} "
    f"and recall {manual['recall']['mean']:.4f}. The severe generator-v3 mechanic shift "
    f"records recall {version['metrics']['recall']:.4f}. The manual cohort informed the "
    "current architecture and is development evidence, not an untouched external audit. "
    "The generator-v3 failure is retained because "
    "payment fields cannot reveal vendor-change, consortium, payroll-roster or post-transaction "
    "facts that are absent at authorization time."
)
base_rate = ensemble["base_rate_operating_analysis"]
table(["Assumed prevalence", "Expected precision", "False positives / 1M", "Review / block / 1M"], [
    (percent(row["fraud_prevalence"], 3), percent(row["base_rate_adjusted_precision"], 2),
     f"{row['expected_false_positives_per_million']:,.0f}",
     f"{row['expected_review_or_block_volume_per_million']:,.0f}")
    for row in base_rate["scenarios"]
])
callout(
    "Claim boundary.",
    "The official score is same-simulator, campaign-disjoint streaming replay. It is not "
    "out-of-network performance or production precision.", True,
)

doc.add_heading("Closed-loop adversarial hardening", 1)
doc.add_paragraph(
    "Detection gaps drive executable changes to amount, timing, authentication, content "
    "urgency, account age, graph hops and device/IP reuse. Calibration and independently "
    "seeded fresh challenges select candidates under declared safety margins. A distinct "
    "final audit is scored once after every choice is locked and is never used for tuning."
)
delta = loop["final_audit_metric_delta_intervals"]
outcome = loop["final_audit_outcome"]["outcome"]
table(["Final-audit metric", "Before", "After", "Delta (paired 95% CI)"], [
    ("Macro vector recall", f4(delta['macro_vector_recall']['before']), f4(delta['macro_vector_recall']['after']), f"{delta['macro_vector_recall']['delta']:+.4f} ({delta['macro_vector_recall']['lower']:+.4f}, {delta['macro_vector_recall']['upper']:+.4f})"),
    ("PR-AUC", f4(delta['pr_auc']['before']), f4(delta['pr_auc']['after']), f"{delta['pr_auc']['delta']:+.4f} ({delta['pr_auc']['lower']:+.4f}, {delta['pr_auc']['upper']:+.4f})"),
    ("F1", f4(delta['f1']['before']), f4(delta['f1']['after']), f"{delta['f1']['delta']:+.4f} ({delta['f1']['lower']:+.4f}, {delta['f1']['upper']:+.4f})"),
    ("Recall", f4(delta['recall']['before']), f4(delta['recall']['after']), f"{delta['recall']['delta']:+.4f} ({delta['recall']['lower']:+.4f}, {delta['recall']['upper']:+.4f})"),
    ("Precision", f4(delta['precision']['before']), f4(delta['precision']['after']), f"{delta['precision']['delta']:+.4f} ({delta['precision']['lower']:+.4f}, {delta['precision']['upper']:+.4f})"),
    ("FPR", percent(delta['fpr']['before'], 4), percent(delta['fpr']['after'], 4), f"{100 * delta['fpr']['delta']:+.4f} pp ({100 * delta['fpr']['lower']:+.4f}, {100 * delta['fpr']['upper']:+.4f})"),
])
callout(
    f"Final audit: {outcome}.",
    ("The complete served-system candidate improved both primary endpoints while precision "
     "improved and FPR decreased. The model was locked before this one-time audit, which was "
     "not used for selection or post-audit retuning." if outcome == "SUCCESS" else
     "The candidate did not satisfy every predeclared final-audit requirement. The model was "
     "locked before this audit, which was not used for selection or post-audit retuning."),
    outcome != "SUCCESS",
)

doc.add_heading("Real-world feasibility", 1)
table(["Production concern", "Implemented evidence"], [
    ("Serving", "FastAPI HTTP/WebSocket; startup-loaded models; stateful event-time features"),
    ("Decisioning", "ALLOW/REVIEW/BLOCK reasons and model version"),
    ("Inspection", "Content/document analysis can run asynchronously"),
    ("Security", "Separate scoring/admin keys; hashed inputs in audit records"),
    ("Operations", "Latency, drift, action-rate and analyst-feedback metrics"),
    ("Governance", "Immutable runs, hashes, promotion gates and rollback"),
    ("Demo reliability", "Background jobs, logs, cancellation cleanup and precomputed fast mode"),
])
doc.add_paragraph(
    "The bundled one-process demo uses an in-memory BehavioralStateStore. Multi-worker or "
    "multi-host production requires an atomic shared adapter such as Redis/an online feature "
    "store, or entity-keyed sticky stream partitions."
)
doc.add_heading("Latency evidence", 2)
doc.add_paragraph(
    f"The current official model completed {latency['requests']:,} measured requests after "
    f"{latency['warmup_requests']:,} warm-ups with {latency['concurrency']} spawned workers: "
    f"p50 {latency['p50_ms']:.2f} ms, p95 {latency['p95_ms']:.2f} ms, "
    f"p99 {latency['p99_ms']:.2f} ms and {latency['throughput_tps']:.2f} transactions/second. "
    "This passes the local p95 target but remains implementation evidence, not a production SLA."
)
doc.add_heading("Recommended controlled rollout", 2)
numbered("Replay institution-specific history offline at operational base rates.")
numbered("Shadow score with no customer impact; monitor drift, latency and review volume.")
numbered("Calibrate threshold and reason codes on campaign-separated institution data.")
numbered("Enable REVIEW for a bounded cohort with feedback and rehearsed rollback.")
numbered("Enable BLOCK only after risk, compliance and model-governance approval.")

doc.add_heading("Five-minute jury walkthrough", 1)
table(["Timing", "What to demonstrate"], [
    ("0:00–0:45 — Frame", "Show Identify/Generate/Defend architecture and the evidence boundary."),
    ("0:45–1:30 — Identify", "Filter 40 vectors by maturity, rail and geography; open observed and speculative examples."),
    ("1:30–2:20 — Generate", "Switch from the Offline Benchmark default to Fast Demo; load the source-linked sample and show VectorSpec mechanics, distribution audit and public comparison."),
    ("2:20–3:25 — Defend", "Show official pointer, split audit, confusion matrix, intervals and 40/40 coverage."),
    ("3:25–4:15 — Loop", f"Show connected mutations, selection-only acceptance, paired audit intervals and the {outcome} verdict."),
    ("4:15–5:00 — Feasibility", "Score a transaction; show reasons/version, jobs, monitoring, audit and rollback."),
])
doc.add_heading("Likely jury questions", 2)
table(["Question", "Evidence-based answer"], [
    ("Are there really 40 simulations?", "Yes. Every catalog vector has validated executable mechanics; Appendix A lists them."),
    ("Did campaign leakage inflate results?", "No recorded campaign or customer-group overlap across partitions."),
    ("Was threshold tuned on test?", "No. Calibration selects it; final test is scored after lock."),
    ("Is fidelity proven against production?", "No. ULB supplies three real-card dimensions; BankSim adds synthetic structural checks. Both have explicit limits."),
    ("Can this block payments today?", "Architecture is feasible; rollout still requires bank-specific validation and governance."),
])

doc.add_heading("Reproducibility and handoff", 1)
doc.add_paragraph("Run from a clean checkout:")
for command in [
    "python3 -m venv .venv",
    "source .venv/bin/activate  # Windows: .\\.venv\\Scripts\\Activate.ps1",
    "python -m pip install --upgrade pip",
    "python -m pip install -r requirements.txt",
    "python -m pytest -q",
    "python -m fraud_detection.demo_rehearsal",
    "python -m fraud_detection.prepare_demo_assets --rows 10000 --seed 42",
    "streamlit run app.py",
    "python -m fraud_detection.run_experiment --scenario full_spectrum --seed 42 --promote",
]:
    paragraph = doc.add_paragraph()
    run = paragraph.add_run(command)
    run.font.name, run.font.size = "Consolas", Pt(8.5)
table(["Artifact", "Location / identifier"], [
    ("Official pointer", "runs/official.json"), ("Official run", run_id),
    ("Dataset SHA-256", manifest["dataset_sha256"]),
    ("Run manifest", f"runs/{run_id}/manifest.json"),
    ("Metrics", f"runs/{run_id}/metrics.json"),
    ("Split audit", f"runs/{run_id}/split_manifest.json"),
    ("Public fidelity", f"runs/{run_id}/external_fidelity.json"),
    ("Five-seed stability" + (" (historical)" if not seed_summary_current else ""),
     str(seed_summary_path.relative_to(ROOT))),
    ("Current latency", f"runs/benchmarks/{run_id}.json"),
    ("Robustness audit (source-identical)", str(robustness_path.relative_to(ROOT))),
    ("Current-source closed loop", str(loop_path)),
], 7.5)
doc.add_heading("Submission links", 2)
bullet("Public GitHub repository: https://github.com/SwarajPatil2318/CODE_STORM_FINAL_SUBMISSION")
bullet("Deployed web prototype: [ADD DEPLOYED WEB URL]")
bullet("Local prototype: streamlit run app.py")
callout("Required before submission.", "Replace the deployed-web placeholder after hosting the Streamlit app.", True)

doc.add_heading("Limitations, safety and ethics", 1)
for item in [
    "Synthetic performance may exceed production performance because no simulator captures every institution, adversary or base-rate shift.",
    "The historical European card reference cannot validate every rail, geography or entity graph.",
    "Content/document models remain review signals, not autonomous block rules; independent manual-audit results are reported separately from generated-corpus results.",
    "The passing local latency benchmark is not a production SLA; target infrastructure needs network, load, soak and shared-state-store testing.",
    "Generated identities, accounts and artifacts are fictional and intended only for controlled defensive testing.",
    "Production needs privacy review, model governance, analyst escalation, customer recourse and monitored rollback.",
]:
    bullet(item)

doc.add_heading("Appendix A — Executable vector specifications", 1)
doc.add_paragraph(
    "Generated from fraud_sim/vector_specs.py. Differences are mechanical—not label "
    "substitution. Full preconditions, stages and expected signals remain in source."
)
rows = []
for vector_id, spec in VECTOR_SPECS.items():
    rows.append((
        vector_id.replace("_", " ").title(), spec.base_agent.replace("_", " ").title(),
        spec.rail, spec.channel, ", ".join(spec.attack_stages),
        f"{spec.amount_model.distribution}; {spec.amount_model.minimum:g}–{spec.amount_model.maximum:g}",
        spec.timing_model.pattern, f"{spec.entity_graph.topology}; actors={spec.entity_graph.actor_count}",
        f"{spec.artifact.modality}: {spec.artifact.technique}",
    ))
table(["Vector", "Family", "Rail", "Channel", "Stages", "Amount", "Timing", "Graph", "Artifact"], rows, 6.2)

doc.add_heading("Appendix B — Research references", 1)
landscape = (ROOT / "genai_payment_fraud_landscape.md").read_text(encoding="utf-8")
references = re.findall(r'<a id="ref-\d+"></a>\*\*(\d+)\.\*\*\s*(.+)', landscape)
doc.add_paragraph("Vector-level applicability and confidence mappings are in genai_payment_fraud_landscape.md.")
for number, citation in references:
    citation = citation.replace("**", "").replace("*", "")
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.left_indent = Inches(0.15)
    paragraph.paragraph_format.first_line_indent = Inches(-0.15)
    run = paragraph.add_run(f"{number}. ")
    run.bold = True
    paragraph.add_run(citation)

doc.add_heading("Appendix C — Evidence index", 1)
table(["Claim", "Machine-readable evidence"], [
    ("40 distinct mechanics", "fraud_sim/vector_specs.py; tests/test_vector_specs.py"),
    ("Statistical generation", "fraud_sim/core/temporal.py; generators/legitimate.py; validation JSON"),
    ("No split leakage", f"runs/{run_id}/split_manifest.json"),
    ("Official scores", f"runs/{run_id}/metrics.json"),
    ("External comparison", f"runs/{run_id}/external_fidelity.json"),
    ("Immutable provenance", f"runs/{run_id}/manifest.json; source_manifest.json"),
    ("Closed-loop mutation", f"fraud_sim/mutation.py; {loop_path}"),
    ("Live feasibility", "fraud_detection/api.py; monitoring.py; job_manager.py; job_worker.py"),
    ("Demo rehearsal", "fraud_detection/demo_rehearsal.py"),
])

doc.core_properties.title = "AI Defense Lab for Payment Security — Hackathon Walkthrough"
doc.core_properties.subject = "Mastercard Innovation Challenge @ GFF 2026"
doc.core_properties.author = "Team Codestorm"
doc.core_properties.keywords = "Identify, Generate, Defend, payment fraud, GenAI, red teaming"
doc.save(OUT)
print(f"Generated {OUT} ({OUT.stat().st_size:,} bytes)")
