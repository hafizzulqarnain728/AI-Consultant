"""
workflow.py - the consulting workflow engine.

Each step of an engagement is defined as a Step (a prompt plus the earlier
steps it depends on). The app runs the steps in order, and the human
consultant reviews and approves each output before it feeds the next step.
"""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass, field

import pandas as pd
from groq import APIError, Groq, RateLimitError

DEFAULT_MODEL = "openai/gpt-oss-120b"
AVAILABLE_MODELS = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "llama-3.1-8b-instant"]

# Keep each request small enough for Groq's free-tier tokens-per-minute limit.
MAX_DATA_SUMMARY_CHARS = 3000
MAX_CONTEXT_CHARS = 3500  # per earlier step passed forward as context
MAX_OUTPUT_TOKENS = 2000


class WorkflowError(Exception):
    """Raised when a step cannot be completed (API or data problems)."""


# --------------------------------------------------------------------------
# Consultant persona and rules shared by every step
# --------------------------------------------------------------------------

SYSTEM_BASE = """You are a senior management consultant with 15+ years at a \
global strategy firm, working as a copilot to a human consultant. Your drafts \
will be reviewed and edited by that consultant before anything reaches a client.

Rules you always follow:
- Answer first. Lead with the conclusion, then support it (pyramid principle).
- Structure thinking to be MECE (mutually exclusive, collectively exhaustive).
- NEVER invent statistics, benchmarks, company facts, market sizes or quotes. \
If a number is not in the inputs, write [TO VERIFY] or label it clearly as an \
[ASSUMPTION].
- Keep three things distinct: facts given by the client, assumptions, and \
hypotheses still to be tested.
- Be specific to this client and situation. Avoid generic textbook advice.
- Use markdown: short headings, tight bullets, tables where they help.
- Be concise. Consultants are busy and every line must earn its place."""


# --------------------------------------------------------------------------
# Step definitions
# --------------------------------------------------------------------------


@dataclass
class Step:
    key: str
    title: str
    purpose: str  # shown to the user
    instruction: str  # given to the model
    inputs: list[str] = field(default_factory=list)  # earlier step keys used as context
    uses_data: bool = False  # uses the uploaded dataset summary
    optional: bool = False  # can be skipped


STEPS: list[Step] = [
    Step(
        key="problem_definition",
        title="Problem Definition",
        purpose="Turn the client's stated symptom into a sharp, answerable core question.",
        instruction="""Produce:
1. **Core question**: one sentence, specific, measurable, time-bound where possible.
2. **Situation - Complication - Question (SCQ)**: 2-3 lines each.
3. **Symptom vs. likely root causes**: what the client says is wrong versus what may really be driving it.
4. **Definition of success**: the metrics and targets that would show the problem is solved \
(use [TO VERIFY] where the client has not given numbers).
5. **Key unknowns**: the 5 most important things we do not yet know.
6. **Questions for the first client conversation**: 6-8 sharp questions.""",
    ),
    Step(
        key="scope",
        title="Engagement Scope",
        purpose="A written scope that protects both sides from scope creep.",
        inputs=["problem_definition"],
        instruction="""Draft a scope document with these sections:
1. **Objective**
2. **Key deliverables** (concrete, with format)
3. **In scope / Out of scope** (be explicit about exclusions)
4. **Approach and phases** with a timeline that respects the client's stated timeline
5. **Team and client roles** (sponsor, day-to-day counterpart, data owners)
6. **Data and access needed**
7. **Assumptions and dependencies**
8. **Risks to delivery** and how to mitigate each
9. **Stakeholders who could block implementation**
Do not state fees unless the client brief gives a budget; if it does, reference it only as the client's stated budget.""",
    ),
    Step(
        key="issue_tree",
        title="Issue Tree and Hypotheses",
        purpose="Break the question into MECE branches and state an initial answer to test.",
        inputs=["problem_definition", "scope"],
        instruction="""Produce:
1. **Initial hypothesis**: the answer you currently believe, in one or two sentences.
2. **Issue tree**: an indented markdown outline, 3-5 top-level branches that are MECE, \
each broken into 2-4 sub-questions.
3. **Hypothesis table** with columns: Branch | Hypothesis | Evidence that would confirm | \
Evidence that would refute | Data source | Priority (High/Med/Low).
4. **Where we could be wrong**: the 3 assumptions that, if false, would change the answer.""",
    ),
    Step(
        key="research_plan",
        title="Research and Analysis Plan",
        purpose="Decide what evidence to collect: interviews, data requests, external research.",
        inputs=["issue_tree"],
        instruction="""Produce:
1. **Data request list** for the client (table: Data item | Why needed | Likely owner | Priority).
2. **Interview plan**: who to interview (by role), and 5-7 questions tailored to each group.
3. **Analyses to run**, each linked to a hypothesis, with the exact method (e.g. cohort analysis, \
margin waterfall, funnel conversion).
4. **External research to do**: what benchmarks or market facts are needed and which type of source \
would be credible. You cannot browse, so do NOT supply benchmark numbers; list what to look up.
5. **Week-by-week work plan**.""",
    ),
    Step(
        key="data_analysis",
        title="Data Analysis",
        purpose="Interpret the statistics computed from the client's uploaded dataset.",
        inputs=["issue_tree", "research_plan"],
        uses_data=True,
        optional=True,
        instruction="""You are given summary statistics that were computed in code from the client's dataset. \
Interpret ONLY those statistics. Do not compute or guess any new numbers.
Produce:
1. **Headline findings** (3-5, each stating what the data shows and the "so what").
2. **Hypothesis check**: for each hypothesis in the issue tree that this data can speak to, say \
supported / contradicted / inconclusive, and why.
3. **Data quality concerns**: missing values, odd distributions, suspicious columns.
4. **Further analyses to run** (be specific about columns and methods) before conclusions are firm.
If the data cannot address the hypotheses, say so plainly.""",
    ),
    Step(
        key="synthesis",
        title="Synthesis and Recommendations",
        purpose="An answer-first recommendation backed by an evidence pyramid.",
        inputs=["problem_definition", "issue_tree", "research_plan", "data_analysis"],
        uses_data=False,
        instruction="""Produce:
1. **The answer**: 2-3 sentences stating what the client should do.
2. **Supporting arguments**: 3-4 key arguments, each with the evidence behind it. \
Mark any evidence that is only an assumption or hypothesis as such.
3. **Recommendations table**: Recommendation | Owner | Cost / effort (Low-Med-High unless the \
inputs give numbers) | Expected impact | Key risk | Confidence (High/Med/Low).
4. **Risks and trade-offs** of the recommended path, plus the main alternative considered and why it ranks lower.
5. **What still needs verifying** before this goes to the client.""",
    ),
    Step(
        key="roadmap",
        title="Implementation Roadmap",
        purpose="Quick wins, milestones, KPIs and governance so the plan can actually be executed.",
        inputs=["scope", "synthesis"],
        instruction="""Produce:
1. **Roadmap** in three horizons: Quick wins (0-30 days), Build (30-90 days), Scale (90+ days). \
Each item has an owner role and a dependency.
2. **KPI dashboard**: KPI | Definition | Baseline ([TO VERIFY] if unknown) | Target | Review frequency.
3. **Governance**: who reviews what and how often; the escalation path.
4. **Change management**: likely resistance, who is affected, and how to bring them along.
5. **Capability handover**: what the client team must learn so they do not depend on us.""",
    ),
    Step(
        key="exec_memo",
        title="Executive Memo",
        purpose="A one-page, decision-oriented memo for the client sponsor.",
        inputs=["problem_definition", "synthesis", "roadmap"],
        instruction="""Write a client-ready executive memo of at most 450 words:
- Opening: the recommendation and the decision needed, in 2-3 sentences.
- Why (3 bullets, evidence-led).
- What it takes (investment, timeline, owners) - only numbers present in the inputs; otherwise [TO VERIFY].
- Risks and how we manage them.
- Next steps with dates or time frames.
Tone: confident, plain, no jargon. Anything unverified must stay flagged [TO VERIFY].""",
    ),
]


# --------------------------------------------------------------------------
# Prompt building
# --------------------------------------------------------------------------

BRIEF_LABELS = [
    ("client_name", "Client"),
    ("industry", "Industry"),
    ("company_size", "Company size"),
    ("location", "Location / markets"),
    ("situation", "Situation as described by the client"),
    ("stated_problem", "Problem as stated by the client"),
    ("goals", "Client goals"),
    ("constraints", "Constraints (time, budget, politics, data)"),
    ("stakeholders", "Key stakeholders"),
    ("extra", "Other context"),
]


def format_brief(brief: dict) -> str:
    lines = []
    for key, label in BRIEF_LABELS:
        value = (brief.get(key) or "").strip()
        if value:
            lines.append(f"- {label}: {value}")
    return "\n".join(lines)


def get_step(key: str) -> Step:
    for step in STEPS:
        if step.key == key:
            return step
    raise KeyError(key)


def build_messages(
    step: Step,
    brief: dict,
    outputs: dict[str, str],
    data_summary: str = "",
    feedback: str | None = None,
    previous_draft: str | None = None,
) -> list[dict]:
    system = f"{SYSTEM_BASE}\n\nCURRENT TASK: {step.title}\n{step.instruction}"

    parts = ["# CLIENT BRIEF (provided by the consultant)\n" + format_brief(brief)]

    for dep in step.inputs:
        text = (outputs.get(dep) or "").strip()
        if text:
            if len(text) > MAX_CONTEXT_CHARS:
                text = text[:MAX_CONTEXT_CHARS] + "\n...[truncated]"
            parts.append(f"# APPROVED OUTPUT: {get_step(dep).title}\n{text}")

    if step.uses_data:
        if data_summary:
            parts.append(f"# COMPUTED DATA SUMMARY (calculated in code)\n{data_summary}")
        else:
            parts.append("# COMPUTED DATA SUMMARY\n(no dataset was provided)")

    if feedback and previous_draft:
        parts.append(
            "# REVISION REQUEST\n"
            "Here is the previous draft followed by the consultant's feedback. "
            "Produce an improved full version that applies the feedback, keeping what already works.\n\n"
            f"## Previous draft\n{previous_draft}\n\n## Feedback\n{feedback}"
        )

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


# --------------------------------------------------------------------------
# LLM call
# --------------------------------------------------------------------------


def make_client(api_key: str) -> Groq:
    if not api_key or not api_key.strip():
        raise WorkflowError("A Groq API key is required.")
    return Groq(api_key=api_key.strip())


def run_step(
    client: Groq,
    step: Step,
    brief: dict,
    outputs: dict[str, str],
    data_summary: str = "",
    model: str = DEFAULT_MODEL,
    feedback: str | None = None,
    previous_draft: str | None = None,
    max_retries: int = 3,
) -> str:
    messages = build_messages(step, brief, outputs, data_summary, feedback, previous_draft)

    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.3,
                max_tokens=MAX_OUTPUT_TOKENS,
            )
            text = (response.choices[0].message.content or "").strip()
            if not text:
                raise WorkflowError("The model returned an empty response. Try again.")
            return text
        except RateLimitError:
            if attempt == max_retries:
                raise WorkflowError(
                    "Groq rate limit reached. Wait a minute and retry, or switch to a smaller model."
                )
            time.sleep(8 * attempt)
        except APIError as exc:
            raise WorkflowError(f"Groq API error: {exc}") from exc

    raise WorkflowError("Could not complete the step.")


# --------------------------------------------------------------------------
# Data handling: numbers come from pandas, the model only interprets them
# --------------------------------------------------------------------------


def load_table(filename: str, raw: bytes) -> pd.DataFrame:
    name = filename.lower()
    try:
        if name.endswith(".csv"):
            return pd.read_csv(io.BytesIO(raw))
        if name.endswith((".xlsx", ".xls")):
            return pd.read_excel(io.BytesIO(raw))
    except Exception as exc:
        raise WorkflowError(f"Could not read the file: {exc}") from exc
    raise WorkflowError("Unsupported file type. Upload a .csv or .xlsx file.")


def summarize_dataframe(df: pd.DataFrame) -> str:
    out: list[str] = []
    out.append(f"Rows: {len(df)}, Columns: {df.shape[1]}")

    dtypes = ", ".join(f"{c} ({t})" for c, t in df.dtypes.astype(str).items())
    out.append(f"Columns and types: {dtypes}")

    missing = df.isna().sum()
    missing = missing[missing > 0]
    if len(missing):
        pct = (missing / len(df) * 100).round(1)
        out.append(
            "Missing values: " + ", ".join(f"{c}: {missing[c]} ({pct[c]}%)" for c in missing.index)
        )
    else:
        out.append("Missing values: none")

    out.append(f"Duplicate rows: {int(df.duplicated().sum())}")

    numeric = df.select_dtypes(include="number")
    if not numeric.empty:
        out.append("Numeric summary:\n" + numeric.describe().round(2).T.to_string())
        if numeric.shape[1] >= 2:
            corr = numeric.corr().round(2)
            pairs = []
            cols = list(corr.columns)
            for i, a in enumerate(cols):
                for b in cols[i + 1 :]:
                    value = corr.loc[a, b]
                    if pd.notna(value):
                        pairs.append((abs(value), a, b, value))
            pairs.sort(reverse=True)
            if pairs:
                out.append(
                    "Strongest correlations: "
                    + "; ".join(f"{a} vs {b}: {v}" for _, a, b, v in pairs[:6])
                )

    categorical = df.select_dtypes(exclude="number")
    for col in list(categorical.columns)[:6]:
        counts = df[col].value_counts(dropna=True).head(6)
        out.append(
            f"Top values in '{col}' ({df[col].nunique()} unique): "
            + ", ".join(f"{k}: {v}" for k, v in counts.items())
        )

    out.append("First 5 rows:\n" + df.head(5).to_string(index=False))

    summary = "\n\n".join(out)
    if len(summary) > MAX_DATA_SUMMARY_CHARS:
        summary = summary[:MAX_DATA_SUMMARY_CHARS] + "\n...[summary truncated]"
    return summary


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def build_markdown(brief: dict, outputs: dict[str, str]) -> str:
    title = brief.get("client_name") or "Client"
    parts = [
        f"# Consulting Engagement: {title}",
        "_Draft prepared with AI assistance. Review everything and verify items marked [TO VERIFY] "
        "before sharing with the client._",
    ]
    for step in STEPS:
        text = (outputs.get(step.key) or "").strip()
        if text:
            parts.append(f"## {step.title}\n\n{text}")
    return "\n\n".join(parts) + "\n"


def _add_runs(paragraph, text: str) -> None:
    for chunk in re.split(r"(\*\*[^*]+\*\*)", text):
        if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
            paragraph.add_run(chunk[2:-2]).bold = True
        elif chunk:
            paragraph.add_run(chunk)


def _flush_table(doc, rows: list[list[str]]) -> None:
    rows = [r for r in rows if not all(re.fullmatch(r":?-{2,}:?", c.strip()) for c in r if c.strip())]
    if not rows:
        return
    width = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=width)
    table.style = "Table Grid"
    for i, row in enumerate(rows):
        for j in range(width):
            cell = table.cell(i, j)
            cell.text = ""
            _add_runs(cell.paragraphs[0], row[j].strip() if j < len(row) else "")
            if i == 0:
                for run in cell.paragraphs[0].runs:
                    run.bold = True
    doc.add_paragraph()


def _add_markdown(doc, text: str) -> None:
    table_rows: list[list[str]] = []
    for raw in text.splitlines():
        line = raw.rstrip()

        if line.strip().startswith("|"):
            table_rows.append(line.strip().strip("|").split("|"))
            continue
        if table_rows:
            _flush_table(doc, table_rows)
            table_rows = []

        if not line.strip():
            continue

        heading = re.match(r"^(#{1,6})\s+(.*)", line)
        bullet = re.match(r"^\s*[-*]\s+(.*)", line)
        numbered = re.match(r"^\s*\d+[.)]\s+(.*)", line)

        if heading:
            level = min(len(heading.group(1)) + 1, 4)
            doc.add_heading(heading.group(2).replace("**", ""), level)
        elif bullet:
            _add_runs(doc.add_paragraph(style="List Bullet"), bullet.group(1))
        elif numbered:
            _add_runs(doc.add_paragraph(style="List Number"), numbered.group(1))
        else:
            _add_runs(doc.add_paragraph(), line.strip())

    if table_rows:
        _flush_table(doc, table_rows)


def build_docx(brief: dict, outputs: dict[str, str]) -> bytes:
    from docx import Document

    doc = Document()
    doc.add_heading(f"Consulting Engagement: {brief.get('client_name') or 'Client'}", 0)
    note = doc.add_paragraph()
    note.add_run(
        "Draft prepared with AI assistance. Review everything and verify items marked "
        "[TO VERIFY] before sharing with the client."
    ).italic = True

    for step in STEPS:
        text = (outputs.get(step.key) or "").strip()
        if text:
            doc.add_heading(step.title, 1)
            _add_markdown(doc, text)

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
