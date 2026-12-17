"""
app.py - Streamlit interface for the Virtual Consultant copilot.

Run with:  streamlit run app.py
"""

import os

import streamlit as st

from workflow import (
    AVAILABLE_MODELS,
    BRIEF_LABELS,
    DEFAULT_MODEL,
    STEPS,
    WorkflowError,
    build_docx,
    build_markdown,
    load_table,
    make_client,
    run_step,
    summarize_dataframe,
)

st.set_page_config(page_title="Virtual Consultant Copilot", page_icon="📊", layout="wide")


# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------


def init_state() -> None:
    defaults = {
        "brief": None,  # dict once saved
        "outputs": {},  # step key -> approved text
        "status": {},  # step key -> "approved" | "skipped"
        "data_summary": "",
        "data_name": "",
        "df": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def default_api_key() -> str:
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY", "")


def reset_project() -> None:
    for key in list(st.session_state.keys()):
        if key not in ("api_key", "model"):
            del st.session_state[key]


init_state()


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------

with st.sidebar:
    st.title("📊 Consultant Copilot")
    st.text_input("Groq API key", type="password", value=default_api_key(), key="api_key")
    st.selectbox(
        "Model",
        AVAILABLE_MODELS,
        index=AVAILABLE_MODELS.index(DEFAULT_MODEL),
        key="model",
        help="The 70B model gives better reasoning. The 8B model is faster and has looser rate limits.",
    )

    st.divider()
    st.subheader("Progress")
    for i, step in enumerate(STEPS, start=1):
        state = st.session_state.status.get(step.key)
        icon = "✅" if state == "approved" else "⏭️" if state == "skipped" else "⬜"
        st.write(f"{icon} {i}. {step.title}")

    st.divider()
    st.caption(
        "Everything the app produces is a draft. Review it, and verify anything marked "
        "[TO VERIFY] before it reaches a client. Do not paste confidential client data "
        "unless you are permitted to send it to a third-party API."
    )
    st.button("Start a new project", on_click=reset_project)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def generate(step, feedback=None, previous=None) -> None:
    api_key = st.session_state.get("api_key", "")
    if not api_key:
        st.error("Add your Groq API key in the sidebar first.")
        return
    try:
        client = make_client(api_key)
        with st.spinner(f"Working on: {step.title}..."):
            text = run_step(
                client=client,
                step=step,
                brief=st.session_state.brief,
                outputs=st.session_state.outputs,
                data_summary=st.session_state.data_summary,
                model=st.session_state.get("model", DEFAULT_MODEL),
                feedback=feedback,
                previous_draft=previous,
            )
    except WorkflowError as exc:
        st.error(str(exc))
        return
    st.session_state[f"pending_{step.key}"] = text
    st.rerun()


def reopen(index: int) -> None:
    """Reopen a step and discard everything after it (those outputs may now be stale)."""
    for step in STEPS[index:]:
        st.session_state.status.pop(step.key, None)
        st.session_state.outputs.pop(step.key, None)
        st.session_state.pop(f"edit_{step.key}", None)
        st.session_state.pop(f"pending_{step.key}", None)


# --------------------------------------------------------------------------
# Main page
# --------------------------------------------------------------------------

st.title("Virtual Consultant Copilot")
st.caption(
    "A step-by-step consulting workflow. The AI drafts each stage, you review and approve it, "
    "and approved work feeds the next stage."
)

# ---- Client brief ----------------------------------------------------------

if st.session_state.brief is None:
    st.header("Step 0: Client brief")
    st.write(
        "Enter what you know from the first client conversation. The more specific you are, "
        "the less generic the output will be."
    )
    with st.form("brief_form"):
        fields = {}
        left, right = st.columns(2)
        with left:
            fields["client_name"] = st.text_input("Client name *")
            fields["industry"] = st.text_input("Industry")
            fields["company_size"] = st.text_input("Company size (revenue / employees)")
            fields["location"] = st.text_input("Location / markets")
        with right:
            fields["stakeholders"] = st.text_area("Key stakeholders (names and roles)", height=150)
            fields["constraints"] = st.text_area("Constraints (time, budget, politics, data)", height=150)
        fields["situation"] = st.text_area("Situation as described by the client *", height=120)
        fields["stated_problem"] = st.text_area("Problem as stated by the client *", height=100)
        fields["goals"] = st.text_area("What the client wants to achieve", height=100)
        fields["extra"] = st.text_area("Other context", height=80)

        submitted = st.form_submit_button("Save brief and start", type="primary")

    if submitted:
        if not (fields["client_name"].strip() and fields["situation"].strip() and fields["stated_problem"].strip()):
            st.error("Client name, situation and stated problem are required.")
        else:
            st.session_state.brief = fields
            st.rerun()
    st.stop()

with st.expander("Client brief", expanded=False):
    for key, label in BRIEF_LABELS:
        value = (st.session_state.brief.get(key) or "").strip()
        if value:
            st.markdown(f"**{label}:** {value}")
    if st.button("Edit brief"):
        st.session_state.brief = None
        st.rerun()

# ---- Steps -----------------------------------------------------------------

current_index = next(
    (i for i, s in enumerate(STEPS) if s.key not in st.session_state.status), None
)

for i, step in enumerate(STEPS):
    state = st.session_state.status.get(step.key)

    # Completed steps: collapsed, read-only
    if state:
        label = f"{'✅' if state == 'approved' else '⏭️'} Step {i + 1}: {step.title}"
        with st.expander(label):
            if state == "approved":
                st.markdown(st.session_state.outputs.get(step.key, ""))
            else:
                st.caption("Skipped.")
            st.button(
                "Reopen this step (discards later steps)",
                key=f"reopen_{step.key}",
                on_click=reopen,
                args=(i,),
            )
        continue

    # Future steps: just listed
    if i != current_index:
        st.caption(f"⬜ Step {i + 1}: {step.title}")
        continue

    # Current step
    st.divider()
    st.header(f"Step {i + 1}: {step.title}")
    st.caption(step.purpose)

    edit_key = f"edit_{step.key}"
    pending_key = f"pending_{step.key}"
    if pending_key in st.session_state:
        st.session_state[edit_key] = st.session_state.pop(pending_key)

    # Data upload for the analysis step
    if step.uses_data:
        uploaded = st.file_uploader("Upload client data (.csv or .xlsx)", type=["csv", "xlsx", "xls"])
        if uploaded is not None and uploaded.name != st.session_state.data_name:
            try:
                df = load_table(uploaded.name, uploaded.getvalue())
                st.session_state.df = df
                st.session_state.data_summary = summarize_dataframe(df)
                st.session_state.data_name = uploaded.name
            except WorkflowError as exc:
                st.error(str(exc))
        if st.session_state.df is not None:
            st.caption(f"Loaded **{st.session_state.data_name}**. Statistics are calculated in code, not by the AI.")
            st.dataframe(st.session_state.df.head(20), use_container_width=True)

    has_draft = edit_key in st.session_state
    can_generate = not (step.uses_data and st.session_state.df is None)

    col_a, col_b, _ = st.columns([1, 1, 3])
    with col_a:
        if st.button(
            "Regenerate draft" if has_draft else "Generate draft",
            type="primary" if not has_draft else "secondary",
            disabled=not can_generate,
            key=f"gen_{step.key}",
        ):
            generate(step)
    with col_b:
        if step.optional and not has_draft:
            if st.button("Skip this step", key=f"skip_{step.key}"):
                st.session_state.status[step.key] = "skipped"
                st.rerun()
    if step.uses_data and not can_generate:
        st.info("Upload a dataset to run this step, or skip it.")

    if has_draft:
        st.text_area(
            "Draft (editable, your edits are what carry forward)",
            key=edit_key,
            height=480,
        )

        feedback = st.text_input(
            "Ask for changes (e.g. 'focus more on pricing', 'make the timeline 8 weeks')",
            key=f"fb_{step.key}",
        )
        col_c, col_d, _ = st.columns([1, 1, 3])
        with col_c:
            if st.button("Revise with feedback", key=f"rev_{step.key}"):
                if feedback.strip():
                    generate(step, feedback=feedback.strip(), previous=st.session_state[edit_key])
                else:
                    st.warning("Type your feedback first.")
        with col_d:
            if st.button("Approve and continue", type="primary", key=f"app_{step.key}"):
                st.session_state.outputs[step.key] = st.session_state[edit_key]
                st.session_state.status[step.key] = "approved"
                st.rerun()

# ---- Export ----------------------------------------------------------------

if st.session_state.outputs:
    st.divider()
    st.header("Export")
    if current_index is None:
        st.success("All steps complete. Review the full document before sharing.")
    else:
        st.caption("Partial export of the steps approved so far.")

    col1, col2, _ = st.columns([1, 1, 3])
    client_slug = (st.session_state.brief.get("client_name") or "client").strip().replace(" ", "_")
    with col1:
        st.download_button(
            "Download Word (.docx)",
            data=build_docx(st.session_state.brief, st.session_state.outputs),
            file_name=f"{client_slug}_engagement.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    with col2:
        st.download_button(
            "Download Markdown (.md)",
            data=build_markdown(st.session_state.brief, st.session_state.outputs),
            file_name=f"{client_slug}_engagement.md",
            mime="text/markdown",
        )
