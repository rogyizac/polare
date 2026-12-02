"""Polare app (UI layer).  Run: make app

The UI reads a `Pipeline` (see app/state.py) and asks the agent for exam briefs.
It never reads raw files and never computes a metric of its own.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "app"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

import streamlit as st

import state
import theme
from polare.agent import llm
from views import data_curation, evidence, model_profiles, parameters, reading_room

st.set_page_config(page_title="Polare", page_icon=str(theme.ASSETS / "polare_icon.svg"), layout="wide",
                   initial_sidebar_state="expanded")
st.logo(str(theme.ASSETS / "polare.svg"), size="large")
theme.inject()

page = st.navigation([
    st.Page(reading_room.render, title="Reading room", url_path="reading-room", default=True),
    st.Page(model_profiles.render, title="Model profiles", url_path="model-profiles"),
    st.Page(data_curation.render, title="Data curation", url_path="data-curation"),
    st.Page(parameters.render, title="Parameters", url_path="parameters"),
    st.Page(evidence.render, title="Evidence", url_path="evidence"),
], position="top")
page.run()

with st.sidebar:   # settings shared by every page, below whatever the page put in the sidebar
    theme.heading("Settings")
    if state.vindr_available():   # opt-in: only offered when a local sample folder is configured
        names = list(state.SOURCES)
        st.radio("Data source", names, format_func=state.SOURCES.get, key="data_source",
                 index=names.index(state.default_source()),
                 help="The VinDr-Mammo sample is read from this machine only. It has images and reader "
                      "annotations, no outcomes and no model output.")
    local_sample = state.vindr_mode()
    last = state.world().last_exam_date.date()
    st.date_input("Today", value=last, min_value=state.world().exams.exam_date.min().date(), max_value=last,
                  key="as_of", disabled=local_sample,
                  help="Polare only uses what was on record by this date. Move it back to see how "
                       "much less was known earlier.")
    configured = llm.is_configured()
    st.toggle(f"LLM wording ({llm.provider_name()})", key="use_llm", disabled=not configured or local_sample,
              help="Rewords Polare's messages. Trust levels always come from the rules. "
                   "Set LLM_PROVIDER and its API key in .env; without one the app runs fully offline. "
                   "Always off for the VinDr-Mammo sample, which is rules-only.")
    st.html('<div class="pl-muted">VinDr-Mammo local sample · rules only · nothing leaves this machine</div>'
            if local_sample else '<div class="pl-muted">Synthetic cohort · placeholder models</div>')
