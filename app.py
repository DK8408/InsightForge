# -*- coding: utf-8 -*-
"""
Created on Fri May 29 11:23:27 2026

@author: dak
"""

# ------------------------------------------------------------
# Capstone Project SimpliLearn Purdue University 
# Course Advanced Generative AI
# David Knecht May/June 2026 
# ------------------------------------------------------------

import streamlit as st

st.set_page_config(
    page_title="InsightForge",
    page_icon="📊",
    layout="wide"
)

# Import Dashboard functions
from dashboard.streamlit_sales_dashboard import render_dashboard

# Import your RAG functions
from rag.Build_FAISS_Index_RAG2 import build_faiss_index, load_faiss_index


# Import agent worfklow
from agents.agents import workflow

st.title("📊 InsightForge Sales Dashboard")
st.caption("InsightForge is your interactive BI dashboard and assistant.")
st.write("Explore the interactive dashboard using filters and ask InsightForge questions.")


# ------------------------------------------------------------
# RAG loading / rebuilding logic
# ------------------------------------------------------------

st.sidebar.title("Knowledge Base")

knowledge_base_updated = st.sidebar.radio(
    "Was the Knowledge Base updated?",
    options=["No, load existing Knowledge Base", "Yes, rebuild Knowledge Base"],
    index=0
)

if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None

if st.sidebar.button("Initialize Knowledge Base"):
    if knowledge_base_updated == "Yes, rebuild Knowledge Base":
        with st.spinner("Rebuilding Knowledge Base. This may take some time..."):
            st.session_state.faiss_index = build_faiss_index()
        st.sidebar.success("Knowledge Base rebuilt and loaded.")

    else:
        with st.spinner("Loading existing Konwledge Base..."):
            st.session_state.faiss_index = load_faiss_index()
        st.sidebar.success("Existing Knowledge Base loaded.")


# ------------------------------------------------------------
# Main App
# ------------------------------------------------------------

if st.session_state.faiss_index is None:
    st.warning(
        "Please initialize the knowledge base from the sidebar before using the BI assistant."
    )
else:
    render_dashboard(workflow)
