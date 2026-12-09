"""The Streamlit page: ask a question, see the answer and how it was built.

    python src/api.py                 # first, in one terminal
    streamlit run src/app.py          # then, in another

The page only talks to the API (src/api.py); it holds no pipeline of its
own. It shows the answer with clickable citations, or "I don't know" with the
reasons, then the sub-questions, the checked claims, the reasoning graph and
every chunk the answering model was given.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

from ui import ApiError, ask_api, graph_to_dot, link_markers  # noqa: E402

st.set_page_config(page_title="GraphMind RAG", layout="wide")
st.title("GraphMind RAG")
st.caption("Answers about LiteLLM from the official docs only, with citations. "
           "If the docs don't cover a question, it says \"I don't know\" and why.")

with st.form("ask"):
    question = st.text_input("Question", placeholder="How do I set num_retries on the router?")
    split = st.checkbox("Split the question into sub-questions", value=True)
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    with st.spinner("Searching the docs and checking the answer…"):
        try:
            st.session_state["result"] = ask_api(question.strip(), split)
        except ApiError as e:
            st.session_state.pop("result", None)
            st.error(str(e))

result = st.session_state.get("result")
if result:
    if result["status"] == "answered":
        st.subheader("Answer")
        st.markdown(link_markers(result["answer"], result["citations"]))
        st.markdown("**Sources**")
        for c in result["citations"]:
            st.markdown(f"[{c['n']}] [{c['title']}]({c['url']})")
    else:
        st.subheader("I don't know")
        st.warning(result["answer"])
        st.markdown("**Why**")
        for reason in result["reasons"]:
            st.markdown(f"- {reason}")

    if result["sub_questions"]:
        st.markdown("**Searched as**")
        for q in result["sub_questions"]:
            st.markdown(f"- {q}")
    if result["split_note"]:
        st.info(f"The question was searched as asked: {result['split_note']}.")

    if result["claims"]:
        with st.expander(f"Checked claims ({len(result['claims'])})"):
            st.dataframe([{"claim": c["claim"], "support": c["support"],
                           "checked against": " ".join(f"[{n}]" for n in c["sources"])}
                          for c in result["claims"]], hide_index=True)

    if result["graph"]:
        st.subheader("How the answer was built")
        st.caption("The question, its sub-questions and the chunks each one found. "
                   "Filled chunks reached the answering model; numbers are ranks.")
        st.graphviz_chart(graph_to_dot(result["graph"]))

    if result["chunks"]:
        st.subheader(f"Retrieved chunks ({len(result['chunks'])})")
        for c in result["chunks"]:
            mark = " (cited)" if c["cited"] else ""
            with st.expander(f"[{c['n']}] {' > '.join(c['heading_path'])}{mark}"):
                st.markdown(f"[{c['url']}]({c['url']})")
                st.markdown(c["text"])
