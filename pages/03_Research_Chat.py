
"""
pages/03_Research_Chat.py
Simple professional Research Chat page.
"""

from __future__ import annotations
import streamlit as st

st.set_page_config(page_title="Research Chat", page_icon="💬", layout="wide")

try:
    from utils.rag import ask_rag
except Exception:
    ask_rag = None

try:
    from utils.translator import translate_text_only
except Exception:
    translate_text_only = None

try:
    from utils.voice import text_to_speech
except Exception:
    text_to_speech = None

if "messages" not in st.session_state:
    st.session_state.messages=[]

st.title("💬 Research Chat")
st.caption("Ask questions about your uploaded research documents.")

with st.sidebar:
    st.subheader("Options")
    target_lang=st.selectbox("Translate Answer",["None","English","Hindi","Malayalam"])
    enable_audio=st.checkbox("Generate Audio",False)
    if st.button("🗑 Clear Chat"):
        st.session_state.messages=[]
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question=st.chat_input("Ask a research question...")

if question:
    st.session_state.messages.append({"role":"user","content":question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            if ask_rag:
                try:
                    answer=ask_rag(question)
                    if isinstance(answer,dict):
                        response=answer.get("answer") or answer.get("response") or str(answer)
                    else:
                        response=str(answer)
                except Exception as e:
                    response=f"RAG Error:\n\n{e}"
            else:
                response=("RAG module not available.\n\n"
                          "Upload documents and configure utils/rag.py.")

        if target_lang!="None" and translate_text_only:
            try:
                code={"English":"en","Hindi":"hi","Malayalam":"ml"}[target_lang]
                response=translate_text_only(response,target_language=code)
            except Exception:
                pass

        st.markdown(response)

        if enable_audio and text_to_speech:
            try:
                audio=text_to_speech(response)
                with open(audio,"rb") as f:
                    data=f.read()
                st.audio(data)
                st.download_button(
                    "Download Audio",
                    data=data,
                    file_name="answer.mp3",
                    mime="audio/mpeg"
                )
            except Exception as e:
                st.warning(f"Audio unavailable: {e}")

    st.session_state.messages.append(
        {"role":"assistant","content":response}
    )

st.divider()

c1,c2,c3=st.columns(3)

with c1:
    if st.button("📤 Upload Documents",use_container_width=True):
        st.switch_page("pages/02_Upload_Documents.py")

with c2:
    if st.button("🧰 Research Tools",use_container_width=True):
        st.switch_page("pages/04_Research_Tools.py")

with c3:
    if st.button("📊 Analytics",use_container_width=True):
        st.switch_page("pages/05_Analytics_Dashboard.py")
