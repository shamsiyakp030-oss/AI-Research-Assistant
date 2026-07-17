"""
pages/07_Settings.py
Simple & Professional Settings Page
"""

from pathlib import Path
import json
import streamlit as st

st.set_page_config(page_title="Settings", page_icon="⚙️", layout="wide")

SETTINGS_FILE = Path("config/settings.json")
SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)

DEFAULTS = {
    "theme": "Light",
    "llm_model": "FLAN-T5",
    "embedding_model": "all-MiniLM-L6-v2",
    "translation": "English",
    "voice": "English",
    "chunk_size": 500,
    "top_k": 5,
    "auto_summary": True,
    "enable_audio": True,
    "enable_translation": True,
}

def load_settings():
    if SETTINGS_FILE.exists():
        try:
            return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return DEFAULTS.copy()

def save_settings(data):
    SETTINGS_FILE.write_text(json.dumps(data, indent=4), encoding="utf-8")

settings = load_settings()

st.title("⚙️ Application Settings")
st.caption("Configure your AI Research Assistant.")

left, right = st.columns(2)

with left:
    st.subheader("AI Configuration")
    settings["llm_model"] = st.selectbox(
        "Language Model",
        ["FLAN-T5", "BART", "PEGASUS"],
        index=["FLAN-T5","BART","PEGASUS"].index(settings["llm_model"])
    )
    settings["embedding_model"] = st.selectbox(
        "Embedding Model",
        ["all-MiniLM-L6-v2", "all-mpnet-base-v2"],
        index=0 if settings["embedding_model"]=="all-MiniLM-L6-v2" else 1
    )
    settings["chunk_size"] = st.slider("Chunk Size",100,2000,settings["chunk_size"],100)
    settings["top_k"] = st.slider("Top K Results",1,20,settings["top_k"])

with right:
    st.subheader("Application")
    settings["theme"] = st.selectbox("Theme",["Light","Dark"],index=0 if settings["theme"]=="Light" else 1)
    settings["translation"] = st.selectbox("Default Translation",["English","Hindi","Malayalam"])
    settings["voice"] = st.selectbox("Voice Language",["English","Hindi","Malayalam"])
    settings["auto_summary"] = st.checkbox("Automatic Summary",value=settings["auto_summary"])
    settings["enable_audio"] = st.checkbox("Enable Text-to-Speech",value=settings["enable_audio"])
    settings["enable_translation"] = st.checkbox("Enable Translation",value=settings["enable_translation"])

st.divider()

c1,c2,c3 = st.columns(3)

with c1:
    if st.button("💾 Save Settings",type="primary",use_container_width=True):
        save_settings(settings)
        st.success("Settings saved successfully.")

with c2:
    if st.button("🔄 Reset Defaults",use_container_width=True):
        save_settings(DEFAULTS)
        st.success("Default settings restored.")
        st.rerun()

with c3:
    st.download_button(
        "⬇ Download Config",
        json.dumps(settings,indent=4),
        file_name="settings.json",
        mime="application/json",
        use_container_width=True,
    )

st.divider()

st.subheader("Current Configuration")
st.json(settings)

st.divider()

n1,n2,n3,n4 = st.columns(4)

with n1:
    if st.button("🏠 Home",use_container_width=True):
        st.switch_page("pages/01_Home.py")
with n2:
    if st.button("📤 Upload",use_container_width=True):
        st.switch_page("pages/02_Upload_Documents.py")
with n3:
    if st.button("💬 Chat",use_container_width=True):
        st.switch_page("pages/03_Research_Chat.py")
with n4:
    if st.button("🧰 Tools",use_container_width=True):
        st.switch_page("pages/04_Research_Tools.py")
