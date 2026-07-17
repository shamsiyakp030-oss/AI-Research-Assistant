# utils/helper.py

import os
try:
    import streamlit as st  # type: ignore
except Exception:
    class _DummySpinner:
        def __init__(self, text=""):
            pass
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc, tb):
            return False

    class _DummySt:
        def title(self, *args, **kwargs):
            pass
        def markdown(self, *args, **kwargs):
            pass
        def success(self, *args, **kwargs):
            pass
        def error(self, *args, **kwargs):
            pass
        def info(self, *args, **kwargs):
            pass
        def spinner(self, text=""):
            return _DummySpinner(text)

    st = _DummySt()
from datetime import datetime


# -------------------------------
# Project Paths
# -------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
EMBEDDINGS_DIR = os.path.join(DATA_DIR, "embeddings")
FAISS_DIR = os.path.join(DATA_DIR, "faiss")

FAISS_INDEX_PATH = os.path.join(FAISS_DIR, "faiss_index.bin")
METADATA_PATH = os.path.join(EMBEDDINGS_DIR, "metadata.csv")


# -------------------------------
# Streamlit UI Helpers
# -------------------------------

def page_title(title):
    st.title(title)
    st.markdown("---")


def success_message(message):
    st.success(message)


def error_message(message):
    st.error(message)


def info_message(message):
    st.info(message)


# -------------------------------
# File Helpers
# -------------------------------

def file_exists(filepath):
    return os.path.exists(filepath)


def check_project_files():
    files = {
        "FAISS Index": FAISS_INDEX_PATH,
        "Metadata": METADATA_PATH
    }

    missing = []

    for name, path in files.items():
        if not os.path.exists(path):
            missing.append(f"{name}: {path}")

    return missing


# -------------------------------
# Text Helper
# -------------------------------

def clean_text(text):
    if text is None:
        return ""

    text = str(text)
    text = text.replace("\n", " ")
    text = text.replace("\t", " ")
    text = " ".join(text.split())

    return text


# -------------------------------
# Time Helper
# -------------------------------

def current_time():
    return datetime.now().strftime("%d-%m-%Y %H:%M:%S")


# -------------------------------
# Spinner
# -------------------------------

def loading_spinner(text="Processing..."):
    return st.spinner(text)