
"""
pages/02_Upload_Documents.py
Simple professional upload page.
"""

from pathlib import Path
import shutil
import streamlit as st

UPLOAD_DIR=Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

try:
    from utils.database import save_document,get_documents
except Exception:
    save_document=None
    get_documents=None

st.set_page_config(page_title="Upload Documents",page_icon="📤",layout="wide")

st.title("📤 Upload Research Documents")
st.caption("Upload research papers and datasets for analysis.")

st.info("Supported: PDF, DOCX, TXT, CSV, XLSX, PPTX")

files=st.file_uploader(
    "Choose one or more files",
    type=["pdf","docx","txt","csv","xlsx","pptx"],
    accept_multiple_files=True,
)

def save_uploaded(upload):
    path=UPLOAD_DIR/upload.name
    with open(path,"wb") as f:
        f.write(upload.getbuffer())
    if save_document:
        try:
            save_document(
                filename=upload.name,
                filepath=str(path),
                filetype=path.suffix.replace(".",""),
                filesize=path.stat().st_size,
            )
        except Exception:
            pass
    return path

if st.button("Save Uploaded Files",type="primary",use_container_width=True):
    if not files:
        st.warning("Please upload at least one document.")
    else:
        progress=st.progress(0)
        for i,file in enumerate(files):
            save_uploaded(file)
            progress.progress((i+1)/len(files))
        st.success(f"{len(files)} document(s) uploaded successfully.")

st.divider()

st.subheader("📁 Uploaded Documents")

documents=[]

if get_documents:
    try:
        documents=get_documents()
    except Exception:
        documents=[]

if documents:
    for item in documents:
        cols=st.columns([4,1,1])
        filename=item.get("filename",item.get("name","Unknown"))
        filetype=item.get("filetype","")
        size=item.get("filesize","")
        cols[0].write(f"**{filename}**")
        cols[1].write(filetype)
        cols[2].write(size)
else:
    local=list(UPLOAD_DIR.glob("*"))
    if local:
        for f in local:
            c1,c2,c3=st.columns([4,1,1])
            c1.write(f"**{f.name}**")
            c2.write(f.suffix.replace(".",""))
            c3.write(f"{round(f.stat().st_size/1024,1)} KB")
    else:
        st.info("No uploaded documents found.")

st.divider()

st.subheader("🚀 Next Steps")

c1,c2=st.columns(2)

with c1:
    if st.button("💬 Go to Research Chat",use_container_width=True):
        st.switch_page("pages/03_Research_Chat.py")

with c2:
    if st.button("🧰 Open Research Tools",use_container_width=True):
        st.switch_page("pages/04_Research_Tools.py")

with st.expander("Tips"):
    st.markdown("""
- Upload multiple papers together.
- Use PDF for best results.
- After uploading, open **Research Chat**.
- Generate summaries, citations and reports from **Research Tools**.
""")
