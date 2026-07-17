
"""
pages/05_Analytics_Dashboard.py
Simple professional analytics dashboard.
"""
from __future__ import annotations
import streamlit as st
import pandas as pd

st.set_page_config(page_title="Analytics Dashboard",page_icon="📊",layout="wide")

try:
    from utils.research_dashboard import build_dashboard_summary
except Exception:
    build_dashboard_summary=None

try:
    from utils.visualization import (
        plot_publication_years,
        plot_keyword_frequency,
        plot_citation_distribution,
    )
except Exception:
    plot_publication_years=None
    plot_keyword_frequency=None
    plot_citation_distribution=None

st.title("📊 Research Analytics Dashboard")
st.caption("Visualize and analyze your uploaded research collection.")

uploaded=st.session_state.get("papers",[])

if not uploaded:
    st.info("No research metadata found in session. Upload documents or load paper metadata.")
    uploaded=[]

if build_dashboard_summary:
    try:
        s=build_dashboard_summary(uploaded)
        c1,c2,c3,c4=st.columns(4)
        c1.metric("Papers",s.total_papers)
        c2.metric("Citations",s.total_citations)
        c3.metric("Authors",s.unique_authors)
        c4.metric("Domains",s.unique_domains)
        c5,c6,c7=st.columns(3)
        c5.metric("Avg Citations",s.average_citations)
        c6.metric("Earliest",s.earliest_year or "-")
        c7.metric("Latest",s.latest_year or "-")
        st.subheader("Top Keywords")
        if s.top_keywords:
            st.write(", ".join(s.top_keywords))
    except Exception as e:
        st.warning(f"Dashboard summary unavailable: {e}")

st.divider()
st.subheader("Research Metadata")

df=pd.DataFrame(uploaded) if uploaded else pd.DataFrame(
    columns=["title","authors","year","citations","domain","keywords"]
)
st.dataframe(df,use_container_width=True,hide_index=True)

st.divider()
st.subheader("Visualizations")

tab1,tab2,tab3=st.tabs(["Publication Years","Keyword Analysis","Citation Analysis"])

with tab1:
    if plot_publication_years and not df.empty:
        try:
            fig=plot_publication_years(df)
            st.plotly_chart(fig,use_container_width=True)
        except Exception as e:
            st.warning(e)
    else:
        st.info("Publication chart unavailable.")

with tab2:
    if plot_keyword_frequency and not df.empty:
        try:
            fig=plot_keyword_frequency(df)
            st.plotly_chart(fig,use_container_width=True)
        except Exception as e:
            st.warning(e)
    else:
        st.info("Keyword chart unavailable.")

with tab3:
    if plot_citation_distribution and not df.empty:
        try:
            fig=plot_citation_distribution(df)
            st.plotly_chart(fig,use_container_width=True)
        except Exception as e:
            st.warning(e)
    else:
        st.info("Citation chart unavailable.")

st.divider()
csv=df.to_csv(index=False).encode("utf-8")
st.download_button("⬇ Download Metadata CSV",csv,"research_metadata.csv","text/csv")

c1,c2,c3=st.columns(3)
with c1:
    if st.button("🏠 Home",use_container_width=True):
        st.switch_page("pages/01_Home.py")
with c2:
    if st.button("💬 Research Chat",use_container_width=True):
        st.switch_page("pages/03_Research_Chat.py")
with c3:
    if st.button("🧰 Research Tools",use_container_width=True):
        st.switch_page("pages/04_Research_Tools.py")
