
"""
utils/research_dashboard.py
Intermediate-level analytics helpers for AI Research Assistant.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from collections import Counter
from typing import Any, Mapping, Sequence
import pandas as pd

@dataclass
class DashboardSummary:
    total_papers:int
    total_citations:int
    average_citations:float
    unique_authors:int
    unique_domains:int
    latest_year:int|None
    earliest_year:int|None
    top_keywords:list[str]

    def to_dict(self):
        return asdict(self)

def normalize_dataframe(papers:Sequence[Mapping[str,Any]]|pd.DataFrame)->pd.DataFrame:
    df=pd.DataFrame(papers) if not isinstance(papers,pd.DataFrame) else papers.copy()
    defaults={"title":"","year":None,"citations":0,"authors":"","domain":"Unknown","keywords":""}
    for k,v in defaults.items():
        if k not in df: df[k]=v
    df["citations"]=pd.to_numeric(df["citations"],errors="coerce").fillna(0)
    df["year"]=pd.to_numeric(df["year"],errors="coerce")
    return df

def extract_keywords(df:pd.DataFrame,top_n:int=15)->list[str]:
    words=[]
    for value in df["keywords"]:
        if isinstance(value,list):
            words.extend([str(x).strip().lower() for x in value if str(x).strip()])
        else:
            words.extend([x.strip().lower() for x in str(value).split(",") if x.strip()])
    return [k for k,_ in Counter(words).most_common(top_n)]

def build_dashboard_summary(papers)->DashboardSummary:
    df=normalize_dataframe(papers)
    authors=set()
    for a in df["authors"]:
        for item in str(a).replace(";",",").split(","):
            item=item.strip()
            if item:
                authors.add(item)
    years=df["year"].dropna()
    return DashboardSummary(
        total_papers=len(df),
        total_citations=int(df["citations"].sum()),
        average_citations=round(float(df["citations"].mean()),2) if len(df) else 0,
        unique_authors=len(authors),
        unique_domains=df["domain"].nunique(),
        latest_year=int(years.max()) if not years.empty else None,
        earliest_year=int(years.min()) if not years.empty else None,
        top_keywords=extract_keywords(df)
    )

def dashboard_dataframe(summary:DashboardSummary)->pd.DataFrame:
    d=summary.to_dict().copy()
    d["top_keywords"]=", ".join(d["top_keywords"])
    return pd.DataFrame({"Metric":d.keys(),"Value":d.values()})

def render_dashboard(st,papers):
    summary=build_dashboard_summary(papers)
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Papers",summary.total_papers)
    c2.metric("Citations",summary.total_citations)
    c3.metric("Authors",summary.unique_authors)
    c4.metric("Domains",summary.unique_domains)
    st.dataframe(dashboard_dataframe(summary),use_container_width=True,hide_index=True)

__all__=[
"DashboardSummary",
"normalize_dataframe",
"extract_keywords",
"build_dashboard_summary",
"dashboard_dataframe",
"render_dashboard"
]
