
"""
utils/literature_review_generator.py

Intermediate-level Literature Review Generator
"""

from __future__ import annotations
import re
from collections import Counter
from dataclasses import dataclass, asdict
from typing import List, Dict, Any

try:
    from transformers import pipeline
except Exception:
    pipeline = None

STOPWORDS = {
    "the","a","an","of","to","and","in","for","on","with","is","are","was",
    "were","using","use","used","this","that","these","those","paper",
    "research","study","results","method","approach"
}

@dataclass
class ReviewResult:
    title:str
    summary:str
    objectives:str
    methodology:str
    findings:str
    conclusion:str
    keywords:list
    research_gap:str

    def to_dict(self):
        return asdict(self)

class LiteratureReviewGenerator:

    def __init__(self, model_name="facebook/bart-large-cnn"):
        self.model_name=model_name
        self.model=None
        if pipeline is not None:
            try:
                self.model=pipeline("summarization",model=model_name)
            except Exception:
                self.model=None

    def clean(self,text:str)->str:
        text=re.sub(r"\s+"," ",text)
        return text.strip()

    def summarize(self,text,max_length=180,min_length=60):
        text=self.clean(text)
        if not text:
            return ""
        if self.model:
            try:
                out=self.model(text[:4000],max_length=max_length,min_length=min_length,do_sample=False)
                return out[0]["summary_text"]
            except Exception:
                pass
        s=re.split(r'(?<=[.!?]) +',text)
        return " ".join(s[:5])

    def extract_section(self,text,heading):
        p=rf"{heading}\s*(.*?)(?=\n[A-Z][A-Za-z ]{{2,}}|\Z)"
        m=re.search(p,text,re.I|re.S)
        return self.clean(m.group(1)) if m else ""

    def keywords(self,text,top_n=15):
        words=re.findall(r"\b[a-zA-Z]{3,}\b",text.lower())
        words=[w for w in words if w not in STOPWORDS]
        return [w for w,_ in Counter(words).most_common(top_n)]

    def research_gap(self,text):
        keys=["future work","limitation","limitations","however","challenge"]
        lines=[]
        for k in keys:
            for m in re.finditer(k,text,re.I):
                start=max(0,m.start()-120)
                end=min(len(text),m.end()+200)
                lines.append(self.clean(text[start:end]))
        if not lines:
            return "Explicit research gap not detected."
        return " ".join(lines[:5])

    def analyze(self,title,text):
        return ReviewResult(
            title=title,
            summary=self.summarize(text),
            objectives=self.extract_section(text,"objective|objectives|aim"),
            methodology=self.extract_section(text,"methodology|methods"),
            findings=self.extract_section(text,"results|findings"),
            conclusion=self.extract_section(text,"conclusion"),
            keywords=self.keywords(text),
            research_gap=self.research_gap(text)
        )

    def generate_review(self,papers:List[Dict[str,Any]]):
        results=[]
        all_keywords=[]
        summaries=[]
        for p in papers:
            r=self.analyze(p.get("title","Untitled"),p.get("text",""))
            results.append(r.to_dict())
            all_keywords.extend(r.keywords)
            summaries.append(r.summary)

        common=[k for k,_ in Counter(all_keywords).most_common(20)]

        literature=f"""# Literature Review

## Overview
{' '.join(summaries)}

## Common Keywords
{', '.join(common)}

## Research Trends
Most papers focus on: {', '.join(common[:10])}

## Overall Research Gap
Review limitations and future work sections to identify opportunities.
"""

        return {
            "papers":results,
            "common_keywords":common,
            "literature_review":literature
        }

def generate_literature_review(papers):
    return LiteratureReviewGenerator().generate_review(papers)
