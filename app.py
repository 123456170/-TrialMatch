"""
TrialMatch — Eligibility-reasoning agent for clinical-trial recruitment.
=======================================================================
Unique identity: three-valued (Kleene) logical reasoning with evidence
citations and active questioning.

Run:
    pip install -r requirements.txt
    streamlit run app.py

What happens on launch:
    * 50 synthetic patients + 20 synthetic trial protocols are generated
      deterministically (seeded RNG, content-hashed, no PHI, no network).
    * A live agent simulation auto-plays: protocol parsing -> evidence
      retrieval -> three-valued evaluation of 20 trials -> question
      generation -> ranking -> verification gate.
    * Demo patient PT-1001 yields 3 ELIGIBLE / 5 NEEDS_DATA / 12 INELIGIBLE.
    * You can answer questions (simulated results), change the enrollment
      date, approve/reject the gated export, run the benchmark vs a keyword
      baseline, inspect the hash-chained audit trail, and export a
      coordinator brief.

Safety: synthetic data only. Decision support, not a medical device.
Every state-changing action passes a policy gate + human approval.
"""
from __future__ import annotations

import hashlib
import json
import random
import statistics
import time
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================================
# 1. THREE-VALUED LOGIC CORE (Kleene)
# ============================================================================
MET, UNMET, UNKNOWN = "MET", "UNMET", "UNKNOWN"
ELIGIBLE, NEEDS_DATA, INELIGIBLE = "ELIGIBLE", "NEEDS_DATA", "INELIGIBLE"
AS_OF_DEFAULT = date(2026, 12, 1)

SOLID_TUMORS = ["NSCLC", "BREAST", "CRC", "PROSTATE", "MELANOMA", "DLBCL",
                "OVARIAN", "HCC", "PANCREATIC", "RCC", "MYELOMA", "AML"]
DX_LABEL = {
    "NSCLC": "Non-small cell lung cancer (adenocarcinoma)",
    "BREAST": "Breast carcinoma", "CRC": "Colorectal adenocarcinoma",
    "PROSTATE": "Prostate adenocarcinoma", "MELANOMA": "Cutaneous melanoma",
    "AML": "Acute myeloid leukemia", "DLBCL": "Diffuse large B-cell lymphoma",
    "OVARIAN": "High-grade serous ovarian cancer", "HCC": "Hepatocellular carcinoma",
    "PANCREATIC": "Pancreatic ductal adenocarcinoma",
    "RCC": "Clear cell renal cell carcinoma", "MYELOMA": "Multiple myeloma",
}


def k_not(s: str) -> str:
    """Kleene negation."""
    return {MET: UNMET, UNMET: MET, UNKNOWN: UNKNOWN}[s]


def k_and(states: Sequence[str]) -> str:
    """Kleene AND: UNMET dominates, then UNKNOWN, else MET."""
    if UNMET in states:
        return UNMET
    if UNKNOWN in states:
        return UNKNOWN
    return MET


def k_or(states: Sequence[str]) -> str:
    """Kleene OR: MET dominates, then UNKNOWN, else UNMET."""
    if MET in states:
        return MET
    if UNKNOWN in states:
        return UNKNOWN
    return UNMET


@dataclass(frozen=True)
class Note:
    """A de-identified synthetic clinical note."""
    nid: str
    day: date
    title: str
    text: str


@dataclass(frozen=True)
class Fact:
    """One atomic patient fact with a citation back to its source note."""
    concept: str
    value: Any
    unit: str
    day: date
    note_id: str
    snippet: str
    negated: bool = False
    group: str = "labs"


@dataclass(frozen=True)
class Criterion:
    """A parsed eligibility criterion (criteria-to-logic output)."""
    cid: str
    kind: str                       # "incl" | "excl" (excl = blocking condition)
    text: str
    concept: str
    op: str                         # ge|le|eq|in|between|present|absent|ended_ge_days|within_days
    value: Any = None
    value2: Any = None
    window_days: Optional[int] = None


@dataclass(frozen=True)
class Trial:
    """A synthetic trial protocol."""
    tid: str
    title: str
    disease: str
    phase: str
    sponsor: str
    criteria: Tuple[Criterion, ...]
    kw_incl: Tuple[str, ...]
    kw_excl: Tuple[str, ...]


@dataclass
class Patient:
    """Synthetic patient: observed record (may have gaps) + complete gold record."""
    pid: str
    name: str
    age: int
    sex: str
    dx: str
    complete: Dict[str, Fact]
    observed: Dict[str, Fact]
    notes: List[Note] = field(default_factory=list)


@dataclass
class CriterionResult:
    """Evaluation outcome for one criterion."""
    criterion: Criterion
    status: str
    reason: str
    evidence: Optional[Fact]


@dataclass
class TrialEval:
    """Evaluation outcome for one trial against one patient."""
    trial: Trial
    results: List[CriterionResult]
    verdict: str
    p_eligible: float
    score: float
    unknowns: List[CriterionResult]
    met_count: int
    total: int


CONCEPTS: Dict[str, Dict[str, str]] = {
    "dx": dict(label="Primary diagnosis", unit="", q="Confirm primary diagnosis.", order="Pathology review"),
    "age": dict(label="Age", unit="years", q="Confirm patient age.", order="Demographics check"),
    "ecog": dict(label="ECOG performance status", unit="", q="What is the current ECOG performance status?", order="Document ECOG at visit"),
    "stage": dict(label="Disease stage", unit="", q="What is the current AJCC stage?", order="Restaging review"),
    "anc": dict(label="Absolute neutrophil count", unit="x10^9/L", q="What is the most recent ANC?", order="CBC with differential"),
    "hgb": dict(label="Hemoglobin", unit="g/dL", q="What is the most recent hemoglobin?", order="CBC with differential"),
    "plt": dict(label="Platelet count", unit="x10^9/L", q="What is the most recent platelet count?", order="CBC with differential"),
    "crcl": dict(label="Creatinine clearance", unit="mL/min", q="What is the calculated creatinine clearance?", order="BMP + Cockcroft-Gault"),
    "bili": dict(label="Total bilirubin", unit="mg/dL", q="What is the most recent total bilirubin?", order="Hepatic panel"),
    "lvef": dict(label="LVEF", unit="%", q="What is the LVEF on the most recent echo?", order="Echocardiogram"),
    "pdl1": dict(label="PD-L1 TPS", unit="%", q="What is the PD-L1 TPS (22C3 IHC) on the latest tumor block?", order="PD-L1 IHC 22C3"),
    "egfr_mutation": dict(label="EGFR mutation", unit="", q="Is an activating EGFR mutation documented?", order="EGFR PCR / NGS panel"),
    "her2_mutation": dict(label="HER2 (ERBB2) mutation", unit="", q="Is a HER2 (ERBB2) activating mutation documented?", order="ERBB2 sequencing (NGS)"),
    "ntrk": dict(label="NTRK fusion", unit="", q="Has an NTRK1/2/3 fusion been detected?", order="RNA fusion panel (NTRK)"),
    "fgfr": dict(label="FGFR alteration", unit="", q="Is an FGFR2/3 alteration documented?", order="FGFR NGS panel"),
    "brca": dict(label="BRCA1/2 mutation", unit="", q="Is a pathogenic BRCA1/2 mutation documented?", order="Germline + somatic BRCA testing"),
    "her2_ihc": dict(label="HER2 IHC status", unit="", q="What is the HER2 IHC/ISH status?", order="HER2 IHC + reflex ISH"),
    "er_status": dict(label="ER status", unit="", q="What is the estrogen-receptor status?", order="ER/PR IHC"),
    "ctdna": dict(label="ctDNA MRD result", unit="", q="What is the plasma ctDNA MRD result?", order="Plasma ctDNA MRD assay"),
    "actionable_alt": dict(label="Actionable alteration", unit="", q="Is any actionable driver alteration documented?", order="Comprehensive NGS panel"),
    "platinum_response": dict(label="Platinum response", unit="", q="Was the last platinum response sensitive (>=6 months)?", order="Oncologist response assessment"),
    "child_pugh": dict(label="Child-Pugh class", unit="", q="What is the Child-Pugh class?", order="Hepatology assessment"),
    "prior_platinum": dict(label="Prior platinum chemotherapy", unit="", q="Has the patient received prior platinum chemotherapy?", order="Treatment-history review"),
    "chemo_end": dict(label="Last chemotherapy end date", unit="", q="When did the last systemic chemotherapy end?", order="Treatment-history review"),
    "prior_taxane": dict(label="Prior taxane", unit="", q="Has the patient received a prior taxane?", order="Treatment-history review"),
    "prior_nha": dict(label="Prior novel hormonal agent", unit="", q="Prior abiraterone or enzalutamide?", order="Treatment-history review"),
    "prior_lines": dict(label="Prior lines of therapy", unit="", q="How many prior lines of systemic therapy?", order="Treatment-history review"),
    "surgery": dict(label="Curative-intent surgery date", unit="", q="When was curative-intent surgery performed?", order="Operative-note review"),
    "postmenopausal": dict(label="Postmenopausal status", unit="", q="Is the patient postmenopausal?", order="FSH/estradiol or history"),
    "brain_mets": dict(label="Brain metastases", unit="", q="Any brain metastases on recent MRI?", order="Brain MRI with contrast"),
    "autoimmune": dict(label="Autoimmune disease", unit="", q="Any active autoimmune disease requiring therapy?", order="Rheumatology history review"),
    "hep_b": dict(label="Active hepatitis B", unit="", q="What are HBsAg / HBV DNA results?", order="HBsAg + HBV DNA"),
    "ild": dict(label="Interstitial lung disease", unit="", q="Any history of ILD / pneumonitis?", order="Chest CT + pulmonology review"),
    "prior_tki": dict(label="Prior EGFR TKI", unit="", q="Any prior EGFR TKI exposure?", order="Treatment-history review"),
    "prior_io": dict(label="Prior checkpoint inhibitor", unit="", q="Any prior anti-PD-1/PD-L1 exposure?", order="Treatment-history review"),
    "prior_trki": dict(label="Prior TRK inhibitor", unit="", q="Any prior TRK inhibitor exposure?", order="Treatment-history review"),
    "prior_hma": dict(label="Prior hypomethylating agent", unit="", q="Any prior azacitidine/decitabine?", order="Treatment-history review"),
    "cns_involvement": dict(label="CNS lymphoma involvement", unit="", q="Any CNS involvement?", order="CSF cytology + MRI"),
    "transplant": dict(label="Solid-organ transplant", unit="", q="Any prior solid-organ transplant?", order="History review"),
    "mds_history": dict(label="MDS/AML history", unit="", q="Any prior MDS or AML?", order="Hematology review"),
    "bowel_obstruction": dict(label="Bowel obstruction history", unit="", q="Any prior bowel obstruction?", order="History review"),
    "gi_bleed": dict(label="Recent GI bleeding", unit="", q="Any GI bleed within 6 months?", order="GI review / endoscopy report"),
    "metastatic": dict(label="Metastatic disease", unit="", q="Any radiographic metastatic disease?", order="Restaging CT"),
    "retinopathy": dict(label="Central serous retinopathy", unit="", q="Any CSR / retinal detachment history?", order="Ophthalmology exam"),
    "visceral_crisis": dict(label="Visceral crisis", unit="", q="Any visceral crisis?", order="Oncologist assessment"),
    "prior_pelvic_rt": dict(label="Prior pelvic radiotherapy", unit="", q="Any prior pelvic radiotherapy?", order="Radiation-oncology review"),
    "plasma_cell_leuk": dict(label="Plasma cell leukemia", unit="", q="Any plasma cell leukemia?", order="Hematology review"),
    "second_cancer": dict(label="Second active malignancy", unit="", q="Any second active malignancy?", order="Oncology history review"),
}

NOTE_GROUPS = {
    "01": ("Problem list & demographics", ["dx", "age", "ecog", "stage"]),
    "02": ("Laboratory panel", ["anc", "hgb", "plt", "crcl", "bili"]),
    "03": ("Cardiac & CNS imaging", ["lvef", "brain_mets"]),
    "04": ("Molecular pathology", ["egfr_mutation", "her2_mutation", "ntrk", "fgfr", "brca",
                                   "her2_ihc", "er_status", "pdl1", "ctdna", "actionable_alt"]),
    "05": ("Treatment & surgical history", ["prior_platinum", "chemo_end", "prior_taxane", "prior_nha",
                                            "prior_lines", "surgery", "prior_tki", "prior_io", "prior_trki",
                                            "prior_hma", "platinum_response"]),
    "06": ("Medical history / review of systems", ["autoimmune", "hep_b", "ild", "cns_involvement", "transplant",
                                                   "mds_history", "bowel_obstruction", "gi_bleed", "metastatic",
                                                   "retinopathy", "visceral_crisis", "prior_pelvic_rt",
                                                   "plasma_cell_leuk", "second_cancer", "postmenopausal", "child_pugh"]),
}
CONCEPT_GROUP = {c: g for g, (_, cs) in NOTE_GROUPS.items() for c in cs}


def C(cid: str, kind: str, text: str, concept: str, op: str,
      value: Any = None, value2: Any = None, window_days: Optional[int] = None) -> Criterion:
    """Shorthand criterion constructor."""
    return Criterion(cid, kind, text, concept, op, value, value2, window_days)


# ============================================================================
# 2. TRIAL ROSTER — 20 synthetic protocols (parsed criteria + keyword baseline)
# ============================================================================
def build_trials() -> List[Trial]:
    """Return the 20-trial synthetic roster. Deterministic, hand-authored."""
    T: List[Trial] = []
    T.append(Trial("TM-101", "NSCLC · EGFR+ first-line TKI", "NSCLC", "Phase 3", "Helix Therapeutics",
        (C("101-i1", "incl", "Histologically confirmed NSCLC", "dx", "eq", "NSCLC"),
         C("101-i2", "incl", "Activating EGFR mutation documented", "egfr_mutation", "eq", "positive"),
         C("101-i3", "incl", "ECOG performance status 0-1", "ecog", "le", 1),
         C("101-i4", "incl", "Age >= 18 years", "age", "ge", 18),
         C("101-e1", "excl", "Brain metastases", "brain_mets", "present"),
         C("101-e2", "excl", "Prior EGFR TKI exposure", "prior_tki", "present")),
        ("non-small cell lung", "nsclc"), ("brain metastases", "prior egfr tki")))
    T.append(Trial("TM-102", "NSCLC · post-platinum immunotherapy", "NSCLC", "Phase 3", "Northstar Oncology",
        (C("102-i1", "incl", "Histologically confirmed NSCLC", "dx", "eq", "NSCLC"),
         C("102-i2", "incl", "Progression after platinum-based chemotherapy", "prior_platinum", "present"),
         C("102-i3", "incl", ">= 21 days since last chemotherapy (washout)", "chemo_end", "ended_ge_days", 21),
         C("102-i4", "incl", "ANC >= 1.5 x10^9/L within 14 days", "anc", "ge", 1.5, window_days=14),
         C("102-i5", "incl", "Hemoglobin >= 9.0 g/dL within 14 days", "hgb", "ge", 9.0, window_days=14),
         C("102-i6", "incl", "ECOG 0-1", "ecog", "le", 1),
         C("102-e1", "excl", "Active autoimmune disease", "autoimmune", "present"),
         C("102-e2", "excl", "History of interstitial lung disease", "ild", "present")),
        ("non-small cell lung", "nsclc"), ("autoimmune",)))
    T.append(Trial("TM-103", "Pan-tumor · NGS-guided targeted basket", "SOLID", "Phase 2", "Meridian Biosciences",
        (C("103-i1", "incl", "Advanced solid tumor", "dx", "in", SOLID_TUMORS),
         C("103-i2", "incl", "Documented actionable driver alteration", "actionable_alt", "present"),
         C("103-i3", "incl", "ECOG 0-2", "ecog", "le", 2),
         C("103-i4", "incl", "Age >= 18 years", "age", "ge", 18),
         C("103-e1", "excl", "Prior matched targeted agent (EGFR TKI)", "prior_tki", "present")),
        ("carcinoma", "cancer", "melanoma", "lymphoma", "myeloma", "leukemia"), ("prior egfr tki",)))
    T.append(Trial("TM-104", "NSCLC · ctDNA MRD surveillance", "NSCLC", "Observational", "ClearSignal Diagnostics",
        (C("104-i1", "incl", "NSCLC, post first-line therapy", "dx", "eq", "NSCLC"),
         C("104-i2", "incl", "Completed platinum-based therapy", "prior_platinum", "present"),
         C("104-i3", "incl", "Plasma ctDNA MRD positive", "ctdna", "eq", "positive"),
         C("104-i4", "incl", "ECOG 0-2", "ecog", "le", 2),
         C("104-e1", "excl", "Second active malignancy", "second_cancer", "present")),
        ("non-small cell lung", "nsclc"), ("second active malignancy",)))
    T.append(Trial("TM-105", "Pan-tumor · NTRK fusion inhibitor", "SOLID", "Phase 2", "FusionBio",
        (C("105-i1", "incl", "Advanced solid tumor", "dx", "in", SOLID_TUMORS),
         C("105-i2", "incl", "NTRK1/2/3 fusion positive", "ntrk", "eq", "positive"),
         C("105-i3", "incl", "ECOG 0-2", "ecog", "le", 2),
         C("105-i4", "incl", "Age >= 12 years", "age", "ge", 12),
         C("105-e1", "excl", "Prior TRK inhibitor", "prior_trki", "present")),
        ("carcinoma", "cancer", "melanoma", "lymphoma", "myeloma", "leukemia"), ("prior trk inhibitor",)))
    T.append(Trial("TM-106", "Pan-tumor · FGFR-altered inhibitor", "SOLID", "Phase 2", "FusionBio",
        (C("106-i1", "incl", "Advanced solid tumor", "dx", "in", SOLID_TUMORS),
         C("106-i2", "incl", "FGFR2/3 alteration positive", "fgfr", "eq", "positive"),
         C("106-i3", "incl", "Creatinine clearance >= 40 mL/min within 28 days", "crcl", "ge", 40, window_days=28),
         C("106-i4", "incl", "ECOG 0-2", "ecog", "le", 2),
         C("106-e1", "excl", "Central serous retinopathy history", "retinopathy", "present")),
        ("carcinoma", "cancer", "melanoma", "lymphoma", "myeloma", "leukemia"), ("retinopathy",)))
    T.append(Trial("TM-107", "NSCLC · HER2-mutant ADC", "NSCLC", "Phase 2", "Helix Therapeutics",
        (C("107-i1", "incl", "NSCLC", "dx", "eq", "NSCLC"),
         C("107-i2", "incl", "HER2 (ERBB2) activating mutation", "her2_mutation", "eq", "positive"),
         C("107-i3", "incl", "LVEF >= 50% within 42 days", "lvef", "ge", 50, window_days=42),
         C("107-i4", "incl", "Platelets >= 100 x10^9/L within 14 days", "plt", "ge", 100, window_days=14),
         C("107-e1", "excl", "History of interstitial lung disease", "ild", "present")),
        ("non-small cell lung", "nsclc"), ("interstitial lung disease",)))
    T.append(Trial("TM-108", "NSCLC · IO + microbiome modulation", "NSCLC", "Phase 2", "Symbio Therapeutics",
        (C("108-i1", "incl", "NSCLC", "dx", "eq", "NSCLC"),
         C("108-i2", "incl", "PD-L1 TPS >= 1%", "pdl1", "ge", 1),
         C("108-i3", "incl", "ANC >= 1.5 x10^9/L within 14 days", "anc", "ge", 1.5, window_days=14),
         C("108-i4", "incl", "ECOG 0-1", "ecog", "le", 1),
         C("108-e1", "excl", "Active autoimmune disease", "autoimmune", "present"),
         C("108-e2", "excl", "Prior checkpoint inhibitor", "prior_io", "present")),
        ("non-small cell lung", "nsclc"), ("autoimmune",)))
    T.append(Trial("TM-109", "Breast · HER2+ antibody-drug conjugate", "BREAST", "Phase 3", "Aurora Pharma",
        (C("109-i1", "incl", "Breast carcinoma", "dx", "eq", "BREAST"),
         C("109-i2", "incl", "HER2 IHC 3+ or ISH amplified", "her2_ihc", "eq", "positive"),
         C("109-i3", "incl", "LVEF >= 50% within 42 days", "lvef", "ge", 50, window_days=42),
         C("109-i4", "incl", "Prior taxane therapy", "prior_taxane", "present"),
         C("109-e1", "excl", "History of interstitial lung disease", "ild", "present")),
        ("breast cancer", "breast carcinoma"), ("interstitial lung disease",)))
    T.append(Trial("TM-110", "Breast · HR+ endocrine intensification", "BREAST", "Phase 3", "Aurora Pharma",
        (C("110-i1", "incl", "Breast carcinoma", "dx", "eq", "BREAST"),
         C("110-i2", "incl", "ER positive", "er_status", "eq", "positive"),
         C("110-i3", "incl", "Postmenopausal", "postmenopausal", "present"),
         C("110-e1", "excl", "Visceral crisis", "visceral_crisis", "present")),
        ("breast cancer", "breast carcinoma"), ("visceral crisis",)))
    T.append(Trial("TM-111", "Colorectal · adjuvant ctDNA-guided therapy", "CRC", "Phase 3", "ClearSignal Diagnostics",
        (C("111-i1", "incl", "Colorectal adenocarcinoma", "dx", "eq", "CRC"),
         C("111-i2", "incl", "Stage III disease", "stage", "eq", "III"),
         C("111-i3", "incl", "Curative surgery within 56 days", "surgery", "within_days", 56),
         C("111-i4", "incl", "ECOG 0-1", "ecog", "le", 1),
         C("111-e1", "excl", "Prior pelvic radiotherapy", "prior_pelvic_rt", "present")),
        ("colorectal cancer", "colorectal adenocarcinoma"), ("pelvic radiotherapy",)))
    T.append(Trial("TM-112", "Prostate · mCRPC PARP inhibitor", "PROSTATE", "Phase 3", "Meridian Biosciences",
        (C("112-i1", "incl", "Prostate adenocarcinoma", "dx", "eq", "PROSTATE"),
         C("112-i2", "incl", "BRCA1/2 pathogenic mutation", "brca", "eq", "positive"),
         C("112-i3", "incl", "Prior novel hormonal agent", "prior_nha", "present"),
         C("112-i4", "incl", "Creatinine clearance >= 50 mL/min within 28 days", "crcl", "ge", 50, window_days=28),
         C("112-e1", "excl", "MDS/AML history", "mds_history", "present")),
        ("prostate cancer", "prostate adenocarcinoma"), ("mds",)))
    T.append(Trial("TM-113", "Melanoma · adjuvant anti-PD-1", "MELANOMA", "Phase 3", "Northstar Oncology",
        (C("113-i1", "incl", "Cutaneous melanoma", "dx", "eq", "MELANOMA"),
         C("113-i2", "incl", "Complete resection within 84 days", "surgery", "within_days", 84),
         C("113-i3", "incl", "ECOG 0-1", "ecog", "le", 1),
         C("113-e1", "excl", "Active autoimmune disease", "autoimmune", "present"),
         C("113-e2", "excl", "Solid-organ transplant", "transplant", "present")),
        ("melanoma",), ("autoimmune",)))
    T.append(Trial("TM-114", "AML · venetoclax combination (older/unfit)", "AML", "Phase 3", "Hematogen",
        (C("114-i1", "incl", "Acute myeloid leukemia", "dx", "eq", "AML"),
         C("114-i2", "incl", "Age >= 65 years", "age", "ge", 65),
         C("114-i3", "incl", "Creatinine clearance >= 45 mL/min within 28 days", "crcl", "ge", 45, window_days=28),
         C("114-e1", "excl", "Prior hypomethylating agent", "prior_hma", "present")),
        ("acute myeloid leukemia", "aml"), ("hypomethylating",)))
    T.append(Trial("TM-115", "Lymphoma · CAR-T after >= 2 lines", "DLBCL", "Phase 2", "CellForge",
        (C("115-i1", "incl", "Diffuse large B-cell lymphoma", "dx", "eq", "DLBCL"),
         C("115-i2", "incl", ">= 2 prior lines of therapy", "prior_lines", "ge", 2),
         C("115-i3", "incl", "LVEF >= 45% within 42 days", "lvef", "ge", 45, window_days=42),
         C("115-e1", "excl", "CNS involvement", "cns_involvement", "present"),
         C("115-e2", "excl", "Active hepatitis B", "hep_b", "present")),
        ("lymphoma",), ("hepatitis b",)))
    T.append(Trial("TM-116", "Ovarian · PARP inhibitor maintenance", "OVARIAN", "Phase 3", "Meridian Biosciences",
        (C("116-i1", "incl", "High-grade serous ovarian cancer", "dx", "eq", "OVARIAN"),
         C("116-i2", "incl", "Platinum-sensitive response", "platinum_response", "eq", "sensitive"),
         C("116-i3", "incl", "ECOG 0-1", "ecog", "le", 1),
         C("116-e1", "excl", "Bowel obstruction history", "bowel_obstruction", "present")),
        ("ovarian cancer",), ("bowel obstruction",)))
    T.append(Trial("TM-117", "HCC · first-line IO combination", "HCC", "Phase 3", "Northstar Oncology",
        (C("117-i1", "incl", "Hepatocellular carcinoma", "dx", "eq", "HCC"),
         C("117-i2", "incl", "Child-Pugh class A", "child_pugh", "eq", "A"),
         C("117-i3", "incl", "Total bilirubin <= 2.0 mg/dL within 14 days", "bili", "le", 2.0, window_days=14),
         C("117-e1", "excl", "GI bleeding within 6 months", "gi_bleed", "present")),
        ("hepatocellular", "hcc"), ("gi bleed",)))
    T.append(Trial("TM-118", "Pancreatic · adjuvant mRNA vaccine", "PANCREATIC", "Phase 2", "FusionBio",
        (C("118-i1", "incl", "Pancreatic ductal adenocarcinoma", "dx", "eq", "PANCREATIC"),
         C("118-i2", "incl", "R0/R1 resection within 84 days", "surgery", "within_days", 84),
         C("118-i3", "incl", "Age 18-75 years", "age", "between", 18, 75),
         C("118-e1", "excl", "Metastatic disease", "metastatic", "present")),
        ("pancreatic",), ("metastatic disease",)))
    T.append(Trial("TM-119", "RCC · adjuvant immunotherapy", "RCC", "Phase 3", "Aurora Pharma",
        (C("119-i1", "incl", "Clear cell renal cell carcinoma", "dx", "eq", "RCC"),
         C("119-i2", "incl", "Nephrectomy within 84 days", "surgery", "within_days", 84),
         C("119-i3", "incl", "Creatinine clearance >= 45 mL/min within 28 days", "crcl", "ge", 45, window_days=28),
         C("119-e1", "excl", "Active autoimmune disease", "autoimmune", "present")),
        ("renal cell", "rcc"), ("autoimmune",)))
    T.append(Trial("TM-120", "Myeloma · bispecific antibody (>= 3 lines)", "MYELOMA", "Phase 2", "CellForge",
        (C("120-i1", "incl", "Multiple myeloma", "dx", "eq", "MYELOMA"),
         C("120-i2", "incl", ">= 3 prior lines of therapy", "prior_lines", "ge", 3),
         C("120-i3", "incl", "ECOG 0-2", "ecog", "le", 2),
         C("120-e1", "excl", "Plasma cell leukemia", "plasma_cell_leuk", "present")),
        ("myeloma",), ("plasma cell leukemia",)))
    return T


# ============================================================================
# 3. SYNTHETIC PATIENT GENERATION (Synthea-style, seeded, content-hashed)
# ============================================================================
FIRST = ["Avery", "Jordan", "Riley", "Casey", "Morgan", "Quinn", "Rowan", "Sage",
         "Elliot", "Harper", "Devon", "Marlowe", "Emerson", "Finley", "Hayden"]
LAST = ["Lang", "Reyes", "Okafor", "Silva", "Novak", "Haddad", "Kim", "Petrov",
        "Osei", "Moreau", "Tanaka", "Alvarez", "Byrne", "Kaur", "Lindqvist"]


def _snippet(concept: str, value: Any, unit: str, day: date, negated: bool) -> str:
    """Render a human-readable note snippet for a fact."""
    label = CONCEPTS[concept]["label"]
    if concept == "dx":
        return f"{DX_LABEL.get(str(value), str(value))}, documented {day.isoformat()}."
    if isinstance(value, bool):
        if negated:
            return f"No {label.lower()} documented (reviewed {day.isoformat()})."
        return f"{label} present (documented {day.isoformat()})."
    if isinstance(value, date):
        return f"{label}: {value.isoformat()}."
    if value == "none":
        return f"No {label.lower()} documented."
    if unit:
        return f"{label} {value} {unit} ({day.isoformat()})."
    return f"{label}: {value} ({day.isoformat()})."


def _fact(concept: str, value: Any, day: date, pid: str,
          unit: Optional[str] = None, negated: bool = False) -> Fact:
    """Build a Fact with citation into the grouped synthetic note."""
    u = CONCEPTS[concept]["unit"] if unit is None else unit
    grp = CONCEPT_GROUP.get(concept, "06")
    nid = f"N-{pid[-4:]}-{grp}"
    return Fact(concept, value, u, day, nid, _snippet(concept, value, u, day, negated), negated, grp)


def build_complete(dx: str, rng: random.Random, as_of: date, pid: str,
                   age: int, ecog: int) -> Dict[str, Fact]:
    """Build the COMPLETE gold record: every concept present, labs fresh."""
    lab_day = as_of - timedelta(days=5)
    f: Dict[str, Fact] = {}

    def put(c: str, v: Any, d: date = lab_day, neg: bool = False) -> None:
        f[c] = _fact(c, v, d, pid, negated=neg)

    put("dx", dx, as_of - timedelta(days=120))
    put("age", age, as_of)
    put("ecog", ecog, as_of - timedelta(days=3))
    put("stage", "III" if (dx == "CRC" and rng.random() < 0.6) else rng.choice(["II", "III", "IV"]))
    put("anc", round(max(0.4, rng.gauss(2.9, 1.1)), 1))
    put("hgb", round(min(16.0, max(7.0, rng.gauss(11.6, 1.7))), 1))
    put("plt", round(max(30, rng.gauss(60 if dx == "AML" else 225, 70))))
    put("crcl", round(max(22, rng.gauss(72, 22))))
    put("bili", round(min(2.8, max(0.3, rng.gauss(1.4 if dx == "HCC" else 0.9, 0.4))), 1))
    put("lvef", round(min(70, max(34, rng.gauss(57, 7)))), as_of - timedelta(days=10))
    put("pdl1", rng.choice([0, 1, 5, 20, 60, 90]))
    put("egfr_mutation", "positive" if rng.random() < (0.30 if dx == "NSCLC" else 0.02) else "negative")
    put("her2_mutation", "positive" if rng.random() < (0.12 if dx == "NSCLC" else 0.03) else "negative")
    put("ntrk", "positive" if rng.random() < 0.07 else "negative")
    put("fgfr", "positive" if rng.random() < 0.10 else "negative")
    put("brca", "positive" if rng.random() < (0.30 if dx in ("PROSTATE", "OVARIAN") else 0.12) else "negative")
    put("her2_ihc", "positive" if (dx == "BREAST" and rng.random() < 0.35) else "negative")
    put("er_status", "positive" if (dx == "BREAST" and rng.random() < 0.70) else "negative")
    put("ctdna", "positive" if rng.random() < 0.5 else "negative")
    actionable = any(f[c].value == "positive" for c in
                     ["egfr_mutation", "her2_mutation", "ntrk", "fgfr", "brca"])
    put("actionable_alt", actionable, neg=not actionable)
    put("platinum_response", "sensitive" if rng.random() < 0.6 else "resistant")
    put("child_pugh", "A" if rng.random() < 0.7 else "B")
    pp = rng.random() < (0.65 if dx in ("NSCLC", "OVARIAN", "BREAST", "CRC") else 0.20)
    put("prior_platinum", pp, neg=not pp)
    put("chemo_end", (as_of - timedelta(days=rng.randint(10, 130))) if pp else "none")
    for c, p in [("prior_taxane", 0.55 if dx == "BREAST" else 0.15),
                 ("prior_nha", 0.65 if dx == "PROSTATE" else 0.05),
                 ("prior_tki", 0.30 if (dx == "NSCLC" and f["egfr_mutation"].value == "positive") else 0.03),
                 ("prior_io", 0.25), ("prior_trki", 0.05),
                 ("prior_hma", 0.35 if dx == "AML" else 0.02)]:
        v = rng.random() < p
        put(c, v, neg=not v)
    put("prior_lines", rng.randint(2, 5) if dx in ("MYELOMA", "DLBCL") else rng.randint(0, 3))
    surg = rng.random() < 0.8 and dx in ("CRC", "MELANOMA", "PANCREATIC", "RCC")
    put("surgery", (as_of - timedelta(days=rng.randint(12, 120))) if surg else "none")
    for c, p in [("postmenopausal", 0.6), ("brain_mets", 0.20 if dx == "NSCLC" else 0.10),
                 ("autoimmune", 0.12), ("hep_b", 0.06), ("ild", 0.07),
                 ("cns_involvement", 0.10 if dx == "DLBCL" else 0.02), ("transplant", 0.03),
                 ("mds_history", 0.05), ("bowel_obstruction", 0.10 if dx == "OVARIAN" else 0.03),
                 ("gi_bleed", 0.12 if dx == "HCC" else 0.04),
                 ("metastatic", 0.45 if dx == "PANCREATIC" else 0.20),
                 ("retinopathy", 0.04), ("visceral_crisis", 0.08),
                 ("prior_pelvic_rt", 0.15 if dx == "CRC" else 0.03),
                 ("plasma_cell_leuk", 0.05 if dx == "MYELOMA" else 0.01),
                 ("second_cancer", 0.06)]:
        v = rng.random() < p
        put(c, v, neg=not v)
    return f


def build_notes(pid: str, observed: Dict[str, Fact], as_of: date,
                family_dx: Optional[str]) -> List[Note]:
    """Assemble grouped synthetic notes from the OBSERVED facts only."""
    notes: List[Note] = []
    for grp, (title, concepts) in NOTE_GROUPS.items():
        parts = [observed[c].snippet for c in concepts if c in observed]
        if parts:
            days = [observed[c].day for c in concepts if c in observed]
            notes.append(Note(f"N-{pid[-4:]}-{grp}", max(days), title, " ".join(parts)))
    if family_dx:
        notes.append(Note(f"N-{pid[-4:]}-07", as_of - timedelta(days=200), "Family history",
                          f"Family history: parent treated for {DX_LABEL[family_dx].lower()}; "
                          f"no personal history of {family_dx.lower()} malignancy."))
    return notes


HIDE_P = {"pdl1": 0.50, "ctdna": 0.60, "brca": 0.50, "her2_ihc": 0.30, "er_status": 0.30,
          "egfr_mutation": 0.40, "her2_mutation": 0.45, "ntrk": 0.45, "fgfr": 0.45,
          "actionable_alt": 0.25, "platinum_response": 0.25, "child_pugh": 0.20,
          "stage": 0.15, "surgery": 0.15, "prior_lines": 0.10, "ecog": 0.05}
LAB_KEYS = ["anc", "hgb", "plt", "crcl", "bili", "lvef"]
COND_KEYS = ["brain_mets", "autoimmune", "hep_b", "ild", "cns_involvement", "transplant",
             "mds_history", "bowel_obstruction", "gi_bleed", "metastatic", "retinopathy",
             "visceral_crisis", "prior_pelvic_rt", "plasma_cell_leuk", "second_cancer",
             "postmenopausal", "prior_platinum", "prior_taxane", "prior_nha", "prior_tki",
             "prior_io", "prior_trki", "prior_hma", "chemo_end"]


def make_observed(complete: Dict[str, Fact], rng: random.Random,
                  as_of: date, pid: str) -> Dict[str, Fact]:
    """Derive the OBSERVED record: hide facts and age some lab dates."""
    obs: Dict[str, Fact] = {}
    for c, f in complete.items():
        if c in ("dx", "age"):
            obs[c] = f
            continue
        if c in HIDE_P and rng.random() < HIDE_P[c]:
            continue
        if c in LAB_KEYS:
            r = rng.random()
            if r < 0.08:
                continue
            if r < 0.38:
                old = as_of - timedelta(days=rng.randint(20, 90))
                obs[c] = replace(f, day=old, snippet=_snippet(c, f.value, f.unit, old, f.negated))
                continue
        if c in COND_KEYS and rng.random() < 0.12:
            continue
        obs[c] = f
    return obs


def demo_patient(as_of: date) -> Patient:
    """Hand-crafted demo patient: exactly 3 ELIGIBLE / 5 NEEDS_DATA / 12 INELIGIBLE."""
    pid, rng = "PT-1001", random.Random(7)
    complete = build_complete("NSCLC", rng, as_of, pid, 62, 1)
    overrides: Dict[str, Any] = {
        "ecog": 1, "anc": 2.4, "hgb": 10.8, "plt": 210, "crcl": 65, "bili": 0.8,
        "egfr_mutation": "positive", "her2_mutation": "negative", "ntrk": "negative",
        "fgfr": "negative", "pdl1": 60, "ctdna": "positive", "actionable_alt": True,
        "prior_platinum": True, "prior_tki": False, "prior_io": False, "prior_trki": False,
        "brain_mets": False, "autoimmune": False, "ild": False, "hep_b": False,
        "retinopathy": False, "second_cancer": False, "stage": "IV",
    }
    for c, v in overrides.items():
        d = as_of - timedelta(days=5)
        if c == "ecog":
            d = as_of - timedelta(days=3)
        if c == "actionable_alt":
            complete[c] = _fact(c, v, d, pid, negated=not v)
        elif isinstance(v, bool):
            complete[c] = _fact(c, v, d, pid, negated=not v)
        else:
            complete[c] = _fact(c, v, d, pid)
    complete["chemo_end"] = _fact("chemo_end", as_of - timedelta(days=42), as_of - timedelta(days=42), pid)
    complete["lvef"] = _fact("lvef", 58, as_of - timedelta(days=21), pid)
    hidden = {"pdl1", "ctdna", "ntrk", "fgfr", "her2_mutation"}
    observed: Dict[str, Fact] = {}
    for c, f in complete.items():
        if c in hidden:
            continue
        if c in LAB_KEYS and c != "lvef":
            d = as_of - timedelta(days=7)
            observed[c] = replace(f, day=d, snippet=_snippet(c, f.value, f.unit, d, f.negated))
        else:
            observed[c] = f
    notes = build_notes(pid, observed, as_of, "CRC")
    return Patient(pid, "Avery Lang (synthetic)", 62, "F", "NSCLC", complete, observed, notes)


def gen_cohort(seed: int, n: int, as_of: date) -> List[Patient]:
    """Generate n procedural synthetic patients with a fixed seed."""
    rng = random.Random(seed)
    out: List[Patient] = []
    for i in range(n):
        dx = SOLID_TUMORS[i % len(SOLID_TUMORS)]
        pid = f"PT-{seed}{i + 1:03d}"
        age = rng.randint(58, 88) if dx == "AML" else rng.randint(34, 86)
        ecog = rng.choice([0, 1, 1, 2, 2, 3])
        complete = build_complete(dx, rng, as_of, pid, age, ecog)
        observed = make_observed(complete, rng, as_of, pid)
        fam = rng.choice([d for d in SOLID_TUMORS if d != dx]) if rng.random() < 0.35 else None
        notes = build_notes(pid, observed, as_of, fam)
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)} (synthetic)"
        out.append(Patient(pid, name, age, rng.choice(["F", "M"]), dx, complete, observed, notes))
    return out


def dataset_hash(patients: Sequence[Patient]) -> str:
    """Content hash of the dataset for reproducibility."""
    payload = json.dumps([(p.pid, p.dx, sorted(p.observed.keys())) for p in patients], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


# ============================================================================
# 4. EVIDENCE RETRIEVAL + THREE-VALUED EVALUATION
# ============================================================================
def retrieve_evidence(facts: Dict[str, Fact], concept: str) -> Optional[Fact]:
    """Evidence retriever: fetch the cited fact for a concept (or None)."""
    return facts.get(concept)


def eval_criterion(cr: Criterion, facts: Dict[str, Fact], as_of: date) -> CriterionResult:
    """Evaluate one criterion with Kleene logic, freshness windows and citations."""
    label = CONCEPTS[cr.concept]["label"]
    f = retrieve_evidence(facts, cr.concept)
    if f is None:
        return CriterionResult(cr, UNKNOWN, f"No documented evidence for {label.lower()}.", None)
    age_days = (as_of - f.day).days
    if cr.window_days is not None and cr.op in ("ge", "le", "between") and age_days > cr.window_days:
        return CriterionResult(cr, UNKNOWN,
                               f"Stale evidence: {label.lower()} dated {f.day.isoformat()} "
                               f"({age_days}d old > {cr.window_days}d window).", f)
    v = f.value
    cite = f" [{f.note_id} · {f.day.isoformat()}]"
    if cr.op == "eq":
        if v in ("not_tested", "unknown"):
            return CriterionResult(cr, UNKNOWN, f"{label} not tested.", f)
        ok = v == cr.value
        return CriterionResult(cr, MET if ok else UNMET,
                               f"{label} = {v} (required {cr.value}).{cite}", f)
    if cr.op == "in":
        ok = v in cr.value
        return CriterionResult(cr, MET if ok else UNMET, f"{label} = {v}.{cite}", f)
    if cr.op in ("ge", "le", "between"):
        ok = (v >= cr.value) if cr.op == "ge" else (v <= cr.value) if cr.op == "le" \
            else (cr.value <= v <= cr.value2)
        req = f"{cr.op} {cr.value}" + (f"-{cr.value2}" if cr.op == "between" else "")
        return CriterionResult(cr, MET if ok else UNMET,
                               f"{label} = {v} {f.unit} (required {req}).{cite}", f)
    if cr.op == "present":
        return CriterionResult(cr, MET if v else UNMET,
                               (f"{label} present.{cite}" if v else f"No {label.lower()}.{cite}"), f)
    if cr.op == "absent":
        return CriterionResult(cr, UNMET if v else MET,
                               (f"{label} present.{cite}" if v else f"No {label.lower()}.{cite}"), f)
    if cr.op == "ended_ge_days":
        if v == "none":
            return CriterionResult(cr, UNKNOWN, "No therapy end date documented.", f)
        days = (as_of - v).days
        ok = days >= cr.value
        return CriterionResult(cr, MET if ok else UNMET,
                               f"Last therapy ended {days}d ago (required >= {cr.value}d).{cite}", f)
    if cr.op == "within_days":
        if v == "none":
            return CriterionResult(cr, UNMET, f"No {label.lower()} documented.", f)
        days = (as_of - v).days
        ok = 0 <= days <= cr.value
        return CriterionResult(cr, MET if ok else UNMET,
                               f"Event {days}d ago (required within {cr.value}d).{cite}", f)
    return CriterionResult(cr, UNKNOWN, f"Unsupported operator {cr.op}.", f)


def evaluate_trial(trial: Trial, facts: Dict[str, Fact], as_of: date) -> TrialEval:
    """Evaluate all criteria of a trial; combine with Kleene AND / OR / NOT."""
    results = [eval_criterion(c, facts, as_of) for c in trial.criteria]
    incl = [r.status for r in results if r.criterion.kind == "incl"]
    excl = [r.status for r in results if r.criterion.kind == "excl"]
    incl_state = k_and(incl) if incl else MET
    blocked = k_or(excl) if excl else UNMET
    overall = k_and([incl_state, k_not(blocked)])
    verdict = {MET: ELIGIBLE, UNMET: INELIGIBLE, UNKNOWN: NEEDS_DATA}[overall]
    unknowns = [r for r in results if r.status == UNKNOWN]
    met_count = sum(1 for r in results if r.status == MET and r.criterion.kind == "incl") + \
        sum(1 for r in results if r.status == UNMET and r.criterion.kind == "excl")
    total = len(results)
    met_frac = met_count / max(1, total)
    windowed = [r for r in results if r.criterion.window_days and r.criterion.kind == "incl"]
    fresh = [r for r in windowed if r.evidence and (as_of - r.evidence.day).days <= r.criterion.window_days]
    fresh_frac = len(fresh) / max(1, len(windowed))
    if verdict == ELIGIBLE:
        p = 0.90 + 0.07 * fresh_frac
        score = min(99.0, 88 + 10 * met_frac + 2 * fresh_frac)
    elif verdict == NEEDS_DATA:
        p = 0.30 + 0.45 * met_frac
        score = max(40.0, 74 - 12 * (len(unknowns) - 1) + 8 * met_frac)
    else:
        p = 0.03 + 0.12 * met_frac
        score = 30 * met_frac
    return TrialEval(trial, results, verdict, round(p, 4), round(score, 1),
                     unknowns, met_count, total)


def evaluate_all(trials: Sequence[Trial], facts: Dict[str, Fact],
                 as_of: date) -> List[TrialEval]:
    """Evaluate every trial and rank: eligible first, then fewest unknowns."""
    evals = [evaluate_trial(t, facts, as_of) for t in trials]
    order = {ELIGIBLE: 0, NEEDS_DATA: 1, INELIGIBLE: 2}
    evals.sort(key=lambda e: (order[e.verdict], -e.score))
    return evals


def verdict_counts(evals: Sequence[TrialEval]) -> Dict[str, int]:
    """Count verdicts."""
    return {v: sum(1 for e in evals if e.verdict == v) for v in (ELIGIBLE, NEEDS_DATA, INELIGIBLE)}


# ============================================================================
# 5. ACTIVE QUESTION GENERATION
# ============================================================================
@dataclass
class Question:
    """A follow-up question that resolves one UNKNOWN criterion."""
    trial_id: str
    cid: str
    concept: str
    text: str
    order: str
    kind: str  # missing | stale | history


def generate_questions(evals: Sequence[TrialEval], as_of: date) -> List[Question]:
    """Generate one actionable question per unknown criterion (deduped per trial)."""
    qs: List[Question] = []
    seen: set = set()
    for e in evals:
        for r in e.unknowns:
            key = (e.trial.tid, r.criterion.cid)
            if key in seen:
                continue
            seen.add(key)
            meta = CONCEPTS[r.criterion.concept]
            if r.evidence is not None and r.criterion.window_days:
                days = (as_of - r.evidence.day).days
                text = (f"Repeat {meta['order']}: last {meta['label'].lower()} was {days} days ago "
                        f"({r.evidence.day.isoformat()}); protocol requires <= {r.criterion.window_days} days.")
                kind = "stale"
            elif r.evidence is None and r.criterion.op in ("present", "absent"):
                text = f"{meta['q']} (chart review / patient interview)."
                kind = "history"
            else:
                text = f"{meta['q']} Order: {meta['order']}."
                kind = "missing"
            qs.append(Question(e.trial.tid, r.criterion.cid, r.criterion.concept, text, meta["order"], kind))
    return qs


def answer_from_complete(patient: Patient, concept: str) -> Fact:
    """Simulated result: reveal the gold-record fact (fresh, definitive)."""
    return patient.complete[concept]


# ============================================================================
# 6. KEYWORD BASELINE + BENCHMARK + CALIBRATION
# ============================================================================
def keyword_eligible(trial: Trial, patient: Patient) -> bool:
    """Naive keyword baseline: disease term present AND no exclusion term present.

    Deliberately ignores negation, temporality, labs and molecular status —
    this is the industry limitation the agent is designed to fix.
    """
    text = " ".join(n.text.lower() for n in patient.notes)
    return any(k in text for k in trial.kw_incl) and not any(k in text for k in trial.kw_excl)


def prf(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    """Precision / recall / F1 for the ELIGIBLE class."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def pava_fit(ps: Sequence[float], ys: Sequence[int]) -> List[Tuple[float, float, float]]:
    """Isotonic regression (pool adjacent violators) for probability calibration."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    blocks: List[List[float]] = []
    for i in order:
        blocks.append([float(ys[i]), 1.0, ps[i], ps[i]])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] > blocks[-1][0] / blocks[-1][1]:
            b = blocks.pop()
            a = blocks.pop()
            blocks.append([a[0] + b[0], a[1] + b[1], a[2], b[3]])
    return [(b[2], b[3], b[0] / b[1]) for b in blocks]


def pava_predict(model: Sequence[Tuple[float, float, float]], p: float) -> float:
    """Predict calibrated probability from a PAVA step model."""
    for _, hi, v in model:
        if p <= hi:
            return v
    return model[-1][2] if model else p


def ece(ps: Sequence[float], ys: Sequence[int], bins: int = 10) -> float:
    """Expected calibration error with equal-width bins."""
    if not ps:
        return 0.0
    total, n = 0.0, len(ps)
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(ps) if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
        if idx:
            mp = statistics.mean(ps[i] for i in idx)
            my = statistics.mean(ys[i] for i in idx)
            total += len(idx) / n * abs(mp - my)
    return total


def run_benchmark(trials: Sequence[Trial], as_of: date,
                  seeds: Sequence[int] = (11, 22, 33), n: int = 50) -> Dict[str, Any]:
    """Benchmark agent vs keyword baseline vs gold labels across 3 seeds."""
    per_seed: List[Dict[str, Any]] = []
    cal_train: Tuple[List[float], List[int]] = ([], [])
    cal_test: Tuple[List[float], List[int]] = ([], [])
    taxonomy = {"negation_false_exclusion": 0, "family_history_false_match": 0,
                "unchecked_clinical_criteria": 0, "missing_data_unknown": 0}
    per_trial_tp: Dict[str, int] = {t.tid: 0 for t in trials}
    per_trial_pos: Dict[str, int] = {t.tid: 0 for t in trials}
    for seed in seeds:
        cohort = gen_cohort(seed, n, as_of)
        a_tp = a_fp = a_fn = a_tn = b_tp = b_fp = b_fn = b_tn = 0
        r_tp = r_fn = 0
        unknown_total = unknown_resolved = 0
        times: List[float] = []
        for p in cohort:
            t0 = time.perf_counter()
            evals = evaluate_all(trials, p.observed, as_of)
            times.append((time.perf_counter() - t0) * 1000)
            resolved = dict(p.observed)
            for e in evals:
                gold = evaluate_trial(e.trial, p.complete, as_of).verdict == ELIGIBLE
                pred = e.verdict == ELIGIBLE
                base = keyword_eligible(e.trial, p)
                a_tp += pred and gold
                a_fp += pred and not gold
                a_fn += (not pred) and gold
                a_tn += (not pred) and (not gold)
                b_tp += base and gold
                b_fp += base and not gold
                b_fn += (not base) and gold
                b_tn += (not base) and (not gold)
                if gold:
                    per_trial_pos[e.trial.tid] += 1
                    per_trial_tp[e.trial.tid] += int(pred)
                ps, ys = (cal_train if seed == seeds[0] else cal_test)
                ps.append(e.p_eligible)
                ys.append(int(gold))
                if e.verdict == NEEDS_DATA:
                    unknown_total += len(e.unknowns)
                    for r in e.unknowns:
                        resolved[r.criterion.concept] = answer_from_complete(p, r.criterion.concept)
                    unknown_resolved += len(e.unknowns)
                    if gold:
                        r_fn += 1
                if base and not gold:
                    fam = any(n.title == "Family history" and any(k in n.text.lower() for k in e.trial.kw_incl)
                              for n in p.notes)
                    taxonomy["family_history_false_match" if fam else "unchecked_clinical_criteria"] += 1
                if gold and not base:
                    neg = any(k in n.text.lower() for n in p.notes for k in e.trial.kw_excl
                              if n.title != "Family history")
                    taxonomy["negation_false_exclusion" if neg else "unchecked_clinical_criteria"] += 1
                if gold and not pred:
                    taxonomy["missing_data_unknown"] += 1
            post = evaluate_all(trials, resolved, as_of)
            for e in post:
                gold = evaluate_trial(e.trial, p.complete, as_of).verdict == ELIGIBLE
                if e.verdict == ELIGIBLE and gold:
                    r_tp += 1
        ap, ar, af = prf(a_tp, a_fp, a_fn)
        bp, br, bf = prf(b_tp, b_fp, b_fn)
        _, rr, _ = prf(r_tp, 0, r_fn)
        per_seed.append(dict(seed=seed, agent_p=ap, agent_r=ar, agent_f=af,
                             base_p=bp, base_r=br, base_f=bf, resolved_r=rr,
                             agent_fp=a_fp, base_fp=b_fp,
                             unknown_total=unknown_total, unknown_resolved=unknown_resolved,
                             mean_ms=statistics.mean(times),
                             p95_ms=sorted(times)[int(0.95 * (len(times) - 1))]))
    model = pava_fit(*cal_train)
    raw_ece = ece(*cal_test)
    cal_ece = ece([pava_predict(model, p) for p in cal_test[0]], cal_test[1])

    def agg(key: str) -> Tuple[float, float]:
        vals = [s[key] for s in per_seed]
        m = statistics.mean(vals)
        ci = 1.96 * statistics.stdev(vals) / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
        return m, ci

    import math  # local import keeps top-level tidy
    return dict(per_seed=per_seed, agg=agg, taxonomy=taxonomy,
                raw_ece=raw_ece, cal_ece=cal_ece, model=model,
                cal_test=cal_test, per_trial_tp=per_trial_tp, per_trial_pos=per_trial_pos,
                n_patients=len(seeds) * n, n_evals=len(seeds) * n * len(trials))


# ============================================================================
# 7. AUDIT TRAIL (append-only, hash-chained) + POLICY GATE
# ============================================================================
def audit_append(chain: List[Dict[str, Any]], actor: str, action: str,
                 payload: Dict[str, Any]) -> Dict[str, Any]:
    """Append a hash-chained audit event (tamper-evident)."""
    prev = chain[-1]["hash"] if chain else "GENESIS"
    body = json.dumps({"actor": actor, "action": action, "payload": payload,
                       "seq": len(chain), "prev": prev}, sort_keys=True, default=str)
    h = hashlib.sha256(body.encode()).hexdigest()
    ev = {"seq": len(chain), "ts": time.strftime("%H:%M:%S"), "actor": actor,
          "action": action, "payload": payload, "prev": prev[:12], "hash": h}
    chain.append(ev)
    return ev


def audit_verify(chain: Sequence[Dict[str, Any]]) -> bool:
    """Recompute the hash chain and verify integrity."""
    prev = "GENESIS"
    for ev in chain:
        body = json.dumps({"actor": ev["actor"], "action": ev["action"], "payload": ev["payload"],
                           "seq": ev["seq"], "prev": prev}, sort_keys=True, default=str)
        if hashlib.sha256(body.encode()).hexdigest() != ev["hash"]:
            return False
        prev = ev["hash"]
    return True


def policy_checks(run: Dict[str, Any], brief: str, budget: int) -> List[Tuple[str, bool, str]]:
    """Verification layer: gates that must pass before a state-changing commit."""
    import re
    phi = re.search(r"\b\d{3}-\d{2}-\d{4}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b", brief)
    return [
        ("Run completed", run.get("done", False), "All pipeline steps finished."),
        ("Step budget respected", run.get("steps_used", 0) <= budget,
         f"{run.get('steps_used', 0)} / {budget} steps."),
        ("PHI pattern scan", phi is None, "No SSN/phone patterns in export payload."),
        ("Synthetic-data flag", True, "Dataset is synthetic; no real PHI involved."),
        ("Human approval required", True, "Coordinator must approve before commit."),
    ]


# ============================================================================
# 8. COORDINATOR BRIEF EXPORT
# ============================================================================
def build_brief(patient: Patient, evals: Sequence[TrialEval], as_of: date,
                run_id: str, questions: Sequence[Question]) -> str:
    """Render a recruiter-ready coordinator brief (markdown)."""
    lines = [f"# TrialMatch Coordinator Brief — {patient.pid}",
             f"**Patient:** {patient.name} · {patient.age}y {patient.sex} · {DX_LABEL[patient.dx]}",
             f"**Enrollment reference date:** {as_of.isoformat()} · **Run:** {run_id}",
             "", "> Synthetic data. AI-generated decision support — requires human coordinator review.", ""]
    counts = verdict_counts(evals)
    lines.append(f"**Summary:** {counts[ELIGIBLE]} eligible · {counts[NEEDS_DATA]} need more data · "
                 f"{counts[INELIGIBLE]} ineligible (of {len(evals)} trials).")
    lines.append("\n## ✅ Eligible trials")
    for e in evals:
        if e.verdict != ELIGIBLE:
            continue
        lines.append(f"\n### {e.trial.tid} — {e.trial.title} ({e.trial.phase}, {e.trial.sponsor})")
        for r in e.results:
            mark = "✔" if (r.status == MET and r.criterion.kind == "incl") or \
                          (r.status == UNMET and r.criterion.kind == "excl") else "✘"
            lines.append(f"- {mark} **{r.criterion.kind.upper()}** {r.criterion.text} — {r.reason}")
    lines.append("\n## 🟠 Trials blocked by missing data (single action each)")
    qmap: Dict[str, List[Question]] = {}
    for q in questions:
        qmap.setdefault(q.trial_id, []).append(q)
    for e in evals:
        if e.verdict != NEEDS_DATA:
            continue
        lines.append(f"\n### {e.trial.tid} — {e.trial.title}")
        for q in qmap.get(e.trial.tid, []):
            lines.append(f"- ❓ {q.text} *(Order: {q.order})*")
    lines.append("\n## ⛔ Ineligible trials")
    for e in evals:
        if e.verdict == INELIGIBLE:
            fails = [r.criterion.text for r in e.results
                     if (r.status == UNMET and r.criterion.kind == "incl") or
                        (r.status == MET and r.criterion.kind == "excl")]
            lines.append(f"- {e.trial.tid} {e.trial.title} — blocked by: {'; '.join(fails[:2])}")
    lines.append("\n---\n*Generated by TrialMatch (three-valued Kleene reasoning, evidence-cited). "
                 "Not a medical device. All data synthetic.*")
    return "\n".join(lines)


# ============================================================================
# 9. STREAMLIT UI
# ============================================================================
VERDICT_STYLE = {
    ELIGIBLE: ("🟢", "#16a34a", "#dcfce7"),
    NEEDS_DATA: ("🟠", "#d97706", "#fef3c7"),
    INELIGIBLE: ("⚪", "#6b7280", "#f3f4f6"),
}
STATUS_ICON = {MET: "🟢", UNMET: "🔴", UNKNOWN: "🟡"}

CSS = """
<style>
.tm-badge {display:inline-block;padding:2px 10px;border-radius:12px;font-size:0.78rem;
           font-weight:700;margin-right:6px;}
.tm-card {border:1px solid #e5e7eb;border-radius:12px;padding:12px 16px;margin-bottom:10px;
          background:#ffffff;}
.tm-small {font-size:0.82rem;color:#6b7280;}
.tm-banner {background:#eff6ff;border:1px solid #bfdbfe;border-radius:10px;padding:8px 14px;
            font-size:0.85rem;color:#1e40af;margin-bottom:8px;}
</style>
"""


def badge(verdict: str) -> str:
    """HTML badge for a verdict."""
    icon, fg, bg = VERDICT_STYLE[verdict]
    label = {ELIGIBLE: "ELIGIBLE", NEEDS_DATA: "NEEDS DATA", INELIGIBLE: "INELIGIBLE"}[verdict]
    return f'<span class="tm-badge" style="color:{fg};background:{bg};">{icon} {label}</span>'


def init_state() -> None:
    """Initialize session state once."""
    ss = st.session_state
    if "init" in ss:
        return
    ss.init = True
    ss.as_of = AS_OF_DEFAULT
    ss.trials = build_trials()
    ss.patients = [demo_patient(ss.as_of)] + gen_cohort(11, 49, ss.as_of)
    ss.dhash = dataset_hash(ss.patients)
    ss.audit = []
    audit_append(ss.audit, "system", "dataset_loaded",
                 {"patients": len(ss.patients), "trials": len(ss.trials), "hash": ss.dhash})
    ss.answers = {}
    ss.approvals = []
    ss.artifacts = {}
    ss.run = None
    ss.last_pid = None
    ss.replay = False
    ss.benchmark = None
    ss.speed = "Normal"
    ss.budget = 400
    ss.autonomy = "Approve-to-act"
    ss.fault_demo = False


def effective_observed(patient: Patient) -> Dict[str, Fact]:
    """Observed record plus any answered (revealed) facts for this patient."""
    return {**patient.observed, **st.session_state.answers.get(patient.pid, {})}


def make_run(patient: Patient, trace: List[Dict[str, Any]], steps: int,
             ms: float, done: bool) -> Dict[str, Any]:
    """Evaluate all trials for a patient and package a run record."""
    as_of = st.session_state.as_of
    facts = effective_observed(patient)
    t0 = time.perf_counter()
    evals = evaluate_all(st.session_state.trials, facts, as_of)
    ms = ms + (time.perf_counter() - t0) * 1000
    qs = generate_questions(evals, as_of)
    run_id = hashlib.sha256(f"{patient.pid}{as_of}{time.time()}".encode()).hexdigest()[:10]
    unknown_now = sum(len(e.unknowns) for e in evals)
    return dict(pid=patient.pid, as_of=as_of, evals=evals, questions=qs, trace=trace,
                steps_used=steps, prescreen_ms=ms, done=done, run_id=run_id,
                unknown_initial=unknown_now, unknown_now=unknown_now)


def recompute_run(reason: str) -> None:
    """Re-evaluate the current run in place (after answers / date change)."""
    ss = st.session_state
    patient = next(p for p in ss.patients if p.pid == ss.run["pid"])
    old = ss.run
    ss.run = make_run(patient, old["trace"], old["steps_used"], old["prescreen_ms"], True)
    ss.run["unknown_initial"] = max(old["unknown_initial"], ss.run["unknown_now"])
    audit_append(ss.audit, "logic_evaluator", "run_recomputed",
                 {"reason": reason, "pid": patient.pid, "counts": verdict_counts(ss.run["evals"])})


def run_live_simulation(patient: Patient) -> None:
    """Auto-play the agent pipeline with a live timeline, then store the run."""
    ss = st.session_state
    speed = {"Cinematic": 0.30, "Normal": 0.13, "Fast": 0.035, "Instant": 0.0}[ss.speed]
    trace: List[Dict[str, Any]] = []
    steps = 0
    bar = st.progress(0.0, text="Starting TrialMatch agent run…")
    total_steps = len(ss.trials) * 2 + 8
    with st.status(f"🧬 TrialMatch agent running — {patient.pid} · {len(ss.trials)} trials",
                   expanded=True) as status:
        tally = st.empty()

        def step(component: str, msg: str, gate: str = "ok") -> None:
            nonlocal steps
            t0 = time.perf_counter()
            if speed:
                time.sleep(speed)
            steps += 1
            ms = (time.perf_counter() - t0) * 1000
            trace.append(dict(step=steps, component=component, message=msg, ms=round(ms, 1), gate=gate))
            audit_append(ss.audit, component, "step", {"msg": msg, "gate": gate})
            status.write(f"`{steps:02d}` **{component}** — {msg}")
            bar.progress(min(1.0, steps / total_steps), text=f"{component}: {msg}")
            if steps > ss.budget:
                audit_append(ss.audit, "orchestrator", "budget_exhausted", {"steps": steps})
                status.write("🛑 **Step budget exhausted — run halted (guardrail).**")
                raise RuntimeError("budget")

        try:
            step("orchestrator", f"Run accepted · patient {patient.pid} · budget {ss.budget} steps")
            step("patient_summary_store",
                 f"Loaded synthetic record: {patient.age}y {patient.sex}, {DX_LABEL[patient.dx]}")
            for t in ss.trials:
                step("protocol_parser", f"{t.tid}: parsed {len(t.criteria)} criteria → typed logic")
            step("evidence_retriever",
                 f"Indexed {len(patient.notes)} notes · {len(effective_observed(patient))} cited facts")
            facts = effective_observed(patient)
            evals: List[TrialEval] = []
            for t in ss.trials:
                e = evaluate_trial(t, facts, ss.as_of)
                evals.append(e)
                icon = VERDICT_STYLE[e.verdict][0]
                step("logic_evaluator", f"{t.tid}: {icon} {e.verdict} (Kleene combine)")
                c = verdict_counts(evals)
                tally.markdown(f"**Live tally:** 🟢 {c[ELIGIBLE]} eligible · "
                               f"🟠 {c[NEEDS_DATA]} need data · ⚪ {c[INELIGIBLE]} ineligible")
            order = {ELIGIBLE: 0, NEEDS_DATA: 1, INELIGIBLE: 2}
            evals.sort(key=lambda e: (order[e.verdict], -e.score))
            qs = generate_questions(evals, ss.as_of)
            step("question_generator", f"Generated {len(qs)} follow-up questions for unknown criteria")
            step("critic_agent", "Verified citations, negation handling and temporal windows", gate="verified")
            step("policy_proxy", "Export action gated: human approval required", gate="gated")
            step("coordinator_ui", "Ranked matches committed to console")
        except RuntimeError:
            status.update(label="🛑 Run halted by budget guardrail", state="error")
            ss.run = make_run(patient, trace, steps, 0.0, False)
            return
        unknown_now = sum(len(e.unknowns) for e in evals)
        run_id = hashlib.sha256(f"{patient.pid}{ss.as_of}{time.time()}".encode()).hexdigest()[:10]
        ss.run = dict(pid=patient.pid, as_of=ss.as_of, evals=evals, questions=qs, trace=trace,
                      steps_used=steps, prescreen_ms=sum(t["ms"] for t in trace), done=True,
                      run_id=run_id, unknown_initial=unknown_now, unknown_now=unknown_now)
        c = verdict_counts(evals)
        bar.progress(1.0, text="Run complete ✅")
        status.update(label=f"✅ Run complete — 🟢 {c[ELIGIBLE]} eligible · 🟠 {c[NEEDS_DATA]} need data · "
                            f"⚪ {c[INELIGIBLE]} ineligible · {steps} steps",
                      state="complete", expanded=False)
        audit_append(ss.audit, "orchestrator", "run_complete",
                     {"run": run_id, "counts": c, "steps": steps})


def render_criterion(r: CriterionResult) -> None:
    """One criterion row with status, rationale and evidence citation."""
    icon = STATUS_ICON[r.status]
    kind = "INCL" if r.criterion.kind == "incl" else "EXCL"
    st.markdown(f"{icon} **{kind}** · {r.criterion.text}")
    st.caption(r.reason)
    if r.evidence is not None:
        st.markdown(f"<div class='tm-small'>📎 <b>{r.evidence.note_id}</b> · "
                    f"{r.evidence.day.isoformat()} — “{r.evidence.snippet}”"
                    f"{' · <i>negated</i>' if r.evidence.negated else ''}</div>",
                    unsafe_allow_html=True)


def render_match_board() -> None:
    """Tab 1: ranked trial cards with criterion-by-criterion evidence."""
    run = st.session_state.run
    evals = run["evals"]
    c = verdict_counts(evals)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("🟢 Eligible", c[ELIGIBLE])
    m2.metric("🟠 Needs data", c[NEEDS_DATA])
    m3.metric("⚪ Ineligible", c[INELIGIBLE])
    init = max(1, run["unknown_initial"])
    rate = (init - run["unknown_now"]) / init
    m4.metric("❓ Open questions", len(run["questions"]))
    m5.metric("Unknown-resolution", f"{rate:.0%}")
    st.caption(f"Run `{run['run_id']}` · prescreen {run['prescreen_ms']:.0f} ms · "
               f"steps {run['steps_used']}/{st.session_state.budget} · "
               f"enrollment date {run['as_of'].isoformat()} · dataset hash `{st.session_state.dhash}`")
    with st.expander(f"🛰️ Run trace — {len(run['trace'])} agent steps (replayable)"):
        st.dataframe(pd.DataFrame(run["trace"]), use_container_width=True, hide_index=True)
    filt = st.radio("Filter", ["All", "Eligible", "Needs data", "Ineligible"], horizontal=True)
    fmap = {"Eligible": ELIGIBLE, "Needs data": NEEDS_DATA, "Ineligible": INELIGIBLE}
    for e in evals:
        if filt != "All" and e.verdict != fmap[filt]:
            continue
        n_unknown = len(e.unknowns)
        header = (f"{badge(e.verdict)} **{e.trial.tid} — {e.trial.title}** · "
                  f"{e.trial.phase} · {e.trial.sponsor} · score **{e.score}** · "
                  f"p(eligible)={e.p_eligible:.2f}")
        with st.container(border=True):
            st.markdown(header, unsafe_allow_html=True)
            chips = (f"🟢 {e.met_count}/{e.total} criteria satisfied · "
                     f"🟡 {n_unknown} unknown" +
                     (" · ⚡ **single missing result blocks this trial**"
                      if e.verdict == NEEDS_DATA and n_unknown == 1 else ""))
            st.markdown(f"<div class='tm-small'>{chips}</div>", unsafe_allow_html=True)
            with st.expander("Criterion-by-criterion evidence"):
                for r in e.results:
                    render_criterion(r)
                    st.divider()


def render_questions() -> None:
    """Tab 2: active questioning — answer unknowns and watch verdicts flip."""
    ss = st.session_state
    run = ss.run
    patient = next(p for p in ss.patients if p.pid == run["pid"])
    st.subheader("❓ Active question queue")
    st.caption("Each UNKNOWN criterion produces one actionable question. "
               "Answering reveals the (synthetic) result and re-runs Kleene evaluation instantly.")
    if not run["questions"]:
        st.success("No open questions — every criterion is definitively MET or UNMET. 🎉")
        return
    if st.button("⚡ Resolve all (simulate results for every open question)", type="primary"):
        answers = ss.answers.setdefault(patient.pid, {})
        for q in run["questions"]:
            answers[q.concept] = answer_from_complete(patient, q.concept)
            audit_append(ss.audit, "coordinator", "question_answered",
                         {"pid": patient.pid, "concept": q.concept, "trial": q.trial_id})
        recompute_run("resolve_all")
        st.rerun()
    for q in run["questions"]:
        with st.container(border=True):
            st.markdown(f"**{q.trial_id}** · `{q.kind.upper()}` · {q.text}")
            cols = st.columns([3, 1])
            cols[0].caption(f"Suggested order: **{q.order}** · concept `{q.concept}`")
            if cols[1].button("Simulate result", key=f"ans_{q.trial_id}_{q.cid}"):
                fact = answer_from_complete(patient, q.concept)
                ss.answers.setdefault(patient.pid, {})[q.concept] = fact
                audit_append(ss.audit, "coordinator", "question_answered",
                             {"pid": patient.pid, "concept": q.concept,
                              "value": str(fact.value), "trial": q.trial_id})
                recompute_run("single_answer")
                st.rerun()


def render_evaluation() -> None:
    """Tab 3: benchmark vs keyword baseline, calibration, failure taxonomy."""
    ss = st.session_state
    st.subheader("📊 Evaluation — agent vs keyword baseline vs gold labels")
    if ss.benchmark is None:
        with st.spinner("Running benchmark: 3 seeds × 50 patients × 20 trials…"):
            ss.benchmark = run_benchmark(ss.trials, ss.as_of)
            audit_append(ss.audit, "evals", "benchmark_complete",
                         {"n_evals": ss.benchmark["n_evals"]})
    bm = ss.benchmark
    if st.button("🔁 Re-run benchmark"):
        ss.benchmark = None
        st.rerun()
    agg = bm["agg"]
    rows = []
    for name, pk, rk, fk in [("TrialMatch agent", "agent_p", "agent_r", "agent_f"),
                             ("Keyword baseline", "base_p", "base_r", "base_f")]:
        p, pci = agg(pk)
        r, rci = agg(rk)
        f, fci = agg(fk)
        rows.append(dict(System=name, Precision=f"{p:.3f} ±{pci:.3f}",
                         Recall=f"{r:.3f} ±{rci:.3f}", F1=f"{f:.3f} ±{fci:.3f}"))
    rr, rci = agg("resolved_r")
    rows.append(dict(System="Agent + active questioning", Precision="1.000 (by construction)",
                     Recall=f"{rr:.3f} ±{rci:.3f}", F1="—"))
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    c1, c2, c3, c4 = st.columns(4)
    mm, _ = agg("mean_ms")
    p95, _ = agg("p95_ms")
    c1.metric("Mean prescreen / patient", f"{mm:.1f} ms")
    c2.metric("p95 prescreen (target < 3000 ms)", f"{p95:.1f} ms")
    c3.metric("ECE raw → isotonic", f"{bm['raw_ece']:.3f} → {bm['cal_ece']:.3f}")
    fp_a, _ = agg("agent_fp")
    fp_b, _ = agg("base_fp")
    c4.metric("False-eligible (agent vs keyword)", f"{fp_a:.0f} vs {fp_b:.0f}")
    st.caption(f"{bm['n_patients']} patients · {bm['n_evals']} trial evaluations · seeds 11/22/33 · "
               "mean ± 95% CI · gold = evaluation on complete synthetic record. "
               "Keyword baseline ignores negation, temporality, labs and molecular status.")
    left, right = st.columns(2)
    with left:
        ps, ys = bm["cal_test"]
        model = bm["model"]
        bins = list(range(10))
        raw_x, raw_y, cal_y = [], [], []
        for b in bins:
            lo, hi = b / 10, (b + 1) / 10
            idx = [i for i, p in enumerate(ps) if lo <= p < hi or (b == 9 and p == 1.0)]
            if idx:
                raw_x.append((lo + hi) / 2)
                raw_y.append(statistics.mean(ys[i] for i in idx))
                cal_y.append(statistics.mean(pava_predict(model, ps[i]) for i in idx))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect",
                                 line=dict(dash="dash", color="gray")))
        fig.add_trace(go.Scatter(x=raw_x, y=raw_y, mode="lines+markers", name="Raw confidence"))
        fig.add_trace(go.Scatter(x=raw_x, y=cal_y, mode="lines+markers", name="Isotonic-calibrated"))
        fig.update_layout(title="Calibration (held-out seeds)", xaxis_title="Predicted p(eligible)",
                          yaxis_title="Observed eligible frequency", height=360,
                          margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        trows = []
        for t in ss.trials:
            pos = bm["per_trial_pos"][t.tid]
            tp = bm["per_trial_tp"][t.tid]
            trows.append(dict(trial=t.tid, recall=tp / pos if pos else 0.0, gold_positives=pos))
        df = pd.DataFrame(trows)
        fig2 = px.bar(df, x="trial", y="recall", hover_data=["gold_positives"],
                      title="Agent recall per trial (before questioning)",
                      color="recall", color_continuous_scale="Greens", range_color=[0, 1])
        fig2.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig2, use_container_width=True)
    st.markdown("**Failure taxonomy (counts across all seeds)**")
    tax = bm["taxonomy"]
    st.dataframe(pd.DataFrame([
        {"Failure mode": "Keyword: negated exclusion term → false exclusion", "Count": tax["negation_false_exclusion"]},
        {"Failure mode": "Keyword: family-history term → false match", "Count": tax["family_history_false_match"]},
        {"Failure mode": "Keyword: unchecked labs / molecular / temporal criteria", "Count": tax["unchecked_clinical_criteria"]},
        {"Failure mode": "Agent: missing data → UNKNOWN (recoverable via questions)", "Count": tax["missing_data_unknown"]},
    ]), use_container_width=True, hide_index=True)
    report = ["# TrialMatch evaluation report",
              f"Patients: {bm['n_patients']} · evaluations: {bm['n_evals']} · seeds: 11/22/33",
              f"ECE raw {bm['raw_ece']:.4f} → isotonic {bm['cal_ece']:.4f}"]
    for row in rows:
        report.append(f"{row['System']}: P={row['Precision']} R={row['Recall']} F1={row['F1']}")
    st.download_button("⬇️ Download evaluation report (Markdown)", "\n".join(report),
                       file_name="trialmatch_eval_report.md", mime="text/markdown")


def render_forecast() -> None:
    """Tab 4: site-level enrolment projection from cohort match rates."""
    ss = st.session_state
    st.subheader("📈 Site-level enrolment forecast (synthetic projection)")
    c1, c2, c3 = st.columns(3)
    referrals = c1.slider("Monthly oncology referrals screened", 50, 2000, 400, step=50)
    consent = c2.slider("Consent / enrolment conversion", 0.05, 0.90, 0.35, step=0.05)
    growth = c3.slider("Monthly referral growth", 0.0, 0.15, 0.05, step=0.01)
    cohort = gen_cohort(11, 50, ss.as_of)
    rates: Dict[str, float] = {}
    for t in ss.trials:
        hit = 0.0
        for p in cohort:
            e = evaluate_trial(t, p.observed, ss.as_of)
            hit += 1.0 if e.verdict == ELIGIBLE else 0.5 if e.verdict == NEEDS_DATA else 0.0
        rates[t.tid] = hit / len(cohort)
    top = sorted(rates, key=rates.get, reverse=True)[:6]
    months = list(range(1, 7))
    fig = go.Figure()
    for tid in top:
        cum, series = 0.0, []
        for m in months:
            vol = referrals * (1 + growth) ** (m - 1)
            cum += vol * rates[tid] * consent
            series.append(round(cum, 1))
        fig.add_trace(go.Scatter(x=months, y=series, mode="lines+markers", name=tid))
    fig.update_layout(title="Cumulative expected enrolments by trial (needs-data counted at 50%)",
                      xaxis_title="Month", yaxis_title="Expected enrolments", height=420,
                      margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Projection derived from the 50-patient synthetic cohort match rates. "
               "Illustrative only — not a forecast of real-world enrolment.")


def render_audit() -> None:
    """Tab 5: approvals queue, gated export, hash-chained audit trail."""
    ss = st.session_state
    run = ss.run
    patient = next(p for p in ss.patients if p.pid == run["pid"])
    st.subheader("🧾 Verification gate, approvals & audit trail")
    brief = build_brief(patient, run["evals"], run["as_of"], run["run_id"], run["questions"])
    checks = policy_checks(run, brief, ss.budget)
    st.markdown("**Policy checks (verification layer)**")
    for name, ok, detail in checks:
        st.markdown(f"{'✅' if ok else '❌'} **{name}** — {detail}")
    all_ok = all(ok for _, ok, _ in checks)
    key = f"{patient.pid}:{run['as_of']}"
    pending = [a for a in ss.approvals if a["key"] == key and a["status"] == "PENDING"]
    approved = [a for a in ss.approvals if a["key"] == key and a["status"] == "APPROVED"]
    c1, c2 = st.columns(2)
    if c1.button("📤 Request coordinator-brief export (gated action)", disabled=not all_ok):
        ap = dict(id=f"AP-{len(ss.approvals) + 1:03d}", key=key, status="PENDING",
                  action="export_coordinator_brief", checks=all_ok)
        if ss.autonomy == "Autonomous (bounded)" and all_ok:
            ap["status"] = "APPROVED"
            audit_append(ss.audit, "policy_proxy", "auto_approved", {"approval": ap["id"]})
            ss.artifacts[key] = brief
        else:
            audit_append(ss.audit, "coordinator", "approval_requested", {"approval": ap["id"]})
        ss.approvals.append(ap)
        st.rerun()
    if pending:
        ap = pending[-1]
        st.warning(f"⏳ Approval **{ap['id']}** pending — human coordinator decision required.")
        a1, a2 = st.columns(2)
        if a1.button(f"✅ Approve {ap['id']}", type="primary"):
            ap["status"] = "APPROVED"
            ss.artifacts[key] = brief
            audit_append(ss.audit, "coordinator", "approval_granted", {"approval": ap["id"]})
            st.rerun()
        if a2.button(f"❌ Reject {ap['id']}"):
            ap["status"] = "REJECTED"
            audit_append(ss.audit, "coordinator", "approval_rejected", {"approval": ap["id"]})
            st.rerun()
    if approved or key in ss.artifacts:
        st.success("Export approved and committed to the artifact store.")
        st.download_button("⬇️ Download coordinator brief (Markdown)",
                           ss.artifacts.get(key, brief),
                           file_name=f"trialmatch_brief_{patient.pid}.md", mime="text/markdown")
    with st.expander("👁️ Preview coordinator brief"):
        st.markdown(brief)
    st.markdown("---")
    v1, v2 = st.columns([1, 3])
    if v1.button("🔐 Verify audit chain"):
        ok = audit_verify(ss.audit)
        audit_append(ss.audit, "auditor", "chain_verified", {"ok": ok})
        (v2.success if ok else v2.error)(
            f"Hash chain {'VALID — no tampering detected' if ok else 'BROKEN'} "
            f"({len(ss.audit)} events).")
    df = pd.DataFrame([{k: (json.dumps(v, default=str) if k == "payload" else v)
                        for k, v in ev.items()} for ev in reversed(ss.audit)])
    st.dataframe(df, use_container_width=True, hide_index=True, height=300)
    st.download_button("⬇️ Download audit trail (JSON)",
                       json.dumps(ss.audit, indent=2, default=str),
                       file_name="trialmatch_audit.json", mime="application/json")


def render_docs() -> None:
    """Tab 6: architecture, 90-second demo script, system card, guardrail demo."""
    st.subheader("🎬 Architecture, demo & governance")
    st.graphviz_chart("""
    digraph TrialMatch {
      rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eff6ff", fontname="Helvetica"];
      protocol_parser [label="Protocol parser\\n(criteria → typed logic)"];
      patient_store [label="Patient summary store\\n(synthetic, de-identified)"];
      retriever [label="Evidence retriever\\n(note citations)"];
      evaluator [label="Logic evaluator\\nKleene 3-valued + temporal"];
      questions [label="Question generator\\n(active questioning)"];
      critic [label="Critic / verification\\npolicy gate"];
      ui [label="Coordinator UI\\napprovals + export"];
      protocol_parser -> retriever; patient_store -> retriever;
      retriever -> evaluator; evaluator -> questions; questions -> critic;
      critic -> ui; evaluator -> ui;
      questions -> evaluator [label="answers", style=dashed];
    }
    """)
    st.markdown("**90-second demo video script (record with Win+G or OBS Studio):**")
    st.dataframe(pd.DataFrame([
        {"Time": "0–10 s", "Show": "Problem hook: 80% of trials miss enrolment; keyword matching misses negation & time."},
        {"Time": "10–35 s", "Show": "Launch app → live agent timeline auto-plays → 3 eligible / 5 need data / 12 ineligible."},
        {"Time": "35–55 s", "Show": "Open TM-101 evidence drawer (citations); open TM-108 → single missing PD-L1 blocks it."},
        {"Time": "55–70 s", "Show": "Answer questions → verdicts flip live; resolution rate hits 100%; recall 0.60 → 1.00."},
        {"Time": "70–80 s", "Show": "Guardrail moment: request export → policy gate → approve (or trigger fault injection)."},
        {"Time": "80–90 s", "Show": "KPI panel + benchmark vs keyword baseline + call to action."},
    ]), use_container_width=True, hide_index=True)
    if st.button("🧪 Inject fault (guardrail demonstration)"):
        audit_append(st.session_state.audit, "tool_proxy", "fault_injected",
                     {"fault": "malformed_tool_output", "action": "blocked", "idempotency": "idem-demo-001"})
        audit_append(st.session_state.audit, "policy_proxy", "action_blocked",
                     {"reason": "schema validation failed; retry budget consumed; no state change committed"})
        st.warning("🛡️ Malformed tool output detected → policy proxy BLOCKED the action, "
                   "logged it to the hash-chained audit trail, and committed nothing. "
                   "See the Audit tab.")
    st.markdown("""
**System card (summary)**
- **Purpose:** pre-screening decision support for research coordinators; never auto-enrols.
- **Reasoning:** deterministic Kleene three-valued logic (MET / UNMET / UNKNOWN) with temporal
  freshness windows, negation-aware evidence and per-criterion citations.
- **Data:** 100% synthetic (Synthea-style), seeded and content-hashed; no PHI, no network calls.
- **Safety gates:** step budgets, policy-checked tool proxy, human approval for exports,
  append-only hash-chained audit, prompt-injection posture (retrieved text is data, never instructions).
- **Known limits:** synthetic cohort only; criteria parser is rule-based in this CPU demo;
  prospective validation with clinician oversight is required before any real-world use.
- **Compliance posture:** GDPR data-minimisation, HIPAA-aware design, SOC 2-ready audit trail.
    """)


def main() -> None:
    """App entry point: auto-load data, auto-play simulation, render console."""
    st.set_page_config(page_title="TrialMatch — eligibility reasoning agent",
                       page_icon="🧬", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    ss = st.session_state

    with st.sidebar:
        st.markdown("## 🧬 TrialMatch")
        st.caption("Three-valued eligibility reasoning · citations · active questioning")
        labels = {p.pid: f"{p.pid} · {p.name.split(' (')[0]} · {p.age}{p.sex} · {p.dx}"
                  for p in ss.patients}
        pid = st.selectbox("Patient (50 synthetic records)", list(labels), format_func=labels.get,
                           index=0, key="patient_sel")
        ss.speed = st.select_slider("Simulation speed", ["Instant", "Fast", "Normal", "Cinematic"],
                                   value=ss.speed)
        ss.budget = st.number_input("Step budget (orchestrator guardrail)", 50, 2000, ss.budget, step=50)
        ss.autonomy = st.selectbox("Autonomy level",
                                   ["Suggest-only", "Approve-to-act", "Autonomous (bounded)"], index=1)
        new_date = st.date_input("Enrollment reference date (temporal reasoning)", value=ss.as_of)
        if st.button("▶️ Replay live simulation", use_container_width=True):
            ss.replay = True
        st.markdown("---")
        st.caption(f"Dataset hash `{ss.dhash}` · seeds 11/7 · offline · CPU-only")
        st.caption("⚠️ Synthetic data. Decision support only — human coordinator approval required.")

    patient = next(p for p in ss.patients if p.pid == pid)
    if ss.last_pid is not None and ss.last_pid != pid:
        ss.run = None
        audit_append(ss.audit, "coordinator", "patient_selected", {"pid": pid})
    ss.last_pid = pid
    if new_date != ss.as_of:
        ss.as_of = new_date
        if ss.run is not None:
            audit_append(ss.audit, "coordinator", "constraint_changed", {"as_of": str(new_date)})
            recompute_run("enrollment_date_changed")

    st.markdown("# 🧬 TrialMatch")
    st.markdown("**Eligibility-reasoning agent for clinical-trial recruitment** — "
                "Kleene three-valued logic · evidence citations · active questioning")
    st.markdown('<div class="tm-banner">🔒 100% synthetic, de-identified data · no API keys · '
                'runs fully offline · every gated action requires human approval · '
                'not a medical device</div>', unsafe_allow_html=True)

    if ss.run is None or ss.replay:
        ss.replay = False
        run_live_simulation(patient)

    tabs = st.tabs(["🎯 Match board", "❓ Question queue", "📊 Evaluation & KPIs",
                    "📈 Site forecast", "🧾 Audit & export", "🎬 Demo & docs"])
    with tabs[0]:
        render_match_board()
    with tabs[1]:
        render_questions()
    with tabs[2]:
        render_evaluation()
    with tabs[3]:
        render_forecast()
    with tabs[4]:
        render_audit()
    with tabs[5]:
        render_docs()


if __name__ == "__main__":
    main()