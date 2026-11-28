"""Fixes from the review of a real 1,589-page file, and the original-page viewer."""

import pytest
from fastapi.testclient import TestClient

from ime_copilot import api
from ime_copilot.case_summary import clean_diagnoses
from ime_copilot.catalog import catalog_views
from ime_copilot.config import Settings
from ime_copilot.extract.demographics import extract_case_details
from ime_copilot.extract.questions import is_admin_instruction
from ime_copilot.pipeline import process_case
from ime_copilot.rag.cpt import category
from ime_copilot.rag.qa import _resolve_passage_markers
from ime_copilot.schemas import Citation, Page, ServiceRow
from ime_copilot.storage import get_storage
from ime_copilot.synthetic import build_case


def test_fact_markers_above_99_are_resolved():
    page = Page(page_no=9, text="Most recent report of constant 5/10 low back pain on 10/26/2026.")
    facts = [{"text": f"fact {i}", "sources": []} for i in range(1, 109)]
    facts.append({"text": "Encounter 2026-10-26 pain 5/10", "sources": [(9, "constant 5/10 low back pain")]})
    text, sources, bad = _resolve_passage_markers("Pain is 5/10 [F109]. Earlier visits [8, F53, F101].", [], {9: page}, facts)
    assert "[" not in text and "(p. 9)" in text and sources[0].page == 9
    assert bad == 1                                        # [8]: there are no passages here


def test_strapping_is_not_surgery():
    assert category("29200")[0].startswith("Casting") and category("64450")[0] == "Nerve block injection"
    assert category("63030")[0] == "Surgery / procedure"


def test_dictation_instructions_are_not_referral_questions():
    for t in ["To log in press 44#, enter the Case Number and press #.", "Listen to features or press 2 to begin dictating.",
              "Please identify yourself and spell your first and last name",
              "In the introductory paragraph, please spell the patient's first and last name"]:
        assert is_admin_instruction(t)
    assert not is_admin_instruction("Has the claimant reached maximum medical improvement?")


def test_icd_codes_are_joined_cleaned_and_listed_once():
    rows = [{"code": "S13", "description": " . 4XXA (A) Sprain of ligaments of cervical spine, initial encounter",
             "page_no": 1128, "first_seen_date": None},
            {"code": "S13.4XXA", "description": "(A) Sprain of ligaments of cervical spine", "page_no": 1165, "first_seen_date": None},
            {"code": "M50.20", "description": "], [ICD-9: 722.0], [SNOMED: 240215009]", "page_no": 1324, "first_seen_date": None},
            {"code": "N83.201", "description": "$1,471.00", "page_no": 1545, "first_seen_date": "2024-08-16"}]
    out = {d["code"]: d for d in clean_diagnoses(rows)}
    assert out["S13.4XXA"]["pages"] == [1128, 1165]
    assert out["S13.4XXA"]["description"] == "Sprain of ligaments of cervical spine, initial encounter"
    assert out["M50.20"]["description"] == "" and out["N83.201"]["description"] == ""


def test_name_printed_twice_is_read_once():
    page = Page(page_no=1, text="Patient: Pat Example Pat Example   DOB: 01/02/1970")
    assert extract_case_details([page]).patient_name.value == "Pat Example"


def test_patient_never_listed_as_provider_and_name_variants_merge():
    def e(page, date, *names):
        return {"page": page, "doc_type": "office visit", "title": "", "date": date, "facility": "",
                "providers": [{"name": n, "role": "physician"} for n in names], "procedures": [], "imaging": [],
                "bill_lines": [], "pain": "", "note": ""}
    entries = {1: e(1, "2023-05-01", "Hellwig, Pat F"), 2: e(2, "2024-03-01", "Julius Aguas, MD"),
               3: e(3, "2024-04-01", "DR. AGUAS"), 4: e(4, "2023-01-10", "Julius Aguas, MD")}
    rows = [ServiceRow(date_of_service="2024-03-01", cpt="99213", units=1, billed_amount=100.0, provider="AGUAS, JULIUS",
                       citation=Citation(page_no=9, quote="99213 100.00"))]
    v = catalog_views(entries, rows, "2024-02-20", patient="Pat Hellwig")
    names = [p["name"] for p in v["providers"]]
    assert names == ["Julius Aguas, MD"]                                     # merged; patient left out
    aguas = v["providers"][0]
    assert aguas["visits"] == 3 and aguas["visits_since_injury"] == 2 and aguas["first_since_injury"] == "2024-03-01"
    assert v["billed_by"][0]["name"] == "Julius Aguas, MD" and v["date_of_injury"] == "2024-02-20"


def test_page_link_opens_the_original_page_image(tmp_path, monkeypatch):
    pdf, _ = build_case(tmp_path / "c")
    s = Settings(db_url=f"sqlite:///{tmp_path / 'v.db'}", ocr="pdftext", local_storage_dir=str(tmp_path / "blobs"),
                 index_dir=str(tmp_path / "index"))
    process_case(pdf, "view1", s, storage=get_storage(s), progress=False)
    monkeypatch.setattr(api, "settings", lambda: s)
    c = TestClient(api.app)
    r = c.get("/cases/view1/pages/3/image")
    if r.status_code == 503:
        pytest.skip("Poppler (pdftoppm) not installed")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:4] == b"\x89PNG"
    assert (tmp_path / "index" / "view1" / "page_images" / "00003.png").exists()     # cached
    assert c.get("/cases/nope/pages/1/image").status_code == 404
