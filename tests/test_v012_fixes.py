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


def test_codes_on_itemized_bills_are_found_but_invoice_numbers_are_not():
    from ime_copilot.rag.cpt import find_code_mentions
    page = Page(page_no=1517, text="3/27/2024 J1885 Ketorolac tromethamine injection $21.00\n"
                                   "4/15/2024 20553 Inject trigger points, =/>3 $546.00\n"
                                   "10798 1/16/2025 Net 30 2/16/2025 $686.00")
    codes = {m.code for m in find_code_mentions([page], set())}
    assert codes == {"J1885", "20553"}


def test_model_codes_printed_on_used_pages_are_kept_and_pre_injury_codes_dropped(tmp_path):
    import json
    from ime_copilot.gateway import FakeProvider, Gateway
    from ime_copilot.rag.qa import CaseQA
    bill = Page(page_no=5, text="4/15/2024 Inject trigger points 20553 billed $546.00 for the neck pain injections\n"
                                "Trigger point injection note: injections helped the neck pain for a week.")
    old_visit = ServiceRow(date_of_service="2021-02-25", cpt="99214", units=1, billed_amount=274.0,
                           citation=Citation(page_no=6, quote="99214 274.00"))
    pages = [bill, Page(page_no=6, text="02/25/2021 99214 office visit 274.00 trigger point injection history")]

    def model(name, user):
        if "PASSAGES" not in user:
            return "{}"
        import re as _re
        n = _re.search(r"\[(\d+)\] \(p\. 5,", user).group(1)
        return json.dumps({"answer": f"Trigger point injections were given on 04/15/2024 [{n}].",
                           "cpt_codes": ["20553", "99214", "64999"]})
    gw = Gateway(Settings(provider="local", models={"answer": "m"}), provider=FakeProvider(model))
    qa = CaseQA(pages, [old_visit], gateway=gw, use_embeddings=False,
                details={"date_of_injury": {"value": "2024-02-20"}})
    r = qa.ask("What trigger point injections were given?")
    codes = {c.code for c in r.cpt_codes}
    assert "20553" in codes and "64999" not in codes
    assert not any("20553" in w for w in r.warnings) and any("64999" in w for w in r.warnings)


def test_itemized_statement_rows_are_read_and_copies_counted_once():
    from ime_copilot.extract.services import itemized_bill_lines
    from ime_copilot.extract.citations import quote_on_page
    from ime_copilot.rag.qa import case_facts
    stmt = ("5/29/2024 20553 Inject trigger points, =/>3 $546.00 5/29/2024 J1885 Ketorolac tromethamine injection $21.00 "
            "6/5/2024 99214-25 Office visit, est pat - 25 min $445.00\n"
            "7/3/2024 J1100 Dexamethasone sodium phosphate $10.00 712412024 99214-25 Office visit, est pat $445.00\n"
            "8/6/2024 20553 Inject trigger points, =/>3 $546.00")
    copy = Page(page_no=1518, text=stmt)
    pages = [Page(page_no=1515, text=stmt), copy]
    existing = [ServiceRow(date_of_service="2024-06-05", cpt="99214", units=1, billed_amount=445.0,
                           citation=Citation(page_no=9, quote="x"))]
    rows = itemized_bill_lines(pages, existing)
    got = sorted((r.date_of_service, r.cpt, r.billed_amount) for r in rows)
    assert got == [("2024-05-29", "20553", 546.0), ("2024-05-29", "J1885", 21.0),
                   ("2024-07-03", "J1100", 10.0), ("2024-08-06", "20553", 546.0)]   # OCR-broken date skipped
    assert all(r.citation.page_no == 1515 for r in rows)                            # second copy not counted
    assert all(quote_on_page(r.citation, {1515: pages[0]}) for r in rows)
    assert not any(r.cpt == "99214" for r in rows)                                  # already in the ledger
    facts = " ".join(f["text"] for f in case_facts(rows, {}))
    assert "Trigger point / tendon injection (CPT 20553): 2 dates of service" in facts


def test_fact_sheet_lists_every_date_of_a_treatment():
    from ime_copilot.rag.qa import case_facts
    dates = [f"2024-{m:02d}-{d:02d}" for m, d in [(3, 11), (3, 27), (4, 15), (4, 26), (5, 22), (5, 29), (6, 5),
                                                  (6, 13), (6, 24), (7, 3), (7, 24), (8, 6)]]
    rows = [ServiceRow(date_of_service=d, cpt="20553", units=1, billed_amount=546.0,
                       citation=Citation(page_no=1518, quote=f"{d} 20553 Inject trigger points $546.00")) for d in dates]
    text = next(f["text"] for f in case_facts(rows, {}) if f["text"].startswith("Trigger point"))
    assert "12 dates of service" in text and all(d in text for d in dates)


def test_billing_facts_give_totals_by_provider_after_injury_and_itemized_rows_get_a_provider():
    from ime_copilot.catalog import attribute_providers
    from ime_copilot.rag.qa import case_facts
    def row(d, code, amt, prov, page):
        return ServiceRow(date_of_service=d, cpt=code, units=1, billed_amount=amt, provider=prov,
                          citation=Citation(page_no=page, quote=f"{d} {code} ${amt:,.2f}"))
    rows = [row("2021-02-25", "99214", 274.0, "DOUGLAS FREEDBERG", 1512),
            row("2024-05-08", "62321", 24600.0, "Drew Hunter M.D.", 1327),
            row("2024-05-08", "01936", 6900.0, "Drew Hunter M.D.", 1327),
            row("2024-03-11", "20553", 546.0, None, 1517), row("2024-04-15", "20553", 546.0, None, 1517),
            row("2025-01-29", "72148", 1875.0, "VARTEVAN, ALYSHA", 1564)]
    rows = attribute_providers(rows, {1517: {"facility": "Precision Integrative Care", "providers": []}})
    assert {r.provider for r in rows if r.cpt == "20553"} == {"Precision Integrative Care"}
    facts = [f["text"] for f in case_facts(rows, {"date_of_injury": {"value": "2024-02-20",
                                                                     "citation": {"page_no": 1, "quote": "DOI 2/20/2024"}}})]
    total = next(t for t in facts if t.startswith("Billed from the date of injury"))
    assert "$34,467.00 on 5 lines" in total and "before the injury: $274.00 on 1 lines" in total
    by = next(t for t in facts if t.startswith("Billed by provider"))
    assert by.index("Drew Hunter M.D. $31,500.00 (2 lines)") < by.index("VARTEVAN, ALYSHA $1,875.00") \
        < by.index("Precision Integrative Care $1,092.00 (2 lines)")
    assert "FREEDBERG" not in by                                          # before the injury


def test_unnamed_bill_rows_take_a_known_name_printed_on_their_page_and_each_provider_cites_its_own_page():
    from ime_copilot.catalog import attribute_providers
    from ime_copilot.rag.qa import _resolve_passage_markers, case_facts
    def row(d, code, amt, prov, page):
        return ServiceRow(date_of_service=d, cpt=code, units=1, billed_amount=amt, provider=prov,
                          citation=Citation(page_no=page, quote=f"{d} {code} ${amt:,.2f}"))
    pages = {1517: Page(page_no=1517, text="PRECISION INTEGRATIVE CARE\nStatement\n3/11/2024 20553 Inject trigger points $546.00"),
             1525: Page(page_no=1525, text="Precision Integrative Care 5/8/2024 99204 $1,200.00"),
             1327: Page(page_no=1327, text="Drew Hunter M.D. 5/8/2024 62321 $24,600.00"),
             1600: Page(page_no=1600, text="Statement with no known name 3/1/2024 97110 $50.00")}
    rows = [row("2024-05-08", "99204", 1200.0, "Precision Integrative Care", 1525),
            row("2024-05-08", "62321", 24600.0, "Drew Hunter M.D.", 1327),
            row("2024-03-11", "20553", 546.0, None, 1517), row("2024-03-01", "97110", 50.0, None, 1600)]
    rows = attribute_providers(rows, {}, pages)
    assert [r.provider for r in rows] == ["Precision Integrative Care", "Drew Hunter M.D.",
                                         "Precision Integrative Care", None]
    facts = case_facts(rows, {"date_of_injury": {"value": "2024-02-20", "citation": {"page_no": 1, "quote": "DOI"}}})
    combined = next(i for i, f in enumerate(facts, 1) if f["text"].startswith("Billed by provider"))
    hunter = next(i for i, f in enumerate(facts, 1) if f["text"].startswith("Billing provider Drew Hunter"))
    assert facts[combined - 1]["sources"] == [] and "not named on the bill $50.00" in facts[combined - 1]["text"]
    text, sources, _ = _resolve_passage_markers(f"Hunter billed $24,600.00 [F{hunter}].", [], pages, facts)
    assert [s.page for s in sources] == [1327]


def test_cpt_table_counts_lines_from_the_injury_on_unless_asked_about_earlier_care():
    import json
    from ime_copilot.gateway import FakeProvider, Gateway
    from ime_copilot.rag.qa import CaseQA
    def row(d, amt, page):
        return ServiceRow(date_of_service=d, cpt="99203", units=1, billed_amount=amt,
                          citation=Citation(page_no=page, quote=f"{d} 99203 office visit ${amt:,.2f}"))
    pages = [Page(page_no=1, text="01/07/2018 99203 office visit $170.00 billed"),
             Page(page_no=2, text="02/21/2024 99203 office visit $175.00 billed after the accident")]
    services = [row("2018-01-07", 170.0, 1), row("2024-02-21", 175.0, 2)]

    def model(name, user):
        if "PASSAGES" not in user:
            return "{}"
        n = __import__("re").search(r"\[(\d+)\] \(p\. 2,", user).group(1)
        return json.dumps({"answer": f"An office visit was billed [{n}].", "cpt_codes": ["99203"]})
    gw = Gateway(Settings(provider="local", models={"answer": "m"}), provider=FakeProvider(model))
    qa = CaseQA(pages, services, gateway=gw, use_embeddings=False, details={"date_of_injury": {"value": "2024-02-20"}})
    after = {c.code: c for c in qa.ask("What office visits were billed?").cpt_codes}["99203"]
    assert after.billed_lines == 1 and after.billed_total == 175.0 and after.first_date == "2024-02-21"
    before = {c.code: c for c in qa.ask("What office visits were billed before the accident?").cpt_codes}["99203"]
    assert before.billed_lines == 2
