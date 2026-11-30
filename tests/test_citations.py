from langchain_core.documents import Document
from src.rag_chain import extract_citations, verify_clinical_safety


def test_citation_must_match_source_and_page_together():
    docs = [Document(page_content="first", metadata={"source": "one.pdf", "page": 2}),
            Document(page_content="second", metadata={"source": "two.pdf", "page": 2})]
    result = extract_citations(docs, "Supported claim [Source: one.pdf, Page: 2]")
    assert [entry["source"] for entry in result] == ["one.pdf"]
    with_id = extract_citations(docs, "[Source: one.pdf, Page: 2, ID: one_p2_c1]")
    assert [entry["source"] for entry in with_id] == ["one.pdf"]
    assert extract_citations(docs, "No source cited") == []
    assert extract_citations(docs, "[Source: missing.pdf, Page: 2]") == []


def test_refusal_has_no_claim_of_perfect_safety():
    result = verify_clinical_safety("", "The information is not available.")
    assert result["fact_check_score"] is None
    assert "Zero-Hallucination" not in result["status"]


def test_real_guideline_pdf_text_retrieval_and_page_citation():
    from pathlib import Path
    import pytest
    from langchain_community.retrievers import BM25Retriever
    from src.document_loader import load_single_pdf
    from src.text_splitter import split_documents
    pdf = Path(__file__).resolve().parents[1] / 'data' / 'Hypertension WHO.pdf'
    if not pdf.exists():
        pytest.skip('WHO guideline PDF is not available locally')
    pages = load_single_pdf(pdf)
    assert pages
    chunks = split_documents(pages)
    retriever = BM25Retriever.from_documents(chunks)
    retriever.k = 4
    hits = retriever.invoke('hypertension blood pressure treatment')
    assert hits
    chosen = hits[0]
    assert chosen.metadata['source'] == pdf.name
    assert 1 <= chosen.metadata['page'] <= chosen.metadata['total_pages']
    citation = f"[Source: {pdf.name}, Page: {chosen.metadata['page']}]"
    matched = extract_citations(hits, citation)
    assert matched and matched[0]['page'] == chosen.metadata['page']
    assert matched[0]['snippet'] in chosen.page_content.replace('\n', ' ')
