"""
API routes — thin request/response layer only.
No business logic. No direct service calls.
All work is delegated to the injected pipeline.

Endpoints:
  POST /query        → QueryResponse       (backward-compatible)
  POST /query/rich   → RichQueryResponse   (structured, used by dashboard)
  GET  /health       → {"status": "ok"}
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status

from core.pipeline import Pipeline
from db.schemas import (
    Confidence, ConfidenceDetail, ContradictionSummary,
    QueryRequest, QueryResponse, RichQueryResponse, Verdict,
)
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


def _get_pipeline(request: Request) -> Pipeline:
    return request.app.state.pipeline


def _wrap_fallback(qr: QueryResponse) -> RichQueryResponse:
    """Convert a flat QueryResponse fallback into a minimal RichQueryResponse for the dashboard."""
    return RichQueryResponse(
        query="",
        interpreted_query="",
        final_answer=qr.claim,
        summary=qr.summary,
        confidence=ConfidenceDetail(
            label=Confidence.LOW,
            score=10,
            explanation=qr.summary,
        ),
        verdict=Verdict.WEAK,
        evidence_strength=qr.evidence_strength,
        evidence_cards=[],
        claim_links=[],
        contradiction=ContradictionSummary(
            has_conflict=False,
            support_count=0,
            oppose_count=0,
            neutral_count=0,
            explanation=qr.summary,
            scope_note="No evidence retrieved.",
        ),
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Submit a biomedical research query",
    description=(
        "Runs the full RAG pipeline and returns a flat evidence summary. "
        "Backward-compatible with v1."
    ),
)
async def query_endpoint(
    body: QueryRequest,
    pipeline: Pipeline = Depends(_get_pipeline),
) -> QueryResponse:
    logger.info(f"POST /query | query={body.query!r}")
    try:
        return await pipeline.run(body.query)
    except Exception as exc:
        logger.error(f"Unhandled pipeline error: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while processing your query.",
        )


@router.post(
    "/query/rich",
    response_model=RichQueryResponse,
    summary="Submit a query — returns full structured response",
    description=(
        "Returns a RichQueryResponse with evidence cards, claim links, "
        "contradiction summary, confidence detail, and evaluation scores. "
        "Used by the research dashboard."
    ),
)
async def query_rich_endpoint(
    body: QueryRequest,
    pipeline: Pipeline = Depends(_get_pipeline),
) -> RichQueryResponse:
    logger.info(f"POST /query/rich | query={body.query!r}")
    try:
        result = await pipeline.run_rich(body.query)
        if not isinstance(result, RichQueryResponse):
            # Fallback response — wrap it so dashboard always gets valid structure
            return _wrap_fallback(result)
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Unhandled pipeline error: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred while processing your query.",
        )


@router.get("/paper/{pmid}", summary="Fetch full paper abstract by PMID")
async def get_paper(pmid: str) -> dict:
    """
    Returns full paper metadata from PubMed by PMID.
    Used by the dashboard paper reader — no redirect, no download.
    """
    import httpx
    EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    from xml.etree import ElementTree as ET
    from app.config import get_settings
    settings = get_settings()
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(EFETCH_URL, params={
                "db": "pubmed", "id": pmid,
                "retmode": "xml", "rettype": "abstract",
                "email": settings.PUBMED_EMAIL,
            })
            resp.raise_for_status()
        root = ET.fromstring(resp.text)
        article = root.find(".//PubmedArticle")
        if article is None:
            raise HTTPException(status_code=404, detail="Paper not found")

        def _text(path):
            el = article.find(path)
            return (el.text or "").strip() if el is not None else ""

        title = _text(".//ArticleTitle")
        abstract_parts = [el.text or "" for el in article.findall(".//AbstractText")]
        abstract = " ".join(abstract_parts).strip()
        journal = _text(".//Journal/Title")
        year = _text(".//PubDate/Year") or _text(".//PubDate/MedlineDate")[:4]
        authors = [
            f"{_text('.//LastName') or ''} {_text('.//ForeName') or ''}".strip()
            for a in article.findall(".//Author")
            if a.find(".//LastName") is not None
        ]
        # Re-extract per author properly
        authors = []
        for a in article.findall(".//Author"):
            ln = a.find("LastName")
            fn = a.find("ForeName")
            if ln is not None:
                authors.append(f"{ln.text or ''} {fn.text if fn is not None else ''}".strip())
        doi_el = article.find(".//ArticleId[@IdType='doi']")
        doi = doi_el.text.strip() if doi_el is not None else ""
        return {
            "pmid": pmid, "title": title, "abstract": abstract,
            "journal": journal, "year": year,
            "authors": authors[:8], "doi": doi,
            "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"Paper fetch failed for PMID {pmid}: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/health", summary="Health check")
async def health() -> dict:
    return {"status": "ok"}
