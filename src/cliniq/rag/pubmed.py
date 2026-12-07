"""Expanded evidence corpus from PubMed abstracts (NCBI E-utilities).

The curated corpus (data/corpus/sources.json) has 30 hand-distilled passages:
high precision, but too small for retrieval quality to mean much. This
module builds a second, larger corpus for benchmarking retrieval at a scale
where ranking matters:

1. ``search``: one PubMed query per risk-factor topic (TOPIC_QUERIES); the
   matching PMIDs are frozen to data/corpus/pubmed_pmids.json (committed),
   so the corpus is reproducible even as PubMed's index changes.
2. ``fetch``: abstracts for the frozen PMIDs, saved to
   data/corpus/pubmed_abstracts.jsonl (gitignored: abstracts can be
   publisher-copyrighted, so they are re-fetched rather than redistributed,
   like the UCI dataset).
3. ``build``: each abstract section (BACKGROUND, RESULTS, ...) becomes a
   passage with full citation metadata; the curated passages are added, and
   the result is written to data/corpus/chunks_expanded.jsonl.

Requests identify the tool (tool=cliniq) and stay under NCBI's 3 requests
per second limit for clients without an API key. No email is sent.

Usage:
    python -m cliniq.rag.pubmed            # fetch frozen PMIDs (search first if none)
    python -m cliniq.rag.pubmed --refresh  # re-run the searches and re-freeze
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from cliniq.config import CORPUS_DIR
from cliniq.rag.retriever import load_chunks

log = logging.getLogger(__name__)

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PMIDS_PATH = CORPUS_DIR / "pubmed_pmids.json"
ABSTRACTS_PATH = CORPUS_DIR / "pubmed_abstracts.jsonl"
EXPANDED_CHUNKS_PATH = CORPUS_DIR / "chunks_expanded.jsonl"
PER_TOPIC = 25
MIN_PASSAGE_WORDS = 15
_REQUEST_GAP_S = 0.4  # <= 3 requests/second
_FILTER = " AND hasabstract AND english[lang]"

# One query per model driver (or driver family), so every driver the risk
# model can surface has literature to retrieve.
TOPIC_QUERIES: dict[str, str] = {
    "risk_factors": "diabetes mellitus AND patient readmission AND risk factors",
    "prior_utilization": "diabetes AND readmission AND (prior hospitalization OR previous admissions)",
    "emergency_visits": "diabetes AND readmission AND emergency department visits",
    "hba1c": "HbA1c AND hospital readmission AND diabetes",
    "insulin": "insulin AND hospital readmission AND diabetes",
    "length_of_stay": "length of stay AND 30-day readmission AND diabetes",
    "discharge_disposition": "(skilled nursing facility OR discharge disposition) AND readmission AND diabetes",
    "polypharmacy": "(polypharmacy OR number of medications) AND readmission AND diabetes",
    "comorbidity": "(comorbidity OR Charlson) AND readmission AND diabetes",
    "older_adults": "(older adults OR elderly) AND readmission AND diabetes",
    "follow_up": "(outpatient follow-up OR post-discharge follow-up) AND readmission AND diabetes",
    "heart_failure_kidney": "(heart failure OR chronic kidney disease) AND readmission AND diabetes",
    "against_medical_advice": "against medical advice AND hospital readmission",
    "medication_change": "(medication intensification OR treatment intensification) AND hospital discharge AND diabetes",
}


def _get(endpoint: str, params: dict[str, Any], session: requests.Session) -> requests.Response:
    time.sleep(_REQUEST_GAP_S)
    resp = session.get(f"{EUTILS}/{endpoint}", params={**params, "tool": "cliniq"}, timeout=60)
    resp.raise_for_status()
    return resp


def search(session: requests.Session, per_topic: int = PER_TOPIC) -> dict[str, Any]:
    topics = {}
    for topic, query in TOPIC_QUERIES.items():
        resp = _get(
            "esearch.fcgi",
            {"db": "pubmed", "term": query + _FILTER, "retmax": per_topic, "sort": "relevance", "retmode": "json"},
            session,
        )
        ids = resp.json()["esearchresult"]["idlist"]
        topics[topic] = {"query": query + _FILTER, "pmids": ids}
        log.info("%-24s %d PMIDs", topic, len(ids))
    return {"retrieved_at": datetime.now(UTC).date().isoformat(), "per_topic": per_topic, "topics": topics}


def _text(node: ET.Element | None) -> str:
    return re.sub(r"\s+", " ", "".join(node.itertext())).strip() if node is not None else ""


def _year(article: ET.Element) -> int | None:
    for path in ("Journal/JournalIssue/PubDate/Year", "ArticleDate/Year"):
        node = article.find(path)
        if node is not None and node.text and node.text.isdigit():
            return int(node.text)
    medline = article.find("Journal/JournalIssue/PubDate/MedlineDate")
    match = re.search(r"(19|20)\d\d", medline.text or "") if medline is not None else None
    return int(match.group(0)) if match else None


def _authors(article: ET.Element) -> str:
    names = []
    for a in article.findall("AuthorList/Author"):
        if a.find("CollectiveName") is not None:
            names.append(_text(a.find("CollectiveName")))
        elif a.find("LastName") is not None:
            names.append(f"{_text(a.find('LastName'))} {_text(a.find('Initials'))}".strip())
    if not names:
        return "Anonymous"
    return ", ".join(names[:3]) + (" et al." if len(names) > 3 else "")


def parse_efetch(xml_text: str) -> list[dict[str, Any]]:
    """Parse an efetch XML response into abstract records."""
    records = []
    for art in ET.fromstring(xml_text).iter("PubmedArticle"):
        citation = art.find("MedlineCitation")
        article = citation.find("Article") if citation is not None else None
        if citation is None or article is None:
            continue
        sections = [
            {"label": (node.get("Label") or node.get("NlmCategory") or "").upper(), "text": _text(node)}
            for node in article.findall("Abstract/AbstractText")
            if _text(node)
        ]
        if not sections:
            continue
        pmid = _text(citation.find("PMID"))
        records.append(
            {
                "pmid": pmid,
                "title": _text(article.find("ArticleTitle")).rstrip("."),
                "authors": _authors(article),
                "journal": _text(article.find("Journal/Title")),
                "year": _year(article),
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                "sections": sections,
            }
        )
    return records


def fetch(pmids: list[str], session: requests.Session, batch: int = 100) -> list[dict[str, Any]]:
    records = []
    for i in range(0, len(pmids), batch):
        resp = _get("efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids[i : i + batch]), "retmode": "xml"}, session)
        records += parse_efetch(resp.text)
    return records


_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def chunk_abstract(record: dict[str, Any], window: int = 3) -> list[dict[str, Any]]:
    """One passage per labeled abstract section; unlabeled abstracts are cut
    into windows of ``window`` sentences. Passages under MIN_PASSAGE_WORDS are
    dropped (section stubs such as "Not applicable.")."""
    pieces: list[tuple[str, str]] = []
    for s in record["sections"]:
        if s["label"]:
            pieces.append((s["label"], s["text"]))
        else:
            sentences = _SENTENCE_RE.split(s["text"])
            pieces += [("", " ".join(sentences[j : j + window])) for j in range(0, len(sentences), window)]
    chunks: list[dict[str, Any]] = []
    for label, text in pieces:
        if len(text.split()) < MIN_PASSAGE_WORDS:
            continue
        chunks.append(
            {
                "chunk_id": f"pmid{record['pmid']}_{len(chunks)}",
                "source_id": f"pmid{record['pmid']}",
                "title": record["title"],
                "authors": record["authors"],
                "year": record["year"],
                "url": record["url"],
                "source_type": "pubmed_abstract",
                "section": label,
                "text": text,
            }
        )
    return chunks


def build(abstracts: list[dict[str, Any]], curated_chunks_path: Path = CORPUS_DIR / "chunks.jsonl") -> list[dict]:
    curated = load_chunks(curated_chunks_path)
    seen: set[str] = set()
    pubmed_chunks = []
    for record in abstracts:
        if record["pmid"] in seen or record["year"] is None:
            continue
        seen.add(record["pmid"])
        pubmed_chunks += chunk_abstract(record)
    return curated + pubmed_chunks


def run(refresh: bool = False) -> list[dict]:
    session = requests.Session()
    if refresh or not PMIDS_PATH.exists():
        frozen = search(session)
        PMIDS_PATH.write_text(json.dumps(frozen, indent=2) + "\n")
        log.info("Froze PMIDs to %s", PMIDS_PATH)
    frozen = json.loads(PMIDS_PATH.read_text())
    pmids = list(dict.fromkeys(p for t in frozen["topics"].values() for p in t["pmids"]))
    abstracts = fetch(pmids, session)
    with open(ABSTRACTS_PATH, "w") as f:
        for r in abstracts:
            f.write(json.dumps(r) + "\n")
    chunks = build(abstracts)
    with open(EXPANDED_CHUNKS_PATH, "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    log.info(
        "%d frozen PMIDs -> %d abstracts -> %d passages (incl. %d curated) at %s",
        len(pmids),
        len(abstracts),
        len(chunks),
        sum(1 for c in chunks if c.get("source_type") != "pubmed_abstract"),
        EXPANDED_CHUNKS_PATH,
    )
    return chunks


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--refresh", action="store_true", help="re-run the PubMed searches and re-freeze the PMIDs")
    run(parser.parse_args().refresh)
