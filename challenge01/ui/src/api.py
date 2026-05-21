"""FastAPI UI service for the book semantic search challenge.

Notes:
    The UI uses hybrid search instead of vector-only search.

    Context:
        Vector search works well for natural-language queries over book
        descriptions, but it is not ideal for exact metadata lookup. For example,
        searching for a title such as "午後の曳航" should return the matching book
        even if the embedding model does not place the Japanese title close to
        the English description.

    Decision:
        Combine Elasticsearch lexical search with kNN vector search in one
        request. Lexical search prioritizes exact title matches and metadata
        fields. Vector search handles semantic queries over embedded chunks.

    Trade-offs:
        Hybrid search gives a better user experience for both exact lookup and
        exploratory semantic search. The trade-off is that Elasticsearch _score
        is no longer a pure cosine similarity score, so the UI should treat it
        as a relevance score rather than a normalized 0-1 similarity value.
"""

import logging
import os
import traceback
from typing import Any

from elasticsearch import ApiError, ConnectionError, Elasticsearch, NotFoundError
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer


logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger("book-search-ui")

ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL", "http://elasticsearch:9200")
INDEX_NAME = os.getenv("INDEX_NAME", "documents")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
DEBUG_ERRORS = os.getenv("DEBUG_ERRORS", "false").lower() == "true"

SOURCE_FIELDS = [
    "doc_id",
    "chunk_id",
    "title",
    "chunk_text",
    "authors",
    "subjects",
]

MAX_VECTOR_CANDIDATES = 50

es = Elasticsearch(ELASTICSEARCH_URL)
model = SentenceTransformer(EMBEDDING_MODEL)
templates = Jinja2Templates(directory="src/templates")

app = FastAPI(title="Book Semantic Search", version="1.0.0")


class SearchHit(BaseModel):
    """Single search result returned by the UI API."""

    doc_id: str
    chunk_id: str
    title: str
    chunk_text: str
    authors: list[str]
    subjects: list[str]
    score: float


class SearchResponse(BaseModel):
    """Search response returned by the UI API."""

    query: str
    total: int
    hits: list[SearchHit]


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return a readable JSON error for unexpected server failures.

    Notes:
        Keeping this handler makes the demo easier to debug without exposing
        stack traces by default. DEBUG_ERRORS can be enabled locally when the UI
        needs deeper troubleshooting.
    """
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)

    payload: dict[str, Any] = {
        "error": "Internal server error",
        "detail": str(exc),
    }

    if DEBUG_ERRORS:
        payload["traceback"] = traceback.format_exc()

    return JSONResponse(status_code=500, content=payload)


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    """Serve the single-page search UI."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={},
    )


@app.get("/search", response_model=SearchResponse)
async def search(
    q: str = Query(..., min_length=1, description="Search query"),
    k: int = Query(default=5, ge=1, le=20, description="Number of results"),
) -> SearchResponse:
    """Run hybrid search over book chunks and metadata.

    Notes:
        The request combines two retrieval strategies:

        1. Lexical search:
           Exact title matches receive the strongest boost. This keeps metadata
           lookup reliable, especially for non-English titles and author names.

        2. Semantic search:
           The query is embedded with the same MiniLM model used by the
           processor. Elasticsearch kNN search then retrieves description chunks
           by meaning.

        Similarity filtering was intentionally removed from the UI deliverable.
        Once lexical and vector scores are combined, _score is a hybrid
        relevance score rather than a clean 0-1 similarity value. Keeping the API
        focused on hybrid ranking makes the demo simpler and avoids misleading
        filters.
    """
    logger.info("Search request: q=%r, k=%s", q, k)

    try:
        query_vector = model.encode(q).tolist()
        body = build_hybrid_search_body(q=q, k=k, query_vector=query_vector)

        logger.debug(
            "Search body prepared for q=%r with %d-vector embedding",
            q,
            len(query_vector),
        )

        response = es.search(index=INDEX_NAME, body=body)
        hits = response.get("hits", {}).get("hits", [])

        logger.info("Search completed: q=%r, hits=%d", q, len(hits))

        return SearchResponse(
            query=q,
            total=len(hits),
            hits=[to_search_hit(hit) for hit in hits],
        )

    except NotFoundError as exc:
        logger.exception("Index not found: %s", INDEX_NAME)
        raise HTTPException(
            status_code=404,
            detail=(
                f"Elasticsearch index '{INDEX_NAME}' was not found. "
                "Run the processor before using the UI."
            ),
        ) from exc

    except ConnectionError as exc:
        logger.exception("Elasticsearch connection failed")
        raise HTTPException(
            status_code=503,
            detail=f"Could not connect to Elasticsearch at {ELASTICSEARCH_URL}.",
        ) from exc

    except ApiError as exc:
        logger.exception("Elasticsearch API error")
        raise HTTPException(
            status_code=500,
            detail={
                "message": "Elasticsearch returned an API error.",
                "error": str(exc),
            },
        ) from exc


@app.get("/health")
async def health() -> dict[str, Any]:
    """Check Elasticsearch connectivity and index availability.

    Notes:
        The health endpoint checks more than container liveness. It confirms that
        Elasticsearch is reachable, the configured index exists, and the index
        has a retrievable document count. This helps distinguish UI failures
        from missing processor/indexing steps.
    """
    es_ok = es.ping()
    index_exists = False
    document_count = None

    if es_ok:
        try:
            index_exists = bool(es.indices.exists(index=INDEX_NAME))

            if index_exists:
                count_response = es.count(index=INDEX_NAME)
                document_count = count_response.get("count")

        except ApiError:
            logger.exception("Health check failed while reading index metadata")

    return {
        "status": "ok" if es_ok and index_exists else "degraded",
        "elasticsearch": "connected" if es_ok else "unreachable",
        "index": INDEX_NAME,
        "index_exists": index_exists,
        "document_count": document_count,
    }


def build_hybrid_search_body(q: str, k: int, query_vector: list[float]) -> dict[str, Any]:
    """Build the Elasticsearch request body for hybrid search.

    Notes:
        The lexical side favors exact title matches first, then broader metadata
        matches across title, authors, subjects, and all_text. The semantic side
        uses kNN over chunk embeddings.

        num_candidates is kept at least 50 to avoid an overly narrow ANN
        candidate pool when k is small. This gives better recall while keeping
        the demo responsive.
    """
    return {
        "size": k,
        "query": {
            "bool": {
                "should": [
                    {
                        "term": {
                            "title.keyword": {
                                "value": q,
                                "boost": 20,
                            }
                        }
                    },
                    {
                        "multi_match": {
                            "query": q,
                            "fields": [
                                "title^8",
                                "authors^5",
                                "subjects^3",
                                "all_text",
                            ],
                            "type": "best_fields",
                            "boost": 3,
                        }
                    },
                ],
                "minimum_should_match": 1,
            }
        },
        "knn": {
            "field": "embedding",
            "query_vector": query_vector,
            "k": k,
            "num_candidates": max(k * 10, MAX_VECTOR_CANDIDATES),
            "boost": 1,
        },
        "_source": SOURCE_FIELDS,
    }


def to_search_hit(hit: dict[str, Any]) -> SearchHit:
    """Convert an Elasticsearch hit into the UI response model."""
    source = hit.get("_source", {})

    return SearchHit(
        doc_id=source.get("doc_id", ""),
        chunk_id=source.get("chunk_id", ""),
        title=source.get("title", ""),
        chunk_text=source.get("chunk_text", ""),
        authors=source.get("authors", []),
        subjects=source.get("subjects", [])[:6],
        score=round(float(hit.get("_score") or 0.0), 4),
    )