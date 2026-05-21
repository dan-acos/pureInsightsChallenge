"""Processor for the book semantic search challenge.

Notes:
    The processor indexes books at chunk level instead of book level.

    Context:
        The source dataset has one JSON file per book/work, but semantic search
        works better when embeddings represent focused passages. Long
        descriptions can contain multiple ideas, and embedding the whole text as
        one vector can blur the meaning.

    Decision:
        Split each description into sentence-based chunks and index one
        Elasticsearch document per chunk. Each chunk keeps the book metadata
        plus its own chunk_text and embedding.

    Trade-offs:
        Chunk-level indexing creates more Elasticsearch documents than source
        files, but it improves retrieval precision. The index count should be
        interpreted as the number of semantic chunks, not the number of books.

    Additional Notes:
        Unicode is preserved for display fields. Earlier ASCII-only cleaning
        removed titles/authors such as "午後の曳航" and "三島由紀夫". Elasticsearch
        can store Unicode safely, so the processor now removes control
        characters while preserving meaningful non-Latin text. This avoids
        misleading display behavior where valid non-Latin titles are silently
        erased.
"""

import json
import os
import re
import unicodedata
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from elasticsearch import Elasticsearch
from elasticsearch.helpers import BulkIndexError, bulk
from sentence_splitter import SentenceSplitter
from sentence_transformers import SentenceTransformer


ELASTICSEARCH_URL = os.getenv("ELASTICSEARCH_URL", "http://elasticsearch:9200")
INPUT_DIR = os.getenv("INPUT_DIR", "/app/input")
INDEX_NAME = os.getenv("INDEX_NAME", "documents")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

SOURCE_FIELDS = [
    "doc_id",
    "chunk_id",
    "title",
    "chunk_text",
    "authors",
    "subjects",
]

EMBEDDING_DIMS = 384
DEFAULT_K = 5
MIN_NUM_CANDIDATES = 50

model = SentenceTransformer(EMBEDDING_MODEL)

# Sentence Splitter
splitter = SentenceSplitter(language="en")


def create_index(es: Elasticsearch, index_name: str) -> None:
    """Create the Elasticsearch index if it does not exist.

    Notes:
        The mapping is strict on purpose. If the processor starts emitting a new
        field, Elasticsearch should reject the document instead of silently
        accepting inconsistent data.

        The embedding field uses dense_vector with 384 dimensions because
        all-MiniLM-L6-v2 outputs 384-dimensional vectors. Cosine similarity is
        used because text-embedding direction is more important than magnitude.

        The title.keyword subfield is included to support exact title lookup,
        including non-English titles, while the title itself remains searchable
        as analyzed text.
    """
    if es.indices.exists(index=index_name):
        print(f"Index already exists: {index_name}")
        return

    mapping = {
        "settings": {
            "number_of_replicas": 0,
            "analysis": {
                "normalizer": {
                    "lowercase_keyword": {
                        "type": "custom",
                        "filter": ["lowercase", "asciifolding"],
                    }
                },
                "analyzer": {
                    "folding_text": {
                        "tokenizer": "standard",
                        "filter": ["lowercase", "asciifolding"],
                    }
                },
            }
        },
        "mappings": {
            "dynamic": "strict",
            "properties": {
                "doc_id": {"type": "keyword"},
                "chunk_id": {"type": "keyword"},
                "title": {
                    "type": "text",
                    "analyzer": "folding_text",
                    "fields": {
                        "keyword": {
                            "type": "keyword",
                            "normalizer": "lowercase_keyword",
                            "ignore_above": 512,
                        }
                    },
                },
                "description": {
                    "type": "text",
                    "analyzer": "folding_text",
                },
                "chunk_text": {
                    "type": "text",
                    "analyzer": "folding_text",
                },
                "authors": {
                    "type": "keyword",
                    "normalizer": "lowercase_keyword",
                },
                "subjects": {
                    "type": "keyword",
                    "normalizer": "lowercase_keyword",
                },
                "language": {
                    "type": "keyword",
                    "normalizer": "lowercase_keyword",
                },
                "first_publish_year": {"type": "integer"},
                "openlibrary_url": {
                    "type": "keyword",
                    "ignore_above": 1024,
                },
                "all_text": {
                    "type": "text",
                    "analyzer": "folding_text",
                },
                "embedding": {
                    "type": "dense_vector",
                    "dims": EMBEDDING_DIMS,
                    "index": True,
                    "similarity": "cosine",
                },
            },
        },
    }

    es.indices.create(index=index_name, body=mapping)
    print(f"Created index: {index_name}")


def load_json_files(input_dir: str) -> Iterator[dict[str, Any]]:
    """Yield book JSON documents from the input directory.

    Notes:
        This loader validates by file content, not only by filename extension.
        The dataset contains mostly `.json` files, but relying only on the suffix
        can miss valid JSON documents if a filename is truncated or contains no
        extension. That is a subtle data-quality issue: the file may still be a
        valid source document even if the name does not end in `.json`.
        Unicode filenames are supported by pathlib and Docker/Linux filesystems,
        so names like "OL10215W_Мы.json" should be discovered and read normally.
    """

    input_path = Path(input_dir)

    if not input_path.exists():
        print(f"Input directory does not exist: {input_dir}")
        return

    if not input_path.is_dir():
        print(f"Input path is not a directory: {input_dir}")
        return

    paths = sorted(path for path in input_path.iterdir() if path.is_file())

    print(f"Discovered {len(paths)} files in {input_dir}")

    for path in paths:
        if path.name.startswith("."):
            print(f"Skipping hidden/system file: {path.name}")
            continue

        try:
            with path.open("r", encoding="utf-8") as file:
                document = json.load(file)

            if not isinstance(document, dict):
                print(f"Skipping non-object JSON file: {path.name}")
                continue

            yield {**document, "__file_name": path.name}

        except json.JSONDecodeError as exc:
            print(f"Skipping malformed JSON file: {path.name} ({exc})")

        except UnicodeDecodeError as exc:
            print(f"Skipping file with invalid UTF-8 content: {path.name} ({exc})")

        except OSError as exc:
            print(f"Skipping unreadable file: {path.name} ({exc})")


def split_into_chunks(text: str, max_sentences: int = 5) -> list[str]:
    """Split text into sentence-based chunks.

    Notes:
        Sentence-based chunking is a simple fit for this challenge because book
        descriptions are short and already prose-like. No overlap is used to keep
        the index smaller. A one-sentence overlap could reduce boundary loss, but
        it would create more documents and more embeddings to store.
    """
    sentences = splitter.split(text)
    chunks = []

    for i in range(0, len(sentences), max_sentences):
        chunk = " ".join(sentences[i:i + max_sentences]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def generate_embedding(text: str) -> list[float]:
    """Generate one embedding for a text string.

    Notes:
        The same model is used for indexing and querying. This is required
        because vectors are only comparable when they come from the same
        embedding space.
    """
    return model.encode(text).tolist()


def clean_text(value: Any) -> str:
    """Normalize text while preserving Unicode.

    This keeps display values such as "午後の曳航" and "三島由紀夫" instead of
    stripping them to empty strings. The function removes control characters and
    normalizes whitespace but does not force text into ASCII.
    """
    if value is None:
        return ""

    text = unicodedata.normalize("NFKC", str(value))
    text = "".join(
        char
        for char in text
        if char in ("\n", "\r", "\t")
        or not unicodedata.category(char).startswith("C")
    )

    return re.sub(r"\s+", " ", text).strip()


def ascii_fold(value: Any) -> str:
    """Return an ASCII-folded version of text when useful.

    This is useful for Latin accents - for example, "Littérature" becomes
    "Litterature". It should not be used for display fields because CJK text
    would be erased.
    """
    text = clean_text(value)
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def normalize_subject(value: Any) -> str:
    """Normalize a subject label while preserving meaningful Unicode."""
    original = clean_text(value)
    folded = ascii_fold(original)
    normalized = folded if folded else original

    return normalized.title()


def normalize_list(value: Any) -> list[str]:
    """Normalize a scalar or list field into a clean list of strings."""
    if value is None:
        return []

    if isinstance(value, str):
        value = [value]

    return [clean_text(item) for item in value if clean_text(item)]


def process_documents(document: dict[str, Any]) -> list[dict[str, Any]]:
    """Create chunk documents from one source book document.

    Notes:
        Each chunk becomes its own Elasticsearch document. This is why the final
        index count is higher than the input file count.

        Embeddings are generated in batch for all chunks from one book. This is
        faster than calling model.encode once per chunk and keeps the code simple
        enough for the challenge scope.
    """
    doc_id = clean_text(document.get("id"))
    description = clean_text(document.get("description"))

    if not doc_id or not description:
        raise ValueError("Document must contain at least 'id' and 'description'.")

    title = clean_text(document.get("title")) or f"Untitled {doc_id}"
    authors = normalize_list(document.get("authors"))
    language = normalize_list(document.get("language"))
    raw_subjects = document.get("subjects") or []
    subjects = [
        normalize_subject(subject)
        for subject in raw_subjects
        if clean_text(subject)
    ]

    first_publish_year = document.get("first_publish_year")
    openlibrary_url = clean_text(document.get("openlibrary_url"))

    all_text = clean_text(
        f"{title} {description} {' '.join(authors)} {' '.join(subjects)}"
    )

    chunks = split_into_chunks(description)

    if not chunks:
        return []

    embeddings = model.encode(chunks).tolist()

    result = []
    for index, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        result.append(
            {
                "doc_id": str(doc_id),
                "chunk_id": f"{doc_id}-{index}",
                "title": title,
                "description": description,
                "chunk_text": chunk,
                "authors": authors,
                "subjects": subjects,
                "language": language,
                "first_publish_year": first_publish_year,
                "openlibrary_url": openlibrary_url,
                "all_text": all_text,
                "embedding": embedding,
            }
        )

    return result


def index_documents(
    es: Elasticsearch,
    index_name: str,
    docs: Iterable[dict[str, Any]],
) -> None:
    """Index source documents into Elasticsearch using the bulk helper.

    Notes:
        bulk() is used instead of calling es.index repeatedly. This keeps network
        overhead low and makes the pipeline closer to a production-indexing job.
        The input is an iterable on purpose. load_json_files() now yields one
        source document at a time, and this function converts each source book
        into chunk documents only when bulk() asks for the next action.
        That gives us batching without accumulating all JSON files, all chunks,
        or all embeddings in memory. Elasticsearch still receives efficient bulk
        requests, while Python keeps a small memory footprint.
    """

    stats = {
        "source_documents": 0,
        "chunk_documents": 0,
        "skipped_documents": 0,
    }

    def generate_actions() -> Iterator[dict[str, Any]]:
        """Yield Elasticsearch bulk actions for processed chunk documents."""
        for document in docs:
            stats["source_documents"] += 1
            file_name = document.get("__file_name", "unknown file")

            try:
                built_docs = process_documents(document)
                if not built_docs:
                    stats["skipped_documents"] += 1
                    print(f"Skipping document with no chunks: {file_name}")
                    continue

                for doc in built_docs:
                    stats["chunk_documents"] += 1
                    yield {
                        "_index": index_name,
                        "_id": doc["chunk_id"],
                        "_source": doc,
                    }

            except ValueError as exc:
                stats["skipped_documents"] += 1
                print(f"Skipping invalid document from {file_name}: {exc}")

            except Exception as exc:
                stats["skipped_documents"] += 1
                print(f"Skipping document from {file_name} due to unexpected error: {exc}")

    try:
        success, failed = bulk(
            es.options(request_timeout=60),
            generate_actions(),
            chunk_size=500,
            raise_on_error=False,
        )

        print(
            "Indexing summary: "
            f"{stats['source_documents']} source documents read, "
            f"{stats['chunk_documents']} chunk documents generated, "
            f"{stats['skipped_documents']} source documents skipped."
        )
        print(f"Indexed {success} documents. Failed: {len(failed)}")

        for error in failed:
            print(f"  Failed doc: {error}")

    except BulkIndexError as e:
        print(f"Bulk indexing error: {e.errors}")
        raise


def semantic_search(
    es: Elasticsearch,
    index_name: str,
    query_text: str,
    k: int = DEFAULT_K,
) -> dict[str, Any]:
    """Run a semantic kNN search against indexed chunk embeddings.

    Notes:
        This function stays vector-only because it is used as a processor smoke
        test. The UI owns the hybrid search behavior, where lexical metadata
        lookup and semantic chunk retrieval are combined.
    """
    query_vector = generate_embedding(query_text)

    body = {
        "knn": {
            "field": "embedding",
            "query_vector": query_vector,
            "k": k,
            "num_candidates": max(k * 10, MIN_NUM_CANDIDATES),
        },
        "_source": SOURCE_FIELDS,
    }

    return es.search(index=index_name, body=body)


def print_search_results(query_text: str, response: dict[str, Any]) -> None:
    """Print semantic search results in a compact, readable format."""
    hits = response.get("hits", {}).get("hits", [])

    print(f"\n{'-' * 60}")
    print(f'Query : "{query_text}"')
    print(f"Results: {len(hits)} hits")
    print(f"{'-' * 60}")

    if not hits:
        print("  No results found.")
        return

    for index, hit in enumerate(hits, 1):
        source = hit.get("_source", {})
        score = float(hit.get("_score") or 0.0)

        print(f"\n  [{index}] Score: {score:.4f}")
        print(f"       Title   : {source.get('title', 'N/A')}")
        print(f"       Authors : {', '.join(source.get('authors', []))}")
        print(f"       Chunk   : {source.get('chunk_text', '')[:180]}...")
        print(f"       Subjects: {', '.join(source.get('subjects', [])[:4])}")


def main() -> None:
    """Run the indexing pipeline and print example semantic searches.

    Notes:
        I included several semantic search types in the UI to demonstrate how they perform:
            - Conceptual
            - Emotional tone
            - By theme
            - Abstract concept
            - Style
            - Cross-language concept
            - Moral
            - Structural
    """
    es = Elasticsearch(ELASTICSEARCH_URL)

    create_index(es, INDEX_NAME)

    documents = load_json_files(INPUT_DIR)
    index_documents(es, INDEX_NAME, documents)

    print("\nSemantic search examples")

    queries = [
        "a captain consumed by obsession and revenge at sea",
        "a young person discovering who they are in a confusing world",
        "the psychological cost of surviving a brutal war",
        "a society where the government controls every aspect of life",
        "a slow, meditative story about memory and lost time",
        "adventure on the open ocean with a dangerous creature",
        "a story about guilt, crime and the search for redemption",
        "a detailed description of a ship and its crew",
    ]

    for query in queries:
        results = semantic_search(es, INDEX_NAME, query)
        print_search_results(query, results)


if __name__ == "__main__":
    main()