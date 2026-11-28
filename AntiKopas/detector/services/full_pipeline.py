import hashlib
import logging
import math
import re
import time
import unicodedata

from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from django.conf import settings
from requests import RequestException

from sentence_transformers import (
    CrossEncoder,
    util,
)

from .academic_search_cache import AcademicSearchError, search_cache_key
from .academic_providers import AcademicProviderManager
from .candidate_snapshot_store import read_candidate_snapshot, write_candidate_snapshot
from .cloudflare_embeddings import CloudflareBGEEmbedding

from .document_analyzer import chunk_text
from .openalex import (
    OPENALEX_API_KEY,
    OPENALEX_URL,
    clean_search_query,
    search_literature,
    get_open_access_pdf_urls,
    upgrade_source_to_fulltext,
)
from .semantic_scholar import (
    FIELDS as SEMANTIC_SCHOLAR_FIELDS,
    SEARCH_URL as SEMANTIC_SCHOLAR_URL,
    SemanticScholarError,
    SemanticScholarRateLimit,
    configured_api_key,
    provider_enabled,
    search_semantic_scholar,
)

logger = logging.getLogger("detector.academic_search")


# ==================================================
# 1. KONFIGURASI
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

CROSS_ENCODER_MODEL = (
    BASE_DIR
    / "models"
    / "antikopas-cross-encoder-academic-v3"
)

# Bump when query generation, candidate normalization or deduplication changes.
CANDIDATE_PIPELINE_VERSION = "academic-v2-candidates-v2"
SOURCES_PER_PROVIDER = 25
MAX_CANDIDATES = 50
MAX_FULLTEXT_PDF_ATTEMPTS = 2
MAX_MATCHED_SOURCES = 20

MAX_SOURCE_PAIRS_PER_CHUNK = 6
MAX_MATCHES_PER_CHUNK = 2

MAX_TOKENS_PER_PASSAGE = 170
MIN_TOKENS_PER_PASSAGE = 60
MIN_EVIDENCE_TOKENS = 40

CROSS_MAX_LENGTH = 512
BATCH_SIZE = 16

MIN_EMBEDDING_SCORE = 0.65
CROSS_THRESHOLD = 2.3541

MIN_SOURCE_MATCHED_CHUNKS = 2
MIN_SOURCE_COVERAGE = 0.05

REQUIRE_DOI = True


# ==================================================
# PROGRESS CALLBACK (OPSIONAL)
# ==================================================

def report_pipeline_progress(
    progress_callback,
    percent,
    stage,
    message=None,
):
    """Kirim progress ke pemanggil tanpa menggagalkan pipeline."""
    if not callable(progress_callback):
        return

    try:
        payload = {
            "percent": max(0, min(99, int(round(percent)))),
            "stage": str(stage),
        }
        if message:
            payload["message"] = str(message)

        progress_callback(payload)
    except Exception as error:
        print(
            "[Progress] Peringatan: callback gagal:",
            type(error).__name__,
        )


def log_stage_timing(label, started_at):
    """
    Logging durasi untuk benchmark AK_07.
    Tidak memengaruhi hasil analisis.
    """
    elapsed = time.perf_counter() - started_at

    print(
        f"[Timing] {label:<28}: "
        f"{elapsed:.2f} s"
    )

    return elapsed


def build_embedding_progress_callback(
    progress_callback,
    start_percent,
    end_percent,
    stage,
):
    """Petakan progress batch embedding ke rentang progress pipeline."""
    if not callable(progress_callback):
        return None

    def on_batch(progress_data):
        fraction = progress_data.get("fraction", 0)
        try:
            fraction = float(fraction)
        except (TypeError, ValueError):
            fraction = 0.0

        fraction = max(0.0, min(1.0, fraction))
        percent = start_percent + (
            (end_percent - start_percent) * fraction
        )

        completed = progress_data.get("completed_items", 0)
        total = progress_data.get("total_items", 0)
        completed_batches = progress_data.get("completed_batches", 0)
        total_batches = progress_data.get("total_batches", 0)

        message = (
            f"{completed} dari {total} teks selesai "
            f"({completed_batches}/{total_batches} batch)."
        )

        report_pipeline_progress(
            progress_callback,
            percent,
            stage,
            message,
        )

    return on_batch


# Tidak ada angka yang dipaksa harus positif.


# ==================================================
# 2. LOAD MODEL
# ==================================================

if not CROSS_ENCODER_MODEL.is_dir():
    raise FileNotFoundError(
        "Model Academic V2 tidak ditemukan: "
        + str(CROSS_ENCODER_MODEL)
    )

print("[AntiKopas] Mengaktifkan Cloudflare BGE-M3...")

embedding_model = CloudflareBGEEmbedding()

print("[AntiKopas] Loading Academic V2...")

cross_encoder = CrossEncoder(
    str(CROSS_ENCODER_MODEL),
    num_labels=1,
    max_length=CROSS_MAX_LENGTH,
)

print("[AntiKopas] Model aktif: Academic V2")


# ==================================================
# 3. NORMALISASI
# ==================================================

def normalize_title(value):
    return " ".join(
        re.findall(
            r"\w+",
            str(value or "").casefold(),
        )
    )


def normalize_doi(value):
    text = str(value or "").strip().casefold()

    text = re.sub(
        r"^(?:https?://(?:dx\.)?doi\.org/"
        r"|doi\s*:\s*)",
        "",
        text,
    )

    return text.rstrip(".,;)]}")


def is_self_match(
    source,
    document_title,
    document_doi,
):
    source_doi = normalize_doi(
        source.get("doi")
    )

    if document_doi and source_doi == document_doi:
        return True

    uploaded_title = normalize_title(
        document_title
    )

    source_title = normalize_title(
        source.get("title")
    )

    if not uploaded_title or not source_title:
        return False

    similarity = SequenceMatcher(
        None,
        uploaded_title,
        source_title,
    ).ratio()

    return similarity >= 0.96


# ==================================================
# 5. PREPROCESSING
# ==================================================

def clean_text_artifacts(text):
    text = unicodedata.normalize(
        "NFKC",
        str(text or ""),
    )

    text = text.replace("\u00ad", "")

    text = re.sub(
        r"(?<=\w)-\s*\n\s*(?=\w)",
        "",
        text,
    )

    # Footer dokumen sintetis testing.
    text = re.sub(
        r"(?i)\bdokumen\s+sintetis\s*"
        r"[-–]\s*hanya\s+untuk\s+testing"
        r"(?:\s+halaman\s+\d+)?\b",
        " ",
        text,
    )

    # Metadata dokumen sintetis.
    text = re.sub(
        r"(?i)\bdokumen\s+sintetis\s+untuk\s+"
        r"pengujian\s+sistem\s+antikopas"
        r"\s+academic\s+v2\b",
        " ",
        text,
    )

    text = re.sub(
        r"(?i)\bcatatan\s*:\s*dokumen\s+ini\s+"
        r"dibuat\s+secara\s+sintetis\s+untuk\s+"
        r"mengevaluasi\s+seleksi\s+semantik\s+"
        r"antikopas\.\s*bukan\s+artikel\s+"
        r"ilmiah\s+yang\s+dipublikasikan\.",
        " ",
        text,
    )

    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
        " ",
        text,
    )

    return text.strip()


def remove_references(text):
    text = clean_text_artifacts(text)

    patterns = [
        r"(?im)^\s*(?:\d+[.)]\s*)?"
        r"(?:daftar\s+pustaka|daftar\s+rujukan|"
        r"references|bibliography)\s*$",

        r"(?i)(?:[.!?]\s+|\n\s*)"
        r"(?:daftar\s+pustaka|daftar\s+rujukan|"
        r"references|bibliography)\s+"
        r"(?=\[\d+\]|[A-Z][a-z]+\s*,)",
    ]

    positions = []

    for pattern in patterns:
        for match in re.finditer(pattern, text):
            if match.start() >= len(text) * 0.35:
                positions.append(match.start())

    if positions:
        print(
            "[Preprocessing] Daftar pustaka dibuang"
        )
        return text[:min(positions)].strip()

    return text


def extract_document_doi(text):
    match = re.search(
        r"10\.\d{4,9}/[^\s\"'<>]+",
        str(text or "")[:3000],
        re.IGNORECASE,
    )

    if not match:
        return ""

    return normalize_doi(
        match.group(0)
    )


# ==================================================
# 6. DETEKSI HEADING
# ==================================================

NUMBERED_HEADING_RE = re.compile(
    r"(?<!\w)"
    r"\d{1,2}(?:\.\d{1,2})*\.\s+"
    r"[A-ZÀ-Þ][A-ZÀ-Þ0-9/():&,\-]*"
    r"(?:\s+[A-ZÀ-Þ][A-ZÀ-Þ0-9/():&,\-]*){0,12}"
    r"(?=\s+[A-ZÀ-Þ][a-zà-ÿ]"
    r"|\s+AI\s+[a-zà-ÿ]"
    r"|$)"
)


# Pendeteksi heading bernomor dengan huruf campuran.
# Contoh:
# 1. Pendahuluan
# 2. Konsep dan Pelaksanaan Bank Sampah
# 6. Teks Pembanding: Pengamatan Astronomi
MIXED_CASE_HEADING_RE = re.compile(
    r"(?<!\w)"
    r"\d{1,2}(?:\.\d{1,2})*\.\s+"
    r"(?:"
    r"[A-ZÀ-Þ][A-Za-zÀ-ÿ0-9/:&-]*"
    r"(?:\s+(?:dan|atau|dalam|terhadap|untuk|"
    r"pada|di|ke|dari|dengan|sebagai|yang|serta))?"
    r"\s*"
    r"){1,12}"
    r"(?=\s*[A-ZÀ-Þ][a-zà-ÿ]+\s+[a-zà-ÿ]|$)"
)


PLAIN_HEADING_RE = re.compile(
    r"(?<!\w)"
    r"(?:ABSTRAK|ABSTRACT|PENDAHULUAN|"
    r"TINJAUAN\s+PUSTAKA|"
    r"METODE\s+PENELITIAN|"
    r"HASIL\s+DAN\s+PEMBAHASAN|"
    r"PEMBAHASAN|"
    r"KESIMPULAN\s+DAN\s+SARAN|"
    r"KESIMPULAN)"
    r"(?=\s+[A-ZÀ-Þ][a-zà-ÿ]"
    r"|\s+AI\s+[a-zà-ÿ]"
    r"|$)"
)


def split_document_sections(text):
    text = " ".join(
        clean_text_artifacts(text).split()
    )

    if not text:
        return [], 0

    matches = list(
        NUMBERED_HEADING_RE.finditer(text)
    )

    matches.extend(
        PLAIN_HEADING_RE.finditer(text)
    )
    
    # Tambahan deteksi judul subbab huruf campuran.
    matches.extend(
        MIXED_CASE_HEADING_RE.finditer(text)
    )


    matches.sort(
        key=lambda match: (
            match.start(),
            -match.end(),
        )
    )

    valid_matches = []
    previous_end = -1

    for match in matches:
        if match.start() < previous_end:
            continue

        valid_matches.append(match)
        previous_end = match.end()

    sections = []
    cursor = 0

    for match in valid_matches:
        before = text[cursor:match.start()].strip()

        if before:
            sections.append(before)

        cursor = match.end()

    remaining = text[cursor:].strip()

    if remaining:
        sections.append(remaining)

    return sections, len(valid_matches)


# ==================================================
# 7. SMART CHUNKING
# ==================================================

@lru_cache(maxsize=8192)
def count_tokens(text):
    return len(
        cross_encoder.tokenizer.encode(
            str(text or ""),
            add_special_tokens=False,
            truncation=False,
        )
    )


def split_sentences(text):
    text = " ".join(
        str(text or "").split()
    )

    if not text:
        return []

    parts = re.split(
        r"(?<=[.!?])\s+(?=[A-ZÀ-Þ0-9])",
        text,
    )

    return [
        part.strip()
        for part in parts
        if part.strip()
    ]


def split_long_sentence(sentence, max_tokens):
    words = sentence.split()

    result = []
    current = []

    for word in words:
        candidate = " ".join(
            current + [word]
        )

        if count_tokens(candidate) <= max_tokens:
            current.append(word)
            continue

        if current:
            result.append(
                " ".join(current)
            )
            current = []

        if count_tokens(word) > max_tokens:
            raise ValueError(
                "Kata tunggal terlalu panjang: "
                + word[:50]
            )

        current = [word]

    if current:
        result.append(
            " ".join(current)
        )

    return result


def rebalance_passages(
    passages,
    min_tokens,
    max_tokens,
):
    passages = list(passages)

    if len(passages) < 2:
        return passages

    index = len(passages) - 1

    while index > 0:
        current = passages[index]
        previous = passages[index - 1]

        if count_tokens(current) >= min_tokens:
            index -= 1
            continue

        combined = previous + " " + current

        if count_tokens(combined) <= max_tokens:
            passages[index - 1] = combined
            passages.pop(index)
            index -= 1
            continue

        candidates = []

        sentence_parts = split_sentences(previous)

        for split_at in range(
            1,
            len(sentence_parts),
        ):
            left = " ".join(
                sentence_parts[:split_at]
            )

            right = " ".join(
                sentence_parts[split_at:]
                + [current]
            )

            left_tokens = count_tokens(left)
            right_tokens = count_tokens(right)

            if (
                min_tokens <= left_tokens <= max_tokens
                and min_tokens <= right_tokens <= max_tokens
            ):
                candidates.append((
                    abs(left_tokens - right_tokens),
                    left,
                    right,
                ))

        if not candidates:
            words = combined.split()

            for split_at in range(
                1,
                len(words),
            ):
                left = " ".join(
                    words[:split_at]
                )

                right = " ".join(
                    words[split_at:]
                )

                left_tokens = count_tokens(left)
                right_tokens = count_tokens(right)

                if (
                    min_tokens <= left_tokens <= max_tokens
                    and min_tokens <= right_tokens <= max_tokens
                ):
                    candidates.append((
                        abs(left_tokens - right_tokens),
                        left,
                        right,
                    ))

        if candidates:
            _, left, right = min(
                candidates,
                key=lambda item: item[0],
            )

            passages[index - 1] = left
            passages[index] = right

        index -= 1

    return passages


def split_short_passages(
    text,
    max_tokens=MAX_TOKENS_PER_PASSAGE,
    min_tokens=MIN_TOKENS_PER_PASSAGE,
):
    text = " ".join(
        clean_text_artifacts(text).split()
    )

    if not text:
        return []

    units = []

    for sentence in split_sentences(text):
        if count_tokens(sentence) <= max_tokens:
            units.append(sentence)
        else:
            units.extend(
                split_long_sentence(
                    sentence,
                    max_tokens,
                )
            )

    passages = []
    current = []

    for unit in units:
        candidate = " ".join(
            current + [unit]
        )

        if count_tokens(candidate) <= max_tokens:
            current.append(unit)
            continue

        if current:
            passages.append(
                " ".join(current)
            )

        current = [unit]

    if current:
        passages.append(
            " ".join(current)
        )

    passages = rebalance_passages(
        passages,
        min_tokens,
        max_tokens,
    )

    for passage in passages:
        if count_tokens(passage) > max_tokens:
            raise RuntimeError(
                "Chunk melebihi batas token."
            )

    return passages


def build_document_chunks(text):
    sections, heading_count = (
        split_document_sections(text)
    )

    chunks = []

    for section in sections:
        chunks.extend(
            split_short_passages(section)
        )

    return (
        chunks,
        heading_count,
        len(sections),
    )


# ==================================================
# 8. VALIDASI KANDIDAT UNTUK ACADEMIC V2
# ==================================================

def validate_pair_evidence(
    uploaded_chunk,
    source_excerpt,
):
    """
    Mempersiapkan pasangan untuk Academic V2.

    Tidak menggunakan daftar topik manual.

    BGE-M3 memilih kandidat berdasarkan semantik.
    Academic V2 menentukan kecocokan final.

    accepted=True hanya berarti pasangan boleh
    diperiksa oleh CrossEncoder, bukan sudah cocok.
    """

    uploaded_text = str(
        uploaded_chunk or ""
    ).strip()

    source_text = str(
        source_excerpt or ""
    ).strip()

    if not uploaded_text or not source_text:
        return {
            "accepted": False,
            "reason": "empty_passage",
            "shared_concepts": [],
            "shared_keywords": [],
        }

    # Kesamaan kata untuk audit laporan saja.
    # Tidak digunakan untuk menerima atau menolak.
    uploaded_words = set(
        re.findall(
            r"[^\\W\\d_]{4,}",
            uploaded_text.casefold(),
            flags=re.UNICODE,
        )
    )

    source_words = set(
        re.findall(
            r"[^\\W\\d_]{4,}",
            source_text.casefold(),
            flags=re.UNICODE,
        )
    )

    shared_terms = sorted(
        uploaded_words & source_words
    )

    return {
        "accepted": True,
        "reason": "semantic_candidate",
        "shared_concepts": [],
        "shared_keywords": shared_terms[:15],
    }


# ==================================================
# 9. QUERY OPENALEX
# ==================================================

def create_search_queries(
    document_title,
    chunks,
):
    queries = []

    if document_title:
        queries.append(
            " ".join(
                str(document_title).split()[:16]
            )
        )

    if chunks:
        positions = [
            0,
            len(chunks) // 3,
            (2 * len(chunks)) // 3,
        ]

        for index in dict.fromkeys(positions):
            query = " ".join(
                chunks[index].split()[:12]
            )

            if query:
                queries.append(query)

    unique = []
    seen = set()

    for query in queries:
        key = query.strip().casefold()

        if key and key not in seen:
            seen.add(key)
            unique.append(query)

    return unique


# ==================================================
# 10. AMBIL SUMBER
# ==================================================

def collect_sources(
    document_title,
    chunks,
    document_doi,
    progress_callback=None,
    *,
    document_hash=None,
    snapshot_scope=None,
    refresh_sources=False,
):
    sources = []

    seen_titles = set()
    seen_dois = set()
    seen_ids = set()

    stats = Counter(before_deduplication=0)
    providers = AcademicProviderManager().active
    provider_stats = {
        provider: dict.fromkeys((
            "queries", "query_failures", "fetched", "before_deduplication", "after_deduplication",
            "ranked", "fulltext_attempted", "fulltext_used", "matched_before_citations",
        ), 0)
        for provider in ("openalex", "semantic_scholar", *(provider.name for provider in providers))
    }
    semantic_scholar_key = configured_api_key()
    if provider_enabled() and not semantic_scholar_key:
        logger.warning("[Semantic Scholar] missing_api_key")
        raise AcademicSearchError("Pencarian sumber akademik gagal.")
    openalex_results = []
    additional_results = {provider.name: [] for provider in providers}
    semantic_results_by_query = {}
    deferred_queries = []
    rate_limited = False
    additional_failed = False

    queries = [
        query for query in create_search_queries(document_title, chunks)
        if len(clean_search_query(query)) >= 5
    ]
    snapshot_key = None
    snapshot_status = "disabled"
    if document_hash and settings.ACADEMIC_CANDIDATE_SNAPSHOT_TTL_SECONDS:
        snapshot_key = search_cache_key(
            "candidates", CANDIDATE_PIPELINE_VERSION, snapshot_scope, document_hash,
            document_title, document_doi, queries,
            (OPENALEX_URL, OPENALEX_API_KEY),
            (SEMANTIC_SCHOLAR_URL, SEMANTIC_SCHOLAR_FIELDS, semantic_scholar_key),
            (SOURCES_PER_PROVIDER, REQUIRE_DOI, MAX_CANDIDATES, MAX_FULLTEXT_PDF_ATTEMPTS),
            *(provider.identity for provider in providers),
        )
        if not refresh_sources:
            saved = read_candidate_snapshot(snapshot_key)
            if saved and saved.is_fresh():
                saved.stats["snapshot_status"] = "hit"
                logger.info("[Sumber akademik] snapshot=hit candidates=%d", len(saved.sources))
                report_pipeline_progress(
                    progress_callback, 27, "Mencari sumber akademik", "Menggunakan sumber tersimpan.",
                )
                return saved.sources, saved.stats
        snapshot_status = "refresh" if refresh_sources else "miss"

    total_queries = len(queries)
    report_pipeline_progress(
        progress_callback,
        16,
        "Mencari sumber akademik",
        "Menelusuri referensi ilmiah yang relevan.",
    )

    deadline = time.monotonic() + settings.ACADEMIC_SEARCH_BUDGET_SECONDS

    def search_semantic_query(query, *, wait_for_cooldown=False):
        return search_semantic_scholar(
            query, per_page=SOURCES_PER_PROVIDER, api_key=semantic_scholar_key,
            refresh=refresh_sources, deadline=deadline, wait_for_cooldown=wait_for_cooldown,
        )

    for query_index, query in enumerate(queries, start=1):
        provider_stats["openalex"]["queries"] += 1
        try:
            openalex_results.extend(search_literature(
                query, per_page=SOURCES_PER_PROVIDER, metadata_only=True,
                refresh=refresh_sources, deadline=deadline,
            ))
        except (RuntimeError, RequestException):
            provider_stats["openalex"]["query_failures"] += 1
            logger.warning("OpenAlex tidak tersedia untuk pencarian ini.")
            break

        if semantic_scholar_key:
            provider_stats["semantic_scholar"]["queries"] += 1
            if rate_limited:
                deferred_queries.append((query_index, query))
            else:
                try:
                    semantic_results_by_query[query_index] = search_semantic_query(query)
                except SemanticScholarRateLimit:
                    rate_limited = True
                    deferred_queries.append((query_index, query))
                except (SemanticScholarError, AcademicSearchError) as error:
                    provider_stats["semantic_scholar"]["query_failures"] += 1
                    logger.warning(
                        "[Semantic Scholar] query_failed index=%d/%d exception=%s",
                        query_index, total_queries, type(error).__name__,
                    )
                    break

        for provider in providers:
            counts = provider_stats[provider.name]
            counts["queries"] += 1
            try:
                records = provider.search(
                    clean_search_query(query), limit=SOURCES_PER_PROVIDER, refresh=refresh_sources, deadline=deadline,
                )
                additional_results[provider.name].extend(records)
                if provider.name == "doaj":
                    logger.info("provider=doaj query_index=%d candidates=%d", query_index, len(records))
            except AcademicSearchError as error:
                counts["query_failures"] += 1
                logger.warning("provider=%s query_failed exception=%s", provider.name, type(error).__name__)
                additional_failed = True
                break
        if additional_failed:
            break

        query_fraction = query_index / total_queries
        report_pipeline_progress(
            progress_callback,
            16 + (11 * query_fraction),
            "Mencari sumber akademik",
            "Menelusuri referensi ilmiah yang relevan.",
        )

    failed = any(counts["query_failures"] for counts in provider_stats.values())
    if (failed or deferred_queries) and snapshot_key:
        saved = read_candidate_snapshot(snapshot_key)
        if saved and saved.can_fallback():
            saved.stats["snapshot_status"] = "stale_on_error"
            logger.warning(
                "[Sumber akademik] snapshot=stale_on_error candidates=%d query_failures=%s",
                len(saved.sources), {provider: counts["query_failures"] for provider, counts in provider_stats.items()},
            )
            report_pipeline_progress(
                progress_callback, 27, "Mencari sumber akademik", "Menggunakan sumber tersimpan.",
            )
            return saved.sources, saved.stats

    if failed:
        raise AcademicSearchError("Pencarian sumber akademik gagal.")

    # Resume only pending queries. A second 429 (or a renewed shared cooldown)
    # aborts this scan instead of scheduling another recovery.
    for index, (query_index, query) in enumerate(deferred_queries):
        try:
            semantic_results_by_query[query_index] = search_semantic_query(
                query, wait_for_cooldown=index == 0,
            )
        except (SemanticScholarError, AcademicSearchError) as error:
            logger.warning("[Semantic Scholar] recovery_failed exception=%s", type(error).__name__)
            raise AcademicSearchError("Pencarian sumber akademik gagal.") from error

    semantic_scholar_results = [
        item for query_index in sorted(semantic_results_by_query)
        for item in semantic_results_by_query[query_index]
    ]

    # Keep OpenAlex metadata when the same work appears in multiple providers.
    provider_results = {
        "openalex": openalex_results, "semantic_scholar": semantic_scholar_results, **additional_results,
    }
    results = [(provider, item) for provider, items in provider_results.items() for item in items]
    stats["openalex_fetched"] = len(openalex_results)
    stats["semantic_scholar_fetched"] = len(semantic_scholar_results)
    for provider, items in provider_results.items():
        provider_stats[provider]["fetched"] = len(items)
    stats["fetched"] = len(results)
    for provider, item in results:
        if not isinstance(item, dict):
            continue

        title = str(
            item.get("title") or ""
        ).strip()

        abstract = str(
            item.get("text") or ""
        ).strip()

        doi = normalize_doi(
            item.get("doi")
        )

        source_key = str(
            item.get("source_id")
            or item.get("openalex_id")
            or ""
        ).strip().casefold()

        title_key = normalize_title(title)

        if (
            not title
            or len(abstract.split()) < 20
        ):
            stats["no_abstract"] += 1
            continue

        if REQUIRE_DOI and not doi:
            stats["no_doi"] += 1
            continue

        work_type = str(
            item.get("type") or ""
        ).strip().casefold()

        if (
            work_type
            and work_type != "article"
        ):
            stats["not_article"] += 1
            continue

        if is_self_match(
            item,
            document_title,
            document_doi,
        ):
            stats["self_match"] += 1
            continue

        stats["before_deduplication"] += 1
        provider_stats[provider]["before_deduplication"] += 1
        if (
            (title_key and title_key in seen_titles)
            or (doi and doi in seen_dois)
            or (
                source_key
                and source_key in seen_ids
            )
        ):
            stats["duplicate"] += 1
            continue

        if title_key:
            seen_titles.add(title_key)

        if doi:
            seen_dois.add(doi)

        if source_key:
            seen_ids.add(source_key)

        sources.append({**item, "provider": provider})
        provider_stats[provider]["after_deduplication"] += 1

    stats["after_deduplication"] = len(sources)
    logger.info(
        "[Sumber akademik] openalex_fetched=%d semantic_scholar_fetched=%d total_fetched=%d "
        "before_deduplication=%d after_deduplication=%d duplicates=%d",
        stats["openalex_fetched"], stats["semantic_scholar_fetched"], stats["fetched"],
        stats["before_deduplication"], stats["after_deduplication"], stats["duplicate"],
    )

    print(
        "[Sumber akademik] Alasan penolakan:",
        {
            key: stats[key]
            for key in (
                "no_abstract",
                "no_doi",
                "not_article",
                "self_match",
                "duplicate",
            )
        },
    )

    result_stats = {
        **stats, "providers": provider_stats, "search_partial": False, "snapshot_status": snapshot_status,
    }
    if snapshot_key:
        write_candidate_snapshot(snapshot_key, sources, result_stats)

    return sources, result_stats


# ==================================================
# 11. HASIL KOSONG
# ==================================================

class PipelineResults(list):
    """List hasil yang membawa informasi diagnostik tanpa mengubah format lama."""

    diagnostic_code = ""
    diagnostic_message = ""

    def __init__(self, chunks=(), *, provider_stats=None, search_metadata=None):
        super().__init__(chunks)
        self.provider_stats = provider_stats if provider_stats is not None else {}
        self.search_metadata = search_metadata if search_metadata is not None else {}


def empty_results(chunks, diagnostic_code="", diagnostic_message="", *, provider_stats=None, search_metadata=None):
    results = PipelineResults([
        {
            "chunk_index": index,
            "chunk_text": chunk,
            "matches": [],
        }
        for index, chunk in enumerate(
            chunks,
            start=1,
        )
    ], provider_stats=provider_stats, search_metadata=search_metadata)
    results.diagnostic_code = diagnostic_code
    results.diagnostic_message = diagnostic_message
    return results


# ==================================================
# 12. PIPELINE UTAMA
# ==================================================

def audit_similarity_evidence(document_text, source_text):
    """
    Audit pendukung untuk pasangan yang lolos Academic V2.

    Tidak menentukan matched True/False.
    Tidak mengubah skor model atau similarity index.
    """

    def words(text):
        text = unicodedata.normalize(
            "NFKC", str(text or "")
        ).casefold()

        return re.findall(
            r"[^\W_]+",
            text,
            flags=re.UNICODE,
        )

    document_words = words(document_text)
    source_words = words(source_text)

    document_terms = {
        word for word in document_words
        if len(word) >= 4
    }

    source_terms = {
        word for word in source_words
        if len(word) >= 4
    }

    shared_terms = document_terms & source_terms

    # Frasa identik tiga kata atau lebih.
    def trigrams(tokens):
        return {
            tuple(tokens[index:index + 3])
            for index in range(len(tokens) - 2)
        }

    shared_trigrams = (
        trigrams(document_words)
        & trigrams(source_words)
    )

    # Ukuran diagnostik, bukan skor plagiarisme.
    denominator = max(
        1,
        min(len(document_terms), len(source_terms)),
    )

    lexical_coverage = (
        len(shared_terms) / denominator
    )

    return {
        "shared_word_count": len(shared_terms),
        "lexical_coverage": round(
            lexical_coverage, 4
        ),
        "shared_phrases": [
            " ".join(phrase)
            for phrase in sorted(shared_trigrams)[:5]
        ],
        "review_suggested": not bool(shared_trigrams),
    }

def analyze_with_openalex(
    document_text,
    document_title=None,
    progress_callback=None,
    *,
    document_hash=None,
    snapshot_scope=None,
    refresh_sources=False,
):
    pipeline_started = time.perf_counter()

    print()
    print("====================================")
    print("ANTIKOPAS - ACADEMIC V2 STEP 3")
    print("====================================")

    if not str(document_text or "").strip():
        raise ValueError("Dokumen kosong.")

    if not str(document_title or "").strip():
        raise ValueError(
            "Judul dokumen wajib diisi."
        )

    # A. PREPROCESSING

    preprocessing_started = time.perf_counter()

    clean_text = remove_references(
        document_text
    )

    original_chunks = [
        str(chunk).strip()
        for chunk in chunk_text(clean_text)
        if str(chunk).strip()
    ]

    if not original_chunks:
        raise ValueError(
            "Tidak ada teks yang dapat dianalisis."
        )

    # B. SECTION-AWARE SMART CHUNKING

    (
        chunks,
        heading_count,
        section_count,
    ) = build_document_chunks(clean_text)

    if not chunks:
        raise ValueError(
            "Tidak ada smart chunk yang valid."
        )

    total_chunks = len(chunks)

    chunk_token_counts = [
        count_tokens(chunk)
        for chunk in chunks
    ]

    short_chunk_indices = [
        index
        for index, token_count in enumerate(
            chunk_token_counts,
            start=1,
        )
        if token_count < MIN_EVIDENCE_TOKENS
    ]

    print(
        "[Document] Chunk awal:",
        len(original_chunks),
    )

    print(
        "[Preprocessing] Heading terdeteksi:",
        heading_count,
    )

    print(
        "[Document] Total section:",
        section_count,
    )

    print(
        "[Document] Smart chunks:",
        total_chunks,
    )

    print(
        "[Document] Token maksimum:",
        max(chunk_token_counts),
    )

    print(
        "[Document] Chunk terlalu pendek:",
        len(short_chunk_indices),
    )

    print(
        "[Document] Indeks chunk pendek:",
        short_chunk_indices,
    )

    report_pipeline_progress(
        progress_callback,
        15,
        "Menyiapkan dokumen",
        "Dokumen berhasil dibaca dan disiapkan untuk pemeriksaan.",
    )

    log_stage_timing(
        "Preprocessing",
        preprocessing_started,
    )

    # C. PENCARIAN SUMBER AKADEMIK

    search_started = time.perf_counter()

    literature, source_stats = collect_sources(
        document_title,
        original_chunks,
        extract_document_doi(clean_text),
        progress_callback=progress_callback,
        document_hash=document_hash or hashlib.sha256(str(document_text).encode()).hexdigest(),
        snapshot_scope=snapshot_scope,
        refresh_sources=refresh_sources,
    )
    provider_stats = source_stats["providers"]
    search_metadata = {
        "partial": source_stats["search_partial"],
        "snapshot_status": source_stats["snapshot_status"],
        "stored_sources": source_stats["snapshot_status"] in {"hit", "stale_on_error"},
        "ranking_limit": MAX_CANDIDATES,
        "ranked_out": 0,
        "fulltext_attempt_limit": MAX_FULLTEXT_PDF_ATTEMPTS,
        "fulltext_limit_reached": False,
        "fulltext_candidates_unchecked": 0,
    }
    result_options = {"provider_stats": provider_stats, "search_metadata": search_metadata}

    log_stage_timing(
        "Academic source search",
        search_started,
    )

    if not literature:
        report_pipeline_progress(
            progress_callback,
            86,
            "Menyiapkan hasil pemeriksaan",
            "Pencarian sumber akademik selesai; tidak ada sumber yang memenuhi kriteria.",
        )
        if source_stats.get("self_match", 0):
            return empty_results(
                chunks,
                "self_match_excluded",
                "Sumber yang sama dengan dokumen upload sengaja dikecualikan dari perhitungan.",
                **result_options,
            )
        return empty_results(
            chunks,
            "no_sources",
            "Tidak ada sumber akademik yang lolos seleksi untuk dibandingkan.",
            **result_options,
        )

    # D. POTONG TEKS SUMBER

    source_passages = []
    passage_source_indices = []

    for source_index, source in enumerate(
        literature
    ):
        passages = split_short_passages(
            source.get("text", "")
        )

        for passage in passages:
            source_passages.append(passage)
            passage_source_indices.append(
                source_index
            )

    if not source_passages:
        report_pipeline_progress(
            progress_callback,
            86,
            "Menyiapkan hasil pemeriksaan",
            "Teks sumber yang dapat dibandingkan tidak tersedia.",
        )
        return empty_results(chunks, **result_options)

    report_pipeline_progress(
        progress_callback,
        28,
        "Menyiapkan sumber akademik",
        f"{len(source_passages)} potongan teks sumber siap dibandingkan.",
    )

    print(
        "[Source] Potongan teks sumber:",
        len(source_passages),
    )

    # E. EMBEDDING CLOUDFLARE BGE-M3

    report_pipeline_progress(
        progress_callback,
        29,
        "Memeriksa kemiripan",
        "Membandingkan isi dokumen dengan sumber akademik.",
    )

    bge_document_started = time.perf_counter()

    chunk_embeddings = embedding_model.encode(
        chunks,
        batch_size=BATCH_SIZE,
        convert_to_tensor=True,
        show_progress_bar=False,
        progress_callback=build_embedding_progress_callback(
            progress_callback,
            29,
            39,
            "Memeriksa isi dokumen",
        ),
        progress_label="Segmen dokumen",
    )

    log_stage_timing(
        "BGE document",
        bge_document_started,
    )

    bge_sources_started = time.perf_counter()

    # Hanya berlaku untuk scan ini; abstrak yang tidak berubah saat rebuild
    # tidak perlu dikirim ulang ke Cloudflare.
    source_embedding_cache = {}
    source_embeddings = embedding_model.encode(
        source_passages,
        embedding_cache=source_embedding_cache,
        batch_size=BATCH_SIZE,
        convert_to_tensor=True,
        show_progress_bar=False,
        progress_callback=build_embedding_progress_callback(
            progress_callback,
            39,
            54,
            "Membandingkan sumber akademik",
        ),
        progress_label="Teks sumber akademik",
    )

    log_stage_timing(
        "BGE sources initial",
        bge_sources_started,
    )

    similarity_matrix = util.cos_sim(
        chunk_embeddings,
        source_embeddings,
    )

    # F. RANKING SUMBER

    best_source_scores = [
        float("-inf")
        for _ in literature
    ]

    for passage_index, source_index in enumerate(
        passage_source_indices
    ):
        score = float(
            similarity_matrix[
                :,
                passage_index,
            ].max()
        )

        best_source_scores[source_index] = max(
            best_source_scores[source_index],
            score,
        )

    # Use source identity to break score ties independently of API result order.
    source_keys = [
        (
            normalize_doi(source.get("doi")),
            normalize_title(source.get("title")),
            str(source.get("source_id") or source.get("openalex_id") or "").casefold(),
        )
        for source in literature
    ]
    ordered_indices = sorted(
        range(len(literature)),
        key=lambda index: (-best_source_scores[index], source_keys[index]),
    )[:MAX_CANDIDATES]

    search_metadata["ranked_out"] = len(literature) - len(ordered_indices)
    selected_sources = set(ordered_indices)
    for source_index in ordered_indices:
        provider_stats[literature[source_index]["provider"]]["ranked"] += 1

    report_pipeline_progress(
        progress_callback,
        56,
        "Memeriksa ketersediaan teks lengkap",
        "Pemeringkatan sumber akademik selesai.",
    )

    # ==================================================
    # PENGAMBILAN FULL TEXT SETELAH RANKING BGE-M3
    # ==================================================

    fulltext_started = time.perf_counter()

    print()
    print("[FullText] Memulai pengambilan PDF jurnal")
    print("[FullText] Kandidat diurutkan berdasarkan relevansi")

    fulltext_attempted = 0
    fulltext_success = 0
    report_pipeline_progress(
        progress_callback,
        57,
        "Memeriksa ketersediaan teks lengkap",
        "Memeriksa sumber yang menyediakan dokumen lengkap.",
    )

    total_ranked_sources = len(ordered_indices)

    for candidate_index, source_index in enumerate(
        ordered_indices,
        start=1,
    ):

        if fulltext_attempted >= MAX_FULLTEXT_PDF_ATTEMPTS:
            search_metadata["fulltext_candidates_unchecked"] = total_ranked_sources - candidate_index + 1
            break

        source = literature[source_index]

        # Laporkan kemajuan pemeriksaan ketersediaan PDF,
        # termasuk kandidat yang memang tidak menyediakan PDF.
        report_pipeline_progress(
            progress_callback,
            57 + (2 * candidate_index / max(1, total_ranked_sources)),
            "Memeriksa ketersediaan teks lengkap",
            f"Memeriksa sumber {candidate_index} dari {total_ranked_sources}.",
        )

        # Hanya proses jurnal yang memiliki URL PDF
        # open access yang valid.
        pdf_urls = get_open_access_pdf_urls(source)

        if not pdf_urls:
            continue

        fulltext_attempted += 1
        provider = provider_stats[source["provider"]]
        provider["fulltext_attempted"] += 1
        report_pipeline_progress(
            progress_callback,
            57 + (5 * fulltext_attempted / max(1, MAX_FULLTEXT_PDF_ATTEMPTS)),
            "Mengakses teks lengkap",
            f"Memeriksa dokumen sumber {fulltext_attempted} dari {MAX_FULLTEXT_PDF_ATTEMPTS}.",
        )

        print(
            "[FullText] Mencoba jurnal:",
            source.get("title"),
        )

        # Ambil teks lengkap dari PDF.
        # Jika gagal, abstrak tetap digunakan.
        upgrade_source_to_fulltext(source, pdf_urls=pdf_urls)

        if source.get("text_scope") == "full_text":
            fulltext_success += 1
            provider["fulltext_used"] += 1

            print(
                "[FullText] Ekstraksi berhasil:",
                source.get("title"),
            )

            print(
                "[FullText] Jumlah halaman:",
                source.get("fulltext_pages"),
            )

        else:
            print(
                "[FullText] Menggunakan abstrak:",
                source.get("title"),
            )

    search_metadata["fulltext_limit_reached"] = fulltext_attempted >= MAX_FULLTEXT_PDF_ATTEMPTS
    logger.info(
        "[Sumber akademik] ranked_out=%d fulltext_attempted=%d fulltext_limit=%d unchecked=%d",
        search_metadata["ranked_out"], fulltext_attempted, MAX_FULLTEXT_PDF_ATTEMPTS,
        search_metadata["fulltext_candidates_unchecked"],
    )
    print()
    print(
        "[FullText] Total percobaan:",
        fulltext_attempted,
    )

    print(
        "[FullText] Ekstraksi berhasil:",
        fulltext_success,
    )

    log_stage_timing(
        "Full-text retrieval",
        fulltext_started,
    )

    report_pipeline_progress(
        progress_callback,
        64,
        "Menyiapkan teks sumber",
        "Pemeriksaan akses teks lengkap selesai.",
    )

    # ==================================================
    # MEMBANGUN ULANG POTONGAN TEKS SUMBER
    # ==================================================

    if fulltext_success > 0:

        print(
            "[FullText] Memproses ulang teks sumber..."
        )

        source_passages = []
        passage_source_indices = []

        for source_index, source in enumerate(literature):

            passages = split_short_passages(
                source.get("text", "")
            )

            for passage in passages:
                source_passages.append(passage)
                passage_source_indices.append(source_index)

        if not source_passages:
            report_pipeline_progress(
                progress_callback,
                86,
                "Menyiapkan hasil pemeriksaan",
                "Teks lengkap sumber tidak menghasilkan bagian yang dapat dibandingkan.",
            )
            return empty_results(chunks, **result_options)

        print(
            "[FullText] Total potongan teks:",
            len(source_passages),
        )

        # Hitung ulang embedding karena sebagian sumber
        # sekarang berisi teks lengkap jurnal.
        bge_rebuild_started = time.perf_counter()

        source_embeddings = embedding_model.encode(
            source_passages,
            embedding_cache=source_embedding_cache,
            batch_size=BATCH_SIZE,
            convert_to_tensor=True,
            show_progress_bar=False,
            progress_callback=build_embedding_progress_callback(
                progress_callback,
                64,
                72,
                "Memperbarui perbandingan teks sumber",
            ),
            progress_label="Teks sumber setelah pemeriksaan full text",
        )

        log_stage_timing(
            "BGE fulltext rebuild",
            bge_rebuild_started,
        )

        # Bandingkan potongan dokumen dengan teks
        # sumber terbaru menggunakan BGE-M3.
        similarity_matrix = util.cos_sim(
            chunk_embeddings,
            source_embeddings,
        )

        print(
            "[FullText] Perbandingan semantik selesai"
        )
    else:
        report_pipeline_progress(
            progress_callback,
            72,
            "Menyiapkan teks sumber",
            "Menggunakan teks akademik yang berhasil diakses.",
        )

    report_pipeline_progress(
        progress_callback,
        73,
        "Menyiapkan pemeriksaan kemiripan",
        "Menentukan pasangan teks yang akan divalidasi.",
    )

    print(
        "[CrossEncoder] Memulai validasi pasangan teks..."
    )

    # ==================================================
    # LANJUT KE VALIDASI ACADEMIC CROSSENCODER V2
    # ==================================================

    print(
        "[BGE-M3] Kandidat diperiksa:",
        len(selected_sources),
    )

    # G. PILIH PASANGAN BGE-M3 UNTUK ACADEMIC V2

    pairs = []
    locations = []

    max_pair_tokens = 0
    skipped_short = 0

    rejected_domain = 0
    rejected_evidence = 0
    validated_pairs = 0

    rejection_examples = []

    for chunk_index, chunk in enumerate(chunks):
        if (
            chunk_token_counts[chunk_index]
            < MIN_EVIDENCE_TOKENS
        ):
            skipped_short += 1
            pair_fraction = (chunk_index + 1) / max(1, len(chunks))
            report_pipeline_progress(
                progress_callback,
                73 + (6 * pair_fraction),
                "Menyiapkan pemeriksaan kemiripan",
                f"Menyiapkan bagian dokumen {chunk_index + 1} dari {len(chunks)}.",
            )
            continue

        strongest_sources = {}

        for passage_index, source_index in enumerate(
            passage_source_indices
        ):
            if source_index not in selected_sources:
                continue

            embedding_score = float(
                similarity_matrix[
                    chunk_index,
                    passage_index,
                ]
            )

            if not math.isfinite(embedding_score):
                continue

            if embedding_score < MIN_EMBEDDING_SCORE:
                continue

            existing = strongest_sources.get(
                source_index
            )

            if (
                existing is None
                or embedding_score > existing[0]
            ):
                strongest_sources[source_index] = (
                    embedding_score,
                    passage_index,
                )

        top_sources = sorted(
            strongest_sources.items(),
            key=lambda item: (-item[1][0], source_keys[item[0]]),
        )[:MAX_SOURCE_PAIRS_PER_CHUNK]

        for source_index, data in top_sources:
            embedding_score, passage_index = data

            source_text = source_passages[
                passage_index
            ]

            validation = validate_pair_evidence(
                chunk,
                source_text,
            )

            if not validation["accepted"]:
                if (
                    validation["reason"]
                    == "domain_conflict"
                ):
                    rejected_domain += 1
                else:
                    rejected_evidence += 1

                if len(rejection_examples) < 5:
                    rejection_examples.append({
                        "chunk_index": chunk_index + 1,
                        "source_title": literature[
                            source_index
                        ].get("title"),
                        "reason": validation["reason"],
                    })

                continue

            pair_encoding = cross_encoder.tokenizer(
                chunk,
                source_text,
                add_special_tokens=True,
                truncation=False,
            )

            token_count = len(
                pair_encoding["input_ids"]
            )

            max_pair_tokens = max(
                max_pair_tokens,
                token_count,
            )

            if token_count > CROSS_MAX_LENGTH:
                raise RuntimeError(
                    "Input Cross Encoder terlalu panjang: "
                    f"{token_count} token."
                )

            validated_pairs += 1

            pairs.append((
                chunk,
                source_text,
            ))

            locations.append((
                chunk_index,
                source_index,
                embedding_score,
                source_text,
                validation,
            ))

        pair_fraction = (chunk_index + 1) / max(1, len(chunks))
        report_pipeline_progress(
            progress_callback,
            73 + (6 * pair_fraction),
            "Menyiapkan pemeriksaan kemiripan",
            f"Menyiapkan bagian dokumen {chunk_index + 1} dari {len(chunks)}.",
        )

    print(
        "[Validation] Pasangan valid:",
        validated_pairs,
    )

    print(
        "[Validation] Ditolak beda domain:",
        rejected_domain,
    )

    print(
        "[Validation] Ditolak bukti lemah:",
        rejected_evidence,
    )

    print(
        "[Validation] Contoh penolakan:",
        rejection_examples,
    )

    print(
        "[Diagnostic] Chunk pendek dilewati:",
        skipped_short,
    )

    print(
        "[Diagnostic] Token pasangan terpanjang:",
        max_pair_tokens,
    )

    print(
        "[Diagnostic] Pasangan >512 token: 0"
    )

    if not pairs:
        print(
            "[Diagnostic] Tidak ada pasangan "
            "yang lolos seleksi BGE-M3."
        )
        report_pipeline_progress(
            progress_callback,
            92,
            "Menyiapkan hasil pemeriksaan",
            "Tidak ada pasangan teks yang memenuhi kriteria validasi.",
        )
        return empty_results(chunks, **result_options)

    # H. CROSS ENCODER V2

    cross_encoder_started = time.perf_counter()

    report_pipeline_progress(
        progress_callback,
        80,
        "Memvalidasi kemiripan",
        f"Memvalidasi {len(pairs)} pasangan teks.",
    )

    # Tetap menggunakan batch_size yang sama seperti sebelumnya.
    # Pemanggilan per batch hanya agar progress bisa dilaporkan;
    # urutan pasangan dan hasil prediksi tetap dipertahankan.
    score_batches = []
    total_score_batches = (
        len(pairs) + BATCH_SIZE - 1
    ) // BATCH_SIZE

    for batch_start in range(0, len(pairs), BATCH_SIZE):
        pair_batch = pairs[
            batch_start:batch_start + BATCH_SIZE
        ]

        batch_scores = cross_encoder.predict(
            pair_batch,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            activation_fn=torch.nn.Identity(),
        )

        score_batches.append(
            np.asarray(batch_scores, dtype=float).reshape(-1)
        )

        completed_score_batches = (
            batch_start // BATCH_SIZE
        ) + 1
        completed_pairs = min(
            batch_start + len(pair_batch),
            len(pairs),
        )

        report_pipeline_progress(
            progress_callback,
            80 + (11 * completed_score_batches / total_score_batches),
            "Memvalidasi kemiripan",
            f"{completed_pairs} dari {len(pairs)} pasangan selesai divalidasi.",
        )

    raw_scores = np.concatenate(score_batches)

    log_stage_timing(
        "Academic V2",
        cross_encoder_started,
    )

    scores = np.asarray(
        raw_scores,
        dtype=float,
    ).reshape(-1)

    if len(scores) != len(locations):
        raise RuntimeError(
            "Output Academic V2 tidak sesuai "
            "jumlah pasangan."
        )

    finite_scores = [
        float(score)
        for score in scores
        if math.isfinite(float(score))
    ]

    if finite_scores:
        print(
            "[Diagnostic] Skor Academic V2:",
            {
                "min": round(
                    min(finite_scores),
                    3,
                ),
                "median": round(
                    float(np.median(finite_scores)),
                    3,
                ),
                "p90": round(
                    float(
                        np.percentile(
                            finite_scores,
                            90,
                        )
                    ),
                    3,
                ),
                "max": round(
                    max(finite_scores),
                    3,
                ),
                "threshold": CROSS_THRESHOLD,
            },
        )

    # I. KUMPULKAN MATCHES

    matches_by_chunk = [
        []
        for _ in chunks
    ]

    passed_v2 = 0

    for location, raw_score in zip(
        locations,
        scores,
    ):
        (
            chunk_index,
            source_index,
            embedding_score,
            source_text,
            validation,
        ) = location

        cross_score = float(raw_score)

        if not math.isfinite(cross_score):
            continue

        if cross_score < CROSS_THRESHOLD:
            continue

        passed_v2 += 1

        source = literature[source_index]

        
        # Audit bukti: tidak mengubah hasil matching.
        evidence_audit = audit_similarity_evidence(
            chunks[chunk_index],
            source_text,
        )

        if passed_v2 <= 20:
            print(
                "[EvidenceAudit]",
                f"segmen={chunk_index + 1}",
                f"BGE={embedding_score:.4f}",
                f"AcademicV2={cross_score:.4f}",
                f"kata_bersama={evidence_audit['shared_word_count']}",
                f"cakupan_leksikal={evidence_audit['lexical_coverage']}",
                f"perlu_review={evidence_audit['review_suggested']}",
                f"sumber={str(source.get('title') or '')[:65]}",
            )


        matches_by_chunk[
            chunk_index
        ].append({
            "_source_index": source_index,
            "provider": source["provider"],
            # Legacy ID field also carries namespaced IDs from other providers.
            "openalex_id": (
                source.get("source_id")
                or source.get("openalex_id")
            ),
            "title": source.get("title"),
            "authors": source.get("authors", []),
            "year": source.get("year"),
            "doi": source.get("doi"),
            "url": source.get("url"),
            "embedding_model": "cloudflare-bge-m3",
            "embedding_score": embedding_score,

            # Kompatibilitas dengan report lama.
            # Field ini sekarang berisi skor BGE-M3,
            # bukan skor MiniLM.
            "minilm_score": embedding_score,
            "cross_score": cross_score,
            "overlap_score": 0.0,
            "matched": True,

            # Bukti pasangan persis yang
            # diterima Cross Encoder.
            "source_excerpt": source_text,
            "review_suggested": evidence_audit["review_suggested"],

            # Asal teks bukti untuk laporan.
            "text_scope": source.get(
                "text_scope", "abstract"
            ),
            "fulltext_status": source.get(
                "fulltext_status", "abstract_only"
            ),
            "fulltext_url": source.get(
                "fulltext_url"
            ),
            "fulltext_pages": source.get(
                "fulltext_pages", 0
            ),

            # Bukti pendukung untuk audit.
            "evidence_concepts": (
                validation["shared_concepts"]
            ),
            "evidence_terms": (
                validation["shared_keywords"][:15]
            ),
            "evidence_validation": (
                validation["reason"]
            ),
        })

    # J. MAKSIMAL 2 SOURCE PER CHUNK

    for matches in matches_by_chunk:
        matches.sort(
            key=lambda match: (
                -match["cross_score"],
                -match["embedding_score"],
                source_keys[match["_source_index"]],
            ),
        )

        del matches[MAX_MATCHES_PER_CHUNK:]

    # K. KECOCOKAN PER SUMBER

    source_stats = defaultdict(
        lambda: {
            "chunk_indices": set(),
            "cross_scores": [],
        }
    )

    for chunk_index, matches in enumerate(
        matches_by_chunk
    ):
        for match in matches:
            source_index = match[
                "_source_index"
            ]

            source_stats[
                source_index
            ]["chunk_indices"].add(
                chunk_index
            )

            source_stats[
                source_index
            ]["cross_scores"].append(
                match["cross_score"]
            )

    # L. SELEKSI SUMBER FINAL

    minimum_matches = min(
        total_chunks,
        max(
            MIN_SOURCE_MATCHED_CHUNKS,
            math.ceil(
                total_chunks * MIN_SOURCE_COVERAGE
            ),
        ),
    )

    qualified_sources = []

    for source_index, data in source_stats.items():
        matched_count = len(
            data["chunk_indices"]
        )

        if matched_count < minimum_matches:
            continue

        average_cross = float(
            np.mean(data["cross_scores"])
        )

        qualified_sources.append((
            source_index,
            matched_count,
            average_cross,
        ))

    qualified_sources.sort(
        key=lambda item: (
            -item[1],
            -item[2],
            source_keys[item[0]],
        ),
    )

    accepted_sources = {
        item[0]
        for item in qualified_sources[
            :MAX_MATCHED_SOURCES
        ]
    }
    for source_index in accepted_sources:
        provider_stats[literature[source_index]["provider"]]["matched_before_citations"] += 1

    # M. SUSUN OUTPUT FINAL

    document_results = []

    for chunk_index, chunk in enumerate(
        chunks,
        start=1,
    ):
        final_matches = []

        for match in matches_by_chunk[
            chunk_index - 1
        ]:
            if (
                match["_source_index"]
                not in accepted_sources
            ):
                continue

            clean_match = dict(match)

            clean_match.pop(
                "_source_index",
                None,
            )

            final_matches.append(clean_match)

        document_results.append({
            "chunk_index": chunk_index,
            "chunk_text": chunk,
            "matches": final_matches,
        })

    matched_chunks = sum(
        bool(chunk["matches"])
        for chunk in document_results
    )

    # N. LOG DIAGNOSTIK AKHIR

    print()
    print("====================================")
    print("ANTIKOPAS - HASIL STEP 3")
    print("====================================")

    print("Model: Academic V2")

    print(
        "Total chunks:",
        total_chunks,
    )

    print(
        "Chunk pendek dilewati:",
        skipped_short,
    )

    print(
        "Pasangan validasi bukti:",
        validated_pairs,
    )

    print(
        "Ditolak beda domain:",
        rejected_domain,
    )

    print(
        "Ditolak bukti lemah:",
        rejected_evidence,
    )

    print(
        "Pasangan lolos Academic V2:",
        passed_v2,
    )

    print(
        "Minimal chunk per sumber:",
        minimum_matches,
    )

    print(
        "Jurnal lolos seleksi:",
        len(accepted_sources),
    )

    print(
        "Chunk cocok:",
        matched_chunks,
    )

    print(
        "Maksimum sumber:",
        MAX_MATCHED_SOURCES,
    )

    if not accepted_sources:
        print(
            "[Diagnostic] Top skor V2 "
            "(belum tentu cocok):"
        )

        top_indices = np.argsort(
            scores
        )[::-1][:5]

        for index in top_indices:
            score = float(scores[int(index)])

            if not math.isfinite(score):
                continue

            (
                _,
                source_index,
                _,
                _,
                _,
            ) = locations[int(index)]

            title = literature[
                source_index
            ].get("title")

            print(
                f"  {score:.3f} - {title}"
            )

    print("====================================")
    print()

    pipeline_results = PipelineResults(document_results, **result_options)
    if matched_chunks == 0:
        pipeline_results.diagnostic_code = "no_match_found"
        pipeline_results.diagnostic_message = (
            "Tidak ditemukan bagian dokumen yang menunjukkan kemiripan yang cukup kuat."
        )

    report_pipeline_progress(
        progress_callback,
        94,
        "Pemeriksaan kemiripan selesai",
        "Hasil perbandingan siap dihitung dan disusun menjadi laporan.",
    )

    log_stage_timing(
        "TOTAL PIPELINE",
        pipeline_started,
    )

    return pipeline_results
