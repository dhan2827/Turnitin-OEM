
"""
AntiKopas - OpenAlex Full-Text Retrieval
AK_08.2 - Metadata First Preparation

Fitur:
- Pencarian jurnal OpenAlex
- Rekonstruksi abstrak
- Mode metadata_only
- Penyimpanan lokasi PDF open access
- Pengunduhan PDF ke RAM
- Ekstraksi seluruh halaman PDF menggunakan PyMuPDF
- Fallback ke abstrak
- Cache ekstraksi PDF
- Kompatibel dengan full_pipeline.py

PENTING:
search_literature(query) tetap menggunakan alur lama.
search_literature(query, metadata_only=True) hanya mengambil
metadata dan abstrak tanpa mengunduh PDF.

Ranking BGE-M3 sebelum full-text retrieval akan
diintegrasikan pada tahap berikutnya.
"""

import io
import ipaddress
import logging
import os
import re
import socket
import time

from functools import lru_cache
from urllib.parse import urljoin, urlsplit

import requests
from dotenv import load_dotenv
from django.conf import settings

from .academic_search_cache import bounded_search_sleep, cached_search, remaining_search_time, retry_delay


# ============================================================
# 1. KONFIGURASI
# ============================================================

load_dotenv()

logger = logging.getLogger(__name__)
search_logger = logging.getLogger("detector.academic_search")

OPENALEX_URL = "https://api.openalex.org/works"

OPENALEX_API_KEY = os.getenv(
    "OPENALEX_API_KEY"
)

# Batas lama dipertahankan untuk kompatibilitas.
MAX_FULLTEXT_WORKS_PER_SEARCH = 2
MAX_PDF_URLS_PER_WORK = 2

MAX_PDF_BYTES = 6 * 1024 * 1024
MAX_PDF_PAGES = 35
MAX_FULLTEXT_CHARACTERS = 120000
MIN_FULLTEXT_WORDS = 120

CONNECT_TIMEOUT = 5
READ_TIMEOUT = 12
MAX_REDIRECTS = 4

PDF_HEADERS = {
    "User-Agent": "AntiKopas/1.0 Academic Research",
    "Accept": "application/pdf,*/*",
}


# ============================================================
# 2. REKONSTRUKSI ABSTRAK OPENALEX
# ============================================================

def reconstruct_abstract(inverted_index):
    """
    OpenAlex menyimpan abstrak sebagai inverted index.
    Fungsi ini menyusunnya kembali menjadi teks.
    """

    if not isinstance(inverted_index, dict):
        return ""

    positions = []

    for word, indexes in inverted_index.items():
        if not isinstance(indexes, list):
            continue

        for index in indexes:
            if isinstance(index, int):
                positions.append((index, word))

    positions.sort(key=lambda item: item[0])

    return " ".join(
        word for _, word in positions
    )


# ============================================================
# 3. MEMBERSIHKAN QUERY
# ============================================================

def clean_search_query(query):
    if not query:
        return ""

    query = re.sub(
        r"\s+",
        " ",
        str(query),
    ).strip()

    query = re.sub(
        r'[“”‘’"<>]',
        " ",
        query,
    )

    query = re.sub(
        r"\s+",
        " ",
        query,
    ).strip()

    return " ".join(query.split()[:12])


# ============================================================
# 4. VALIDASI URL PUBLIK
# ============================================================

def is_safe_public_url(url):
    """
    Menolak alamat internal dan lokal.

    Setiap redirect juga diperiksa ulang.

    Catatan:
    Validasi DNS ini pengamanan dasar. Untuk deployment
    publik, akses keluar sebaiknya juga dibatasi pada
    level jaringan.
    """

    try:
        parsed = urlsplit(
            str(url or "").strip()
        )

        if parsed.scheme.lower() not in (
            "https",
            "http",
        ):
            return False

        if (
            not parsed.hostname
            or parsed.username
            or parsed.password
        ):
            return False

        if parsed.port not in (
            None,
            80,
            443,
        ):
            return False

        hostname = (
            parsed.hostname
            .strip(".")
            .lower()
        )

        if (
            hostname == "localhost"
            or hostname.endswith(".localhost")
            or hostname.endswith(".local")
            or hostname.endswith(".internal")
        ):
            return False

        try:
            ip = ipaddress.ip_address(hostname)
            return ip.is_global

        except ValueError:
            pass

        addresses = socket.getaddrinfo(
            hostname,
            parsed.port or (
                443 if parsed.scheme == "https" else 80
            ),
            type=socket.SOCK_STREAM,
        )

        if not addresses:
            return False

        for address in addresses:
            ip = ipaddress.ip_address(
                address[4][0]
            )

            if not ip.is_global:
                return False

        return True

    except (
        ValueError,
        OSError,
        TypeError,
    ):
        return False


# ============================================================
# 5. LOKASI PDF OPEN ACCESS
# ============================================================

def get_open_access_pdf_urls(work):
    """
    Urutan:
    1. best_oa_location
    2. primary_location
    3. locations

    Hanya menerima pdf_url dari lokasi open access.
    """

    if not isinstance(work, dict):
        return []

    locations = []

    best_oa = work.get("best_oa_location")

    if isinstance(best_oa, dict):
        locations.append(best_oa)

    primary = work.get("primary_location")

    if isinstance(primary, dict):
        locations.append(primary)

    for location in work.get("locations") or []:
        if isinstance(location, dict):
            locations.append(location)

    urls = []
    seen = set()

    for location in locations:
        if location.get("is_oa") is not True:
            continue

        pdf_url = str(
            location.get("pdf_url") or ""
        ).strip()

        if not pdf_url:
            continue

        if pdf_url in seen:
            continue

        if not is_safe_public_url(pdf_url):
            continue

        seen.add(pdf_url)
        urls.append(pdf_url)

        if len(urls) >= MAX_PDF_URLS_PER_WORK:
            break

    return urls


# ============================================================
# 6. DOWNLOAD PDF TANPA MENYIMPAN KE DISK
# ============================================================

def download_pdf_bytes(pdf_url):
    """
    Mengunduh PDF ke RAM.

    Memeriksa:
    - URL publik
    - Redirect
    - Status HTTP
    - Ukuran PDF
    - Magic bytes %PDF-

    Jika gagal, mengembalikan None.
    """

    current_url = pdf_url

    for redirect_index in range(
        MAX_REDIRECTS + 1
    ):
        if not is_safe_public_url(current_url):
            logger.warning(
                "[FullText] URL PDF tidak aman"
            )
            return None

        try:
            with requests.get(
                current_url,
                headers=PDF_HEADERS,
                timeout=(
                    CONNECT_TIMEOUT,
                    READ_TIMEOUT,
                ),
                stream=True,
                allow_redirects=False,
            ) as response:

                if response.status_code in (
                    301,
                    302,
                    303,
                    307,
                    308,
                ):
                    redirect_url = response.headers.get(
                        "Location"
                    )

                    if not redirect_url:
                        return None

                    current_url = urljoin(
                        current_url,
                        redirect_url,
                    )

                    continue

                if response.status_code != 200:
                    logger.info(
                        "[FullText] HTTP %s",
                        response.status_code,
                    )
                    return None

                content_length = response.headers.get(
                    "Content-Length"
                )

                if content_length:
                    try:
                        if int(content_length) > MAX_PDF_BYTES:
                            logger.info(
                                "[FullText] PDF terlalu besar"
                            )
                            return None
                    except ValueError:
                        pass

                buffer = io.BytesIO()
                downloaded = 0

                for block in response.iter_content(
                    chunk_size=65536
                ):
                    if not block:
                        continue

                    downloaded += len(block)

                    if downloaded > MAX_PDF_BYTES:
                        logger.info(
                            "[FullText] Download melebihi batas"
                        )
                        return None

                    buffer.write(block)

                pdf_data = buffer.getvalue()

                if not pdf_data.lstrip().startswith(
                    b"%PDF-"
                ):
                    logger.info(
                        "[FullText] Respons bukan PDF"
                    )
                    return None

                return pdf_data

        except requests.exceptions.Timeout:
            logger.info(
                "[FullText] Timeout saat mengunduh PDF"
            )
            return None

        except requests.RequestException:
            logger.info(
                "[FullText] Koneksi PDF gagal"
            )
            return None

    logger.info(
        "[FullText] Terlalu banyak redirect"
    )

    return None


# ============================================================
# 7. EKSTRAKSI TEKS PDF
# ============================================================

def normalize_pdf_text(text):
    text = str(text or "")

    # Hilangkan soft hyphen.
    text = text.replace("\u00ad", "")

    # Satukan kata yang terpotong saat pergantian baris.
    text = re.sub(
        r"(?<=\w)-[ \t]*\n[ \t]*(?=\w)",
        "",
        text,
    )

    # Hapus karakter kontrol.
    text = re.sub(
        r"[\x00-\x08\x0b\x0c\x0e-\x1f]",
        " ",
        text,
    )

    return " ".join(text.split())


def extract_pdf_fulltext(pdf_data):
    """
    Membaca halaman PDF menggunakan PyMuPDF.

    Teks dari seluruh halaman digabungkan.
    PDF hasil scan gambar tanpa text layer
    belum mendukung OCR.
    """

    try:
        import pymupdf

    except ImportError:
        logger.warning(
            "[FullText] PyMuPDF belum tersedia"
        )
        return None

    try:
        document = pymupdf.open(
            stream=pdf_data,
            filetype="pdf",
        )

        try:
            page_count = len(document)

            if page_count == 0:
                return None

            if page_count > MAX_PDF_PAGES:
                logger.info(
                    "[FullText] PDF %s halaman melebihi batas",
                    page_count,
                )
                return None

            pages = []
            total_characters = 0

            for page in document:
                page_text = (
                    page.get_text("text") or ""
                )

                total_characters += len(page_text)

                if (
                    total_characters
                    > MAX_FULLTEXT_CHARACTERS
                ):
                    logger.info(
                        "[FullText] Teks PDF terlalu panjang"
                    )
                    return None

                pages.append(page_text)

        finally:
            document.close()

        full_text = normalize_pdf_text(
            "\n".join(pages)
        )

        if (
            len(full_text.split())
            < MIN_FULLTEXT_WORDS
        ):
            logger.info(
                "[FullText] Teks PDF terlalu sedikit "
                "atau merupakan scan gambar"
            )
            return None

        return {
            "text": full_text,
            "pages": page_count,
        }

    except Exception:
        logger.info(
            "[FullText] Ekstraksi PDF gagal"
        )
        return None


# ============================================================
# 8. CACHE TEKS PDF
# ============================================================

class _PDFTextUnavailable(Exception):
    pass


@lru_cache(maxsize=16)
def _cached_pdf_text(pdf_url):
    pdf_data = download_pdf_bytes(pdf_url)
    result = extract_pdf_fulltext(pdf_data) if pdf_data else None
    if not result:
        raise _PDFTextUnavailable()
    return result


def retrieve_pdf_text(pdf_url):
    """Cache successful extraction so transient failures can recover."""
    try:
        return _cached_pdf_text(pdf_url).copy()
    except _PDFTextUnavailable:
        return None


# ============================================================
# 9. MENGAMBIL FULL TEXT SATU JURNAL
# ============================================================

def get_work_fulltext(work, *, pdf_urls=None):
    """
    Mencoba URL PDF OA secara berurutan.

    Mengembalikan:
    {
        "text": ...,
        "pages": ...,
        "pdf_url": ...
    }

    Jika gagal, mengembalikan None.
    """

    if pdf_urls is None:
        pdf_urls = get_open_access_pdf_urls(work)

    for pdf_url in pdf_urls:
        result = retrieve_pdf_text(pdf_url)

        if not result:
            continue

        return {
            "text": result["text"],
            "pages": result["pages"],
            "pdf_url": pdf_url,
        }

    return None


# ============================================================
# 10. MEMBANGUN DATA JURNAL
# ============================================================

def build_source_record(work):
    """
    Membangun metadata jurnal dari OpenAlex.

    AK_08:
    Menyimpan lokasi PDF agar dapat diakses
    pada tahap retrieval setelah ranking BGE-M3.
    """

    if not isinstance(work, dict):
        return None

    abstract = reconstruct_abstract(
        work.get("abstract_inverted_index")
    )

    primary_location = (
        work.get("primary_location") or {}
    )

    if not isinstance(primary_location, dict):
        primary_location = {}

    best_oa_location = work.get(
        "best_oa_location"
    )

    if not isinstance(best_oa_location, dict):
        best_oa_location = None

    locations = [
        location
        for location in (work.get("locations") or [])
        if isinstance(location, dict)
    ]
    authorships = work.get("authorships")
    authors = []
    if isinstance(authorships, list):
        for entry in authorships:
            author = entry.get("author") if isinstance(entry, dict) else None
            name = author.get("display_name") if isinstance(author, dict) else None
            if isinstance(name, str) and name.strip():
                authors.append(name.strip())

    record = {
        "source_id": work.get("id"),
        "title": work.get("display_name"),
        "authors": authors,
        "year": work.get("publication_year"),
        "doi": work.get("doi"),
        "url": (
            primary_location.get("landing_page_url")
            or work.get("doi")
        ),

        # Field lama untuk full_pipeline.py.
        "text": abstract,

        # Metadata teks.
        "abstract": abstract,
        "text_scope": "abstract",
        "fulltext_url": None,
        "fulltext_pages": 0,
        "fulltext_status": "abstract_only",

        # AK_08: lokasi lengkap untuk tahap kedua.
        "best_oa_location": best_oa_location,
        "primary_location": primary_location,
        "locations": locations,

        "fulltext_locations": {
            "best_oa_location": best_oa_location,
            "primary_location": primary_location,
            "locations": locations,
        },
    }

    return record


# ============================================================
# 11. UPGRADE RECORD DENGAN FULL TEXT
# ============================================================

def upgrade_source_to_fulltext(source, *, pdf_urls=None):
    """
    Mengambil PDF untuk satu record jurnal.

    Jika berhasil:
    - text diganti dengan isi PDF
    - text_scope menjadi full_text

    Jika gagal:
    - text tetap abstrak
    - text_scope tetap abstract

    Fungsi ini nantinya dapat dipanggil setelah
    ranking BGE-M3 pada full_pipeline.py.
    """

    if not isinstance(source, dict):
        return source

    fulltext_result = get_work_fulltext(source, pdf_urls=pdf_urls)

    if not fulltext_result:
        source["fulltext_status"] = (
            "download_or_extract_failed"
        )
        return source

    source["text"] = fulltext_result["text"]
    source["text_scope"] = "full_text"

    source["fulltext_url"] = (
        fulltext_result["pdf_url"]
    )

    source["fulltext_pages"] = (
        fulltext_result["pages"]
    )

    source["fulltext_status"] = "pdf_extracted"

    return source


# ============================================================
# 12. SEARCH OPENALEX
# ============================================================

def search_literature(
    query,
    per_page=10,
    metadata_only=False,
    *,
    refresh=False,
    deadline=None,
):
    """
    Mencari jurnal menggunakan OpenAlex.

    metadata_only=False:
        Alur lama.
        Cari jurnal lalu mencoba mengambil full text
        maksimal dua jurnal per pencarian.

    metadata_only=True:
        Alur AK_08.
        Hanya mencari metadata dan abstrak.
        Tidak mengunduh PDF.

    Setelah ranking BGE-M3, panggil:
        upgrade_source_to_fulltext(source)
    """

    clean_query = clean_search_query(query)

    if len(clean_query) < 5:
        return []

    limit = max(1, min(int(per_page), 100))
    if metadata_only and settings.configured:
        return cached_search(
            "OpenAlex", clean_query, (OPENALEX_URL, limit, OPENALEX_API_KEY),
            lambda: _search_openalex(clean_query, limit, metadata_only, deadline=deadline), refresh=refresh,
        )
    return _search_openalex(clean_query, limit, metadata_only, deadline=deadline)


def _search_openalex(query, limit, metadata_only, *, deadline=None):
    params = {"search": query, "per_page": limit}

    if OPENALEX_API_KEY:
        params["api_key"] = OPENALEX_API_KEY

    for attempt in range(3):
        timeout = min(20, remaining_search_time(deadline) / 2)
        started = time.monotonic()
        try:
            response = requests.get(
                OPENALEX_URL,
                params=params,
                timeout=timeout,
            )
            search_logger.info(
                "[OpenAlex] attempt=%d/3 http_status=%d duration_ms=%.0f",
                attempt + 1, response.status_code, (time.monotonic() - started) * 1000,
            )

            if response.status_code == 200:
                data = response.json()
                raw_works = data.get("results") if isinstance(data, dict) else None
                if (
                    not isinstance(raw_works, list)
                    or "error" in data
                    or (raw_works and not any(isinstance(work, dict) and work.get("id") for work in raw_works))
                ):
                    search_logger.warning("[OpenAlex] response_invalid reason=payload_shape")
                    raise RuntimeError("Pencarian OpenAlex gagal: format respons jurnal tidak valid.")

                results = []
                aligned_works = []

                for work in raw_works:
                    if not isinstance(work, dict):
                        continue

                    record = build_source_record(work)

                    if record is None:
                        continue

                    results.append(record)
                    aligned_works.append(work)

                # ------------------------------------
                # AK_08: METADATA ONLY
                # ------------------------------------

                if metadata_only:
                    print(
                        "[OpenAlex] "
                        f"Metadata: {len(results)} jurnal"
                    )
                    return results

                # ------------------------------------
                # ALUR LAMA: DOWNLOAD FULL TEXT
                # ------------------------------------

                attempted_works = 0
                successful_works = 0

                for source, work in zip(
                    results,
                    aligned_works,
                ):
                    if (
                        attempted_works
                        >= MAX_FULLTEXT_WORKS_PER_SEARCH
                    ):
                        break

                    pdf_urls = (
                        get_open_access_pdf_urls(work)
                    )

                    if not pdf_urls:
                        continue

                    attempted_works += 1

                    upgrade_source_to_fulltext(source)

                    if (
                        source.get("text_scope")
                        == "full_text"
                    ):
                        successful_works += 1

                logger.info(
                    "[OpenAlex FullText] "
                    "Ditemukan: %s | "
                    "Percobaan PDF: %s | "
                    "Full text berhasil: %s | "
                    "Abstrak/fallback: %s",
                    len(results),
                    attempted_works,
                    successful_works,
                    len(results) - successful_works,
                )

                print(
                    "[OpenAlex FullText] "
                    f"Kandidat: {len(results)} | "
                    f"Dicoba: {attempted_works} | "
                    f"Berhasil: {successful_works}"
                )

                return results

            if response.status_code in (
                429,
                500,
                502,
                503,
                504,
            ):
                backoff = retry_delay(response.headers.get("Retry-After"), attempt)
                retry = attempt < 2 and backoff <= 5
                search_logger.warning(
                    "[OpenAlex] http_status=%d retry=%s backoff_s=%.2f",
                    response.status_code, retry, backoff,
                )

                if not retry:
                    break
                bounded_search_sleep(backoff, deadline)
                continue

            logger.error(
                "[OpenAlex] Request ditolak HTTP %s",
                response.status_code,
            )
            
            raise RuntimeError(
                "Pencarian OpenAlex gagal: "
                f"server mengembalikan HTTP {response.status_code}. "
                "Scan dibatalkan agar hasil tidak parsial."
            )

        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
        ) as error:
            retry = attempt < 2
            backoff = retry_delay(None, attempt) if retry else 0
            search_logger.warning(
                "[OpenAlex] attempt=%d/3 exception=%s duration_ms=%.0f retry=%s backoff_s=%.2f",
                attempt + 1, type(error).__name__, (time.monotonic() - started) * 1000,
                retry, backoff,
            )

            if retry:
                bounded_search_sleep(backoff, deadline)

        except (
            ValueError,
            TypeError,
            KeyError,
        ) as exc:
            search_logger.warning("[OpenAlex] response_invalid exception=%s", type(exc).__name__)

            raise RuntimeError(
                "Pencarian OpenAlex gagal: "
                "respons dari server tidak dapat diproses. "
                "Scan dibatalkan agar hasil tidak parsial."
            ) from exc

        except requests.RequestException as error:
            search_logger.warning(
                "[OpenAlex] attempt=%d/3 exception=%s duration_ms=%.0f retry=False",
                attempt + 1, type(error).__name__, (time.monotonic() - started) * 1000,
            )
            raise

    logger.warning("OpenAlex tidak tersedia setelah %d percobaan", attempt + 1)
    raise RuntimeError("Pencarian OpenAlex gagal: layanan tidak tersedia.")

