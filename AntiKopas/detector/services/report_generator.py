
"""
ANTIKOPAS
PDF Similarity Report Generator
Cloudflare BGE-M3 + Academic CrossEncoder V2

Kompatibel dengan views.py:

generate_report(
    output_path,
    title,
    similarity_index,
    total_chunks,
    matched_chunks,
    matched_sources,
    source_similarities=None,
    chunks=None,
    *,
    provider_stats=None,
)

Catatan:
- Similarity Index = cakupan chunk cocok.
- Bukan persentase plagiarisme.
- Skor embedding dan CrossEncoder bukan persentase.
- Bukti berasal dari hasil pipeline, bukan teks buatan.
"""

import re
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, urlparse
from uuid import uuid4
from xml.sax.saxutils import escape, quoteattr

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    ParagraphStyle,
    getSampleStyleSheet,
)
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.graphics.shapes import Drawing, Rect
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
    CondPageBreak,
    KeepTogether,
    PageBreak,
)


# ==================================================
# 1. KONFIGURASI
# ==================================================

NAVY = colors.HexColor("#152B45")
BLUE = colors.HexColor("#2369A8")
TEAL = colors.HexColor("#16847F")

LIGHT_BLUE = colors.HexColor("#EDF4FA")
LIGHT_GRAY = colors.HexColor("#F3F6F9")

DARK_TEXT = colors.HexColor("#263445")
MUTED = colors.HexColor("#637487")
BORDER = colors.HexColor("#DCE4ED")

PAGE_WIDTH, PAGE_HEIGHT = A4

LEFT_MARGIN = 19 * mm
RIGHT_MARGIN = 19 * mm
TOP_MARGIN = 26 * mm
BOTTOM_MARGIN = 23 * mm

CONTENT_WIDTH = (
    PAGE_WIDTH - LEFT_MARGIN - RIGHT_MARGIN
)

MAX_EVIDENCE_PER_SOURCE = 2
MAX_EVIDENCE_CHARACTERS = 650

# Nomor sumber selalu ikut ditampilkan agar warna bukan satu-satunya penanda.
SOURCE_COLORS = ("#C23B43", "#087FAA", "#7556AB", "#147D69", "#A26013", "#AD427C")


class NumberedReportCanvas(Canvas):
    """Tambahkan total halaman setelah seluruh isi laporan selesai ditata."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._report_pages = []
        self._page_bookmarks = []

    def bookmarkHorizontalAbsolute(self, key, top, left=0, fit="XYZ", **kwargs):
        # The PDF page reference advances during replay, not during layout.
        self._page_bookmarks.append((key, top, left, fit, kwargs))

    def showPage(self):
        self._report_pages.append(dict(self.__dict__))
        self._page_bookmarks = []
        self._startPage()

    def save(self):
        page_count = len(self._report_pages)
        for state in self._report_pages:
            self.__dict__.update(state)
            for key, top, left, fit, options in self._page_bookmarks:
                super().bookmarkHorizontalAbsolute(key, top, left=left, fit=fit, **options)
            self.saveState()
            self.setFillColor(MUTED)
            self.setFont(FONT_REGULAR, 7)
            self.drawRightString(
                PAGE_WIDTH - RIGHT_MARGIN, 12 * mm,
                f"Halaman {self._pageNumber} dari {page_count}",
            )
            self.restoreState()
            super().showPage()
        super().save()


# ==================================================
# 2. FONT
# ==================================================

def setup_fonts():
    candidates = [
        (
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("C:/Windows/Fonts/arialbd.ttf"),
        ),
        (
            Path("C:/Windows/Fonts/calibri.ttf"),
            Path("C:/Windows/Fonts/calibrib.ttf"),
        ),
        (
            Path(
                "/usr/share/fonts/truetype/"
                "dejavu/DejaVuSans.ttf"
            ),
            Path(
                "/usr/share/fonts/truetype/"
                "dejavu/DejaVuSans-Bold.ttf"
            ),
        ),
    ]

    for regular, bold in candidates:
        if not regular.is_file() or not bold.is_file():
            continue

        try:
            if "AntiKopas-Regular" not in (
                pdfmetrics.getRegisteredFontNames()
            ):
                pdfmetrics.registerFont(
                    TTFont(
                        "AntiKopas-Regular",
                        str(regular),
                    )
                )

            if "AntiKopas-Bold" not in (
                pdfmetrics.getRegisteredFontNames()
            ):
                pdfmetrics.registerFont(
                    TTFont(
                        "AntiKopas-Bold",
                        str(bold),
                    )
                )

            pdfmetrics.registerFontFamily(
                "AntiKopas-Regular",
                normal="AntiKopas-Regular",
                bold="AntiKopas-Bold",
                italic="AntiKopas-Regular",
                boldItalic="AntiKopas-Bold",
            )

            return "AntiKopas-Regular", "AntiKopas-Bold"

        except Exception as error:
            print("[Report] Font fallback:", error)

    return "Helvetica", "Helvetica-Bold"


FONT_REGULAR, FONT_BOLD = setup_fonts()


# ==================================================
# 3. HELPER
# ==================================================

def readable_text(value, limit=None):
    text = re.sub(
        r"\s+",
        " ",
        str(value or ""),
    ).strip()

    if limit and len(text) > limit:
        return text[:limit].rstrip() + "..."

    return text


def safe_text(value, default="-"):
    text = readable_text(value)
    return escape(text) if text else default


def safe_number(value, default=0.0):
    try:
        result = float(value)

        if not (
            float("-inf") < result < float("inf")
        ):
            return default

        return result

    except (TypeError, ValueError):
        return default


def percentage_value(value):
    """
    Mendukung pemanggilan lama:
    0.50 -> 50.00

    Dan nilai API:
    50.0 -> 50.00
    """
    number = safe_number(value)

    if 0 <= number <= 1:
        number *= 100

    return max(0.0, min(100.0, number))


def valid_url(value):
    url = str(value or "").strip()

    if not url or len(url) > 2048:
        return ""

    try:
        parsed = urlparse(url)
    except ValueError:
        return ""

    if parsed.scheme.lower() not in (
        "http",
        "https",
    ):
        return ""

    return url if parsed.netloc else ""


def url_paragraph(value, style):
    url = valid_url(value)

    if not url:
        return Paragraph(
            safe_text(value),
            style,
        )

    markup = (
        f"<link href={quoteattr(url)} "
        f"color='#2369A8'>"
        f"{safe_text(url)}"
        "</link>"
    )

    return Paragraph(markup, style)


def normalized_doi(value):
    doi = str(value or "").strip().casefold()

    doi = re.sub(
        r"^(?:https?://(?:dx\.)?doi\.org/"
        r"|doi\s*:\s*)",
        "",
        doi,
    )

    return doi.rstrip(".,;)]}")


def matches_same_source(left, right):
    if not (
        isinstance(left, dict)
        and isinstance(right, dict)
    ):
        return False

    left_doi = normalized_doi(left.get("doi"))
    right_doi = normalized_doi(right.get("doi"))

    if left_doi and right_doi:
        return left_doi == right_doi

    left_id = readable_text(
        left.get("openalex_id")
        or left.get("source_id")
    ).casefold()

    right_id = readable_text(
        right.get("openalex_id")
        or right.get("source_id")
    ).casefold()

    if left_id and right_id:
        return left_id == right_id

    left_title = readable_text(
        left.get("title")
    ).casefold()

    right_title = readable_text(
        right.get("title")
    ).casefold()

    return bool(
        left_title
        and right_title
        and left_title == right_title
    )


def find_source_statistics(
    source,
    source_similarities,
):
    if not isinstance(
        source_similarities,
        (list, tuple),
    ):
        return None

    for item in source_similarities:
        if matches_same_source(source, item):
            return item

    return None


def embedding_model_name(match):
    """
    Identifikasi model berdasarkan metadata hasil
    scanning, bukan asumsi dari nama field lama.
    """

    if not isinstance(match, dict):
        return "Embedding model tidak diketahui"

    model = readable_text(
        match.get("embedding_model")
    ).casefold()

    if "bge-m3" in model:
        return "Cloudflare BGE-M3"

    if "minilm" in model:
        return "MiniLM"

    if model:
        return readable_text(
            match.get("embedding_model")
        )

    # Jika tidak ada metadata, jangan menamai
    # skor lama sebagai BGE-M3 secara otomatis.
    return "Embedding model tidak diketahui"


def embedding_score_value(match):
    if not isinstance(match, dict):
        return None

    score = match.get("embedding_score")

    if score is None:
        score = match.get("minilm_score")

    if score is None:
        return None

    return safe_number(score)


def collect_source_evidence(source, chunks):
    """Select existing evidence for the report without inferring text alignment."""
    if not isinstance(chunks, (list, tuple)):
        return [], False
    evidence = []
    for chunk in chunks or ():
        if not isinstance(chunk, dict):
            continue
        document_text = str(chunk.get("chunk_text") or "")
        if not document_text.strip():
            continue
        for match in chunk.get("matches") or []:
            if not matches_same_source(source, match) or not match.get("matched"):
                continue
            source_text = str(match.get("source_excerpt") or "")
            if source_text.strip():
                evidence.append({
                    "document_text": document_text,
                    "source_text": source_text,
                    "cross_score": match.get("cross_score"),
                    "text_alignment": match.get("text_alignment"),
                    "semantic_match": match.get("evidence_validation") == "semantic_candidate",
                    "review_suggested": match.get("review_suggested") is True,
                })

    evidence.sort(key=lambda item: safe_number(item["cross_score"], default=float("-inf")), reverse=True)
    selected = evidence[:MAX_EVIDENCE_PER_SOURCE]
    return [format_evidence(item) for item in selected], len(selected) < len(evidence)


def excerpt_end(text):
    if len(text) <= MAX_EVIDENCE_CHARACTERS:
        return len(text)
    end = MAX_EVIDENCE_CHARACTERS
    # Prefer an intact word at the edge while bounding even unbroken strings.
    if not text[end].isspace():
        boundary = text.rfind(" ", end - 60, end)
        if boundary >= 0:
            return boundary
    return end


def format_evidence(item):
    texts = (item["document_text"], item["source_text"])
    ends = [excerpt_end(text) for text in texts]
    spans = [[], []]
    alignment = item["text_alignment"]
    if isinstance(alignment, list):
        for entry in alignment:
            if not isinstance(entry, dict):
                continue
            pairs = [(entry.get(f"{side}_start"), entry.get(f"{side}_end")) for side in ("document", "source")]
            if not all(type(start) is int and type(end) is int and 0 <= start < end <= limit
                       for (start, end), limit in zip(pairs, ends)):
                continue
            matches = [readable_text(text[start:end]).casefold() for text, (start, end) in zip(texts, pairs)]
            if matches[0] != matches[1] or not re.search(r"\w", matches[0]):
                continue
            for side, span in enumerate(pairs):
                spans[side].append(span)

    markup = []
    for text, end, text_spans in zip(texts, ends, spans):
        parts, cursor = [], 0
        for start, stop in sorted(text_spans):
            if start < cursor:
                continue
            parts.extend((
                escape(text[cursor:start]),
                '<span backColor="#EDF4FA"><b>' + escape(text[start:stop]) + '</b></span>',
            ))
            cursor = stop
        parts.append(escape(text[cursor:end].rstrip()))
        markup.append("".join(parts) + ("..." if end < len(text) else ""))

    labels = []
    if spans[0]:
        labels.append("Kemiripan tekstual")
    elif item["semantic_match"]:
        labels.append("Kemiripan semantik")
    if item["review_suggested"]:
        labels.append("Perlu tinjauan")
    return (*markup, " · ".join(labels), any(end < len(text) for text, end in zip(texts, ends)))



def detect_pipeline_model(chunks):
    """
    Nama model yang diketahui dari hasil scanning.
    """

    if not isinstance(chunks, (list, tuple)):
        return "Tidak tersedia"

    models = set()

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue

        for match in chunk.get("matches") or []:
            if not isinstance(match, dict):
                continue

            if not match.get("matched", False):
                continue

            models.add(
                embedding_model_name(match)
            )

    models.discard(
        "Embedding model tidak diketahui"
    )

    if not models:
        return "Tidak tercatat dalam hasil"

    return ", ".join(sorted(models))


# ==================================================
# 4. STYLE
# ==================================================

def build_styles():
    base = getSampleStyleSheet()
    styles = {}

    styles["brand"] = ParagraphStyle(
        "AKBrand",
        parent=base["Title"],
        fontName=FONT_BOLD,
        fontSize=20,
        leading=25,
        alignment=TA_LEFT,
        textColor=NAVY,
        spaceAfter=4,
    )

    styles["subtitle"] = ParagraphStyle(
        "AKSubtitle",
        parent=base["Normal"],
        fontName=FONT_REGULAR,
        fontSize=10,
        leading=15,
        alignment=TA_LEFT,
        textColor=MUTED,
        spaceAfter=14,
    )

    styles["heading"] = ParagraphStyle(
        "AKHeading",
        parent=base["Heading2"],
        fontName=FONT_BOLD,
        fontSize=11.5,
        leading=16,
        textColor=NAVY,
        spaceBefore=14,
        spaceAfter=8,
    )

    styles["body"] = ParagraphStyle(
        "AKBody",
        parent=base["Normal"],
        fontName=FONT_REGULAR,
        fontSize=9,
        leading=14,
        textColor=DARK_TEXT,
        spaceAfter=5,
        splitLongWords=True,
    )

    styles["small"] = ParagraphStyle(
        "AKSmall",
        parent=styles["body"],
        fontSize=8,
        leading=12,
        textColor=MUTED,
        spaceAfter=3,
    )

    styles["label"] = ParagraphStyle(
        "AKLabel",
        parent=styles["body"],
        fontName=FONT_BOLD,
        fontSize=8.5,
        textColor=NAVY,
        spaceAfter=0,
    )

    styles["score"] = ParagraphStyle(
        "AKScore",
        parent=base["Title"],
        fontName=FONT_BOLD,
        fontSize=31,
        leading=37,
        alignment=TA_CENTER,
        textColor=TEAL,
        spaceAfter=2,
    )

    styles["score_label"] = ParagraphStyle(
        "AKScoreLabel",
        parent=styles["small"],
        alignment=TA_CENTER,
        fontSize=9,
        leading=14,
    )

    styles["source_title"] = ParagraphStyle(
        "AKSourceTitle",
        parent=styles["body"],
        fontName=FONT_BOLD,
        fontSize=9.5,
        leading=15,
        textColor=NAVY,
        spaceAfter=7,
    )

    styles["evidence"] = ParagraphStyle(
        "AKEvidence",
        parent=styles["body"],
        fontSize=8.5,
        leading=13,
        spaceAfter=0,
    )

    styles["note"] = ParagraphStyle(
        "AKNote",
        parent=styles["body"],
        fontSize=8,
        leading=11,
        textColor=MUTED,
    )

    return styles


# ==================================================
# 5. HEADER / FOOTER
# ==================================================

def draw_page_decoration(canvas, doc):
    canvas.saveState()

    canvas.setFillColor(MUTED)

    canvas.setFont(FONT_BOLD, 8)
    canvas.drawString(
        LEFT_MARGIN,
        PAGE_HEIGHT - 17 * mm,
        "ANTIKOPAS / LAPORAN KEMIRIPAN",
    )

    canvas.setFont(FONT_REGULAR, 7.5)
    canvas.drawRightString(
        PAGE_WIDTH - RIGHT_MARGIN,
        PAGE_HEIGHT - 17 * mm,
        doc.report_date.strftime("%d-%m-%Y"),
    )

    canvas.setStrokeColor(BORDER)

    canvas.line(
        LEFT_MARGIN, PAGE_HEIGHT - 20 * mm,
        PAGE_WIDTH - RIGHT_MARGIN, PAGE_HEIGHT - 20 * mm,
    )

    canvas.line(
        LEFT_MARGIN,
        17 * mm,
        PAGE_WIDTH - RIGHT_MARGIN,
        17 * mm,
    )

    canvas.setFont(FONT_REGULAR, 7)
    canvas.setFillColor(MUTED)

    canvas.drawString(
        LEFT_MARGIN,
        12 * mm,
        "AntiKopas | Hasil pemeriksaan kemiripan dokumen",
    )

    canvas.restoreState()


# ==================================================
# 6. KOMPONEN
# ==================================================

def section_heading(text, styles):
    return Paragraph(
        safe_text(text),
        styles["heading"],
    )


def make_progress_bar(percent):
    width = CONTENT_WIDTH
    height = 9 * mm

    drawing = Drawing(width, height)

    drawing.add(
        Rect(
            0,
            0,
            width,
            height,
            rx=3,
            ry=3,
            fillColor=LIGHT_GRAY,
            strokeColor=None,
        )
    )

    fill_width = width * percent / 100

    if fill_width > 0:
        drawing.add(
            Rect(
                0,
                0,
                fill_width,
                height,
                rx=3,
                ry=3,
                fillColor=TEAL,
                strokeColor=None,
            )
        )

    return drawing


def make_detail_table(
    title,
    source_count,
    styles,
):
    data = [
        ("Judul Dokumen", title),
        ("Sumber Terdeteksi", str(source_count)),
        (
            "Waktu Pemeriksaan",
            datetime.now().strftime(
                "%d-%m-%Y %H:%M"
            ),
        ),
    ]

    rows = []

    for label, value in data:
        rows.append([
            Paragraph(
                safe_text(label),
                styles["label"],
            ),
            Paragraph(
                safe_text(value),
                styles["body"],
            ),
        ])

    table = Table(
        rows,
        colWidths=[
            42 * mm,
            CONTENT_WIDTH - 42 * mm,
        ],
        hAlign="LEFT",
    )

    table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, -1),
                LIGHT_GRAY,
            ),
            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "TOP",
            ),
            (
                "LEFTPADDING",
                (0, 0),
                (-1, -1),
                10,
            ),
            (
                "RIGHTPADDING",
                (0, 0),
                (-1, -1),
                10,
            ),
            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                7,
            ),
            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                7,
            ),
            (
                "LINEBELOW",
                (0, 0),
                (-1, -2),
                0.5,
                BORDER,
            ),
        ])
    )

    return table


def make_evidence_table(item, styles):
    doc_excerpt = readable_text(
        item.get("document_text"),
        MAX_EVIDENCE_CHARACTERS,
    )

    source_excerpt = readable_text(
        item.get("source_text"),
        MAX_EVIDENCE_CHARACTERS,
    )

    rows = [
        [
            Paragraph(
                "<b>Cuplikan Dokumen</b>",
                styles["label"],
            )
        ],
        [
            Paragraph(
                safe_text(doc_excerpt),
                styles["evidence"],
            )
        ],
        [
            Paragraph(
                "<b>Cuplikan Teks Sumber</b>",
                styles["label"],
            )
        ],
        [
            Paragraph(
                safe_text(source_excerpt),
                styles["evidence"],
            )
        ],
    ]

    table = Table(
        rows,
        colWidths=[
            CONTENT_WIDTH - 15 * mm
        ],
        hAlign="LEFT",
    )

    table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                LIGHT_BLUE,
            ),
            (
                "BACKGROUND",
                (0, 2),
                (-1, 2),
                LIGHT_BLUE,
            ),
            (
                "BOX",
                (0, 0),
                (-1, -1),
                0.6,
                BORDER,
            ),
            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "TOP",
            ),
            (
                "LEFTPADDING",
                (0, 0),
                (-1, -1),
                9,
            ),
            (
                "RIGHTPADDING",
                (0, 0),
                (-1, -1),
                9,
            ),
            (
                "TOPPADDING",
                (0, 0),
                (-1, -1),
                6,
            ),
            (
                "BOTTOMPADDING",
                (0, 0),
                (-1, -1),
                6,
            ),
        ])
    )

    return table


def source_scope_label(value):
    """Ubah metadata cakupan sumber menjadi label yang mudah dipahami."""

    scope = (
        readable_text(value)
        .casefold()
        .replace("-", "_")
        .replace(" ", "_")
    )

    if scope in {
        "full_text",
        "fulltext",
        "full_text_accessible",
        "fulltext_success",
    }:
        return "Teks lengkap"

    if scope in {"abstract", "abstract_only"}:
        return "Abstrak"

    return ""


def add_evidence(elements, evidence, styles):
    if not evidence:
        return

    elements.append(Spacer(1, 4 * mm))

    elements.append(
        Paragraph(
            "<b>BUKTI KEMIRIPAN TEKS</b>",
            styles["body"],
        )
    )

    for item in evidence:
        elements.append(
            CondPageBreak(55 * mm)
        )

        elements.append(
            make_evidence_table(item, styles)
        )

        scope_label = source_scope_label(
            item.get("text_scope")
        )

        if scope_label:
            elements.append(
                Spacer(1, 2 * mm)
            )
            elements.append(
                Paragraph(
                    f"<b>Cakupan sumber:</b> {safe_text(scope_label)}",
                    styles["small"],
                )
            )

        elements.append(
            Spacer(1, 4 * mm)
        )


# ==================================================
# 7. GENERATE REPORT
# ==================================================

def generate_report(
    output_path,
    title,
    similarity_index,
    total_chunks,
    matched_chunks,
    matched_sources,
    source_similarities=None,
    chunks=None,
    *,
    provider_stats=None,
    source_search=None,
    report_id=None,
    checked_at=None,
):
    """Laporan ringkasan dan bukti; kontrak data dari views.py tetap sama."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    valid_sources = [
        source for source in (matched_sources or []) if isinstance(source, dict)
    ] if isinstance(matched_sources, (list, tuple)) else []
    styles = build_styles()
    score_percent = percentage_value(similarity_index)
    total_chunks = max(0, int(safe_number(total_chunks)))
    matched_chunks = max(0, int(safe_number(matched_chunks)))
    title_style = ParagraphStyle(
        "AKDocumentTitle", parent=styles["source_title"],
        fontSize=13, leading=18, spaceAfter=14,
    )
    metric_style = ParagraphStyle(
        "AKMetric", parent=styles["score"], fontSize=25, leading=32,
        textColor=NAVY, spaceAfter=4,
    )
    badge_style = ParagraphStyle(
        "AKSourceNumber", parent=styles["body"], fontName=FONT_BOLD,
        textColor=colors.white, alignment=TA_CENTER, spaceAfter=0,
    )
    source_percent_style = ParagraphStyle(
        "AKSourcePercent", parent=styles["body"], fontName=FONT_BOLD,
        fontSize=13, leading=18, spaceAfter=0,
    )
    summary_title_style = ParagraphStyle(
        "AKSummarySource", parent=styles["source_title"], leading=13.5, spaceAfter=3,
    )
    summary_metadata_style = ParagraphStyle(
        "AKSummaryMetadata", parent=styles["small"], fontSize=7.75, leading=10.5, spaceAfter=1,
    )
    doc = SimpleDocTemplate(
        str(output_path), pagesize=A4,
        rightMargin=RIGHT_MARGIN, leftMargin=LEFT_MARGIN,
        topMargin=TOP_MARGIN, bottomMargin=BOTTOM_MARGIN,
        title="AntiKopas - Laporan Kemiripan Dokumen", author="AntiKopas",
        subject="Ringkasan hasil dan sumber kemiripan",
    )
    doc.report_date = checked_at or datetime.now()
    report_id = report_id or f"AK-{uuid4().hex[:12].upper()}"
    elements = [
        Spacer(1, 5 * mm),
        Paragraph("ANTIKOPAS LAPORAN KEMIRIPAN", styles["brand"]),
        Paragraph("Laporan hasil pemeriksaan kemiripan dokumen akademik", styles["subtitle"]),
        Paragraph(safe_text(title, "Dokumen tanpa judul"), title_style),
        Paragraph(f"ID laporan: {safe_text(report_id)}", styles["small"]),
        Spacer(1, 2 * mm),
    ]
    metrics = []
    for value, label in [
        (f"{score_percent:.2f}%", "KEMIRIPAN DOKUMEN"),
        (str(len(valid_sources)), "SUMBER COCOK"),
    ]:
        metrics.append([
            Paragraph(value, metric_style), Paragraph(label, styles["score_label"]),
        ])
    summary = Table([metrics], colWidths=[CONTENT_WIDTH / 2] * 2, hAlign="LEFT")
    summary.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_GRAY),
        ("BACKGROUND", (0, 0), (0, 0), LIGHT_BLUE),
        ("BOX", (0, 0), (-1, -1), 0.6, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 14),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
    ]))
    elements.extend([
        summary, Spacer(1, 4 * mm),
        Paragraph(
            "Persentase menunjukkan kemiripan tulisan dengan sumber yang ditemukan. "
            "Hasil ini perlu ditinjau kembali dan bukan keputusan plagiarisme. "
            "Nilai 0% tidak menjamin dokumen bebas kemiripan.",
            styles["note"],
        ),
    ])
    if source_search and source_search.get("partial"):
        elements.append(Paragraph(
            "Pencarian sumber belum lengkap. Sebagian sumber mungkin belum tercakup dalam hasil ini.",
            styles["note"],
        ))
    if source_search and source_search.get("stored_sources"):
        elements.append(Paragraph(
            "Pemeriksaan ini menggunakan sumber yang tersimpan dari pencarian sebelumnya.",
            styles["note"],
        ))
    elements.append(section_heading("SUMBER AKADEMIK / RINGKASAN", styles))
    if valid_sources:
        elements.append(Paragraph(
            "Persentase antarsumber dapat tumpang tindih jika bagian dokumen yang sama cocok "
            "dengan beberapa sumber. Persentase tersebut tidak dapat dijumlahkan langsung.",
            styles["note"],
        ))
    source_rows = []
    for source in valid_sources:
        stats = find_source_statistics(source, source_similarities)
        coverage = safe_number(stats.get("similarity_percentage"), None) if stats else None
        source_rows.append((source, coverage))
    source_rows.sort(key=lambda row: (row[1] is None, -(row[1] or 0)))

    evidence_groups = []
    excerpts_selected = False
    for number, (source, coverage) in enumerate(source_rows, start=1):
        color = SOURCE_COLORS[(number - 1) % len(SOURCE_COLORS)]
        coverage_label = f"{coverage:.2f}%" if coverage is not None else "-"
        title_text = readable_text(source.get("title"), limit=360)
        title_markup = safe_text(title_text, "Judul tidak tersedia")
        number_markup = str(number)
        evidence, omitted = collect_source_evidence(source, chunks)
        if evidence:
            title_markup = (
                f'<a name="summary-source-{number}"/>'
                f'<link href="#evidence-source-{number}">{title_markup}</link>'
            )
            number_markup = f'<link href="#evidence-source-{number}">{number}</link>'
            evidence_groups.append((number, title_text, color, evidence))
            excerpts_selected |= omitted or any(item[3] for item in evidence)
        details = [Paragraph(title_markup, summary_title_style)]
        authors = source.get("authors")
        if isinstance(authors, (list, tuple)):
            names = [readable_text(name, limit=100) for name in authors if isinstance(name, str) and name.strip()]
            if names:
                author_text = ", ".join(names[:4]) + (" dkk." if len(names) > 4 else "")
                details.append(Paragraph(f"Penulis: {safe_text(author_text)}", summary_metadata_style))
        year = safe_text(source.get("year"), "Tidak tercatat")
        details.append(Paragraph(f"Tahun: {year} | Sumber akademik", summary_metadata_style))
        doi = source.get("doi")
        doi_value = re.sub(r"^doi\s*:\s*", "", readable_text(doi), flags=re.IGNORECASE)
        link = valid_url(doi)
        if not link and re.fullmatch(r"10\.\d{4,9}/\S+", doi_value):
            link = "https://doi.org/" + quote(doi_value, safe="/:;()")
        link = link or valid_url(source.get("url"))
        if link:
            details.append(url_paragraph(link, summary_metadata_style))
        row = Table([[
            Paragraph(f"<nobr>{number_markup}</nobr>", badge_style),
            Paragraph(f'<nobr><font color="{color}">{coverage_label}</font></nobr>', source_percent_style),
            details,
        ]], colWidths=[30, 74, CONTENT_WIDTH - 104], hAlign="LEFT")
        row.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), colors.HexColor(color)),
            ("LINEBELOW", (1, 0), (-1, -1), 0.5, BORDER),
            ("VALIGN", (0, 0), (1, 0), "MIDDLE"),
            ("VALIGN", (2, 0), (2, 0), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (1, 0), (1, 0), 9),
        ]))
        elements.extend([row, Spacer(1, 1 * mm)])
    if not valid_sources:
        elements.append(Paragraph(
            "Tidak ditemukan sumber dengan kemiripan yang sesuai "
            "pada pemeriksaan ini.", styles["body"],
        ))
    if valid_sources and not evidence_groups:
        elements.append(Paragraph(
            "Cuplikan pembanding belum tersedia pada laporan ini. "
            "Tanda '-' berarti persentase sumber tidak tersedia.", styles["note"],
        ))
    evidence_intro = []
    if evidence_groups:
        elements.append(PageBreak())
        evidence_intro = [
            Paragraph("BUKTI KEMIRIPAN TEKS", styles["brand"]),
            Paragraph(
                "Bandingkan cuplikan dokumen dengan sumber bernomor dan berwarna sama.",
                styles["subtitle"],
            ),
        ]
        if excerpts_selected:
            evidence_intro.append(Paragraph(
                "Laporan ini menampilkan cuplikan terpilih dari bukti kemiripan.",
                styles["note"],
            ))
    for number, source_title, color, evidence in evidence_groups:
        ink = colors.HexColor(color)
        tint = colors.Color(
            0.93 + ink.red * 0.07, 0.93 + ink.green * 0.07, 0.93 + ink.blue * 0.07,
        )
        document_style = ParagraphStyle(
            f"AKExcerpt{number}", parent=styles["body"],
            backColor=tint, borderColor=ink, borderWidth=0.5,
            borderPadding=9, spaceBefore=4, spaceAfter=15,
        )
        for example, (document_markup, source_markup, labels, _) in enumerate(evidence, start=1):
            pair = evidence_intro
            evidence_intro = []
            if example == 1:
                pair.append(Paragraph(
                    f'<a name="evidence-source-{number}"/>'
                    f'<font color="{color}">[{number}]</font> ' +
                    safe_text(source_title, "Judul tidak tersedia"), title_style,
                ))
            caption = f"CUPLIKAN {example}" if example == 1 else f"CUPLIKAN {example} · SUMBER [{number}]"
            pair.append(Paragraph(
                caption + f'&nbsp;&nbsp;<font size="7.5"><link href="#summary-source-{number}" '
                'color="#2369A8">Kembali ke ringkasan sumber</link></font>',
                styles["label"],
            ))
            if labels:
                pair.append(Paragraph(labels, styles["small"]))
            pair.extend([
                Spacer(1, 3 * mm),
                Paragraph(
                    f'<b><font color="{color}">[{number}] Dokumen yang diperiksa</font></b><br/>' +
                    document_markup, document_style,
                ),
                Paragraph(f"CUPLIKAN SUMBER [{number}]", styles["label"]),
                Spacer(1, 2 * mm),
                Paragraph(source_markup, styles["body"]),
                Spacer(1, 3 * mm),
                HRFlowable(width="100%", thickness=0.5, color=BORDER),
                Spacer(1, 5 * mm),
            ])
            elements.append(KeepTogether(pair))
    doc.build(
        elements, onFirstPage=draw_page_decoration,
        onLaterPages=draw_page_decoration, canvasmaker=NumberedReportCanvas,
    )
    print("[AntiKopas Report] PDF dibuat:", output_path)
    print("[AntiKopas Report] Semantic Coverage:", f"{score_percent:.2f}%")
    print("[AntiKopas Report] Sumber:", len(valid_sources))
    if provider_stats:
        print("[AntiKopas Report] Kontribusi penyedia:", provider_stats)
    return str(output_path)
