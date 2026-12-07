import json
import re
import pymupdf as fitz


def _clean_text(raw: str) -> str:
    cleaned = raw.replace("\u200b", " ").replace("\u00ad", " ")
    return re.sub(r"[ \t]+", " ", cleaned).strip()


def load_pages(pdf_path: str) -> dict[int, str]:
    """
    Mengekstrak teks per halaman dari PDF.
    Jika ada tabel, tabel diekstrak ke dalam format markdown.
    Mengembalikan dict dengan key nomor halaman (1-indexed) dan value teks halaman.
    """
    with fitz.open(pdf_path) as doc:
        pages = {}

        for page_num, page in enumerate(doc, start=1):
            # Coba ekstrak tabel sebagai markdown jika didukung versi PyMuPDF
            table_markdowns = []
            try:
                tabs = page.find_tables()
                for tab in tabs:
                    table_md = _clean_text(tab.to_markdown())
                    table_markdowns.append(table_md)
            except Exception:
                pass

            text = _clean_text(page.get_text())
            if table_markdowns:
                text += "\n\n" + "\n\n".join(table_markdowns)

            pages[page_num] = text

    return pages


def _format_faq_json(data: object) -> str:
    """Mengubah struktur JSON FAQ menjadi teks yang mudah dibaca model."""
    if isinstance(data, list):
        lines = []
        for idx, item in enumerate(data, start=1):
            if isinstance(item, dict):
                q = item.get("question") or item.get("q") or item.get("pertanyaan") or item.get("title")
                a = item.get("answer") or item.get("a") or item.get("jawaban") or item.get("content")
                if q and a:
                    lines.append(f"Q{idx}: {str(q).strip()}\nA{idx}: {str(a).strip()}")
                    continue
            lines.append(json.dumps(item, ensure_ascii=False))
        return "\n\n".join(lines)
    if isinstance(data, dict):
        return json.dumps(data, ensure_ascii=False, indent=2)
    return str(data)


def load_faq_text(filepath: str) -> str:
    """
    Membaca file FAQ (.pdf, .txt, .md, .json) sebagai satu blok teks utuh tanpa penomoran halaman.
    """
    lower = filepath.lower()
    if lower.endswith(".pdf"):
        pages = load_pages(filepath)
        return "\n\n".join(text for text in pages.values() if text.strip()).strip()

    with open(filepath, "r", encoding="utf-8") as f:
        raw = f.read().strip()

    if lower.endswith(".json") and raw:
        try:
            return _format_faq_json(json.loads(raw)).strip()
        except json.JSONDecodeError:
            pass

    return _clean_text(raw)
