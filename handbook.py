"""
Backend chatbot Handbook, FAQ & Kalender Akademik (FastAPI + OpenAI)

Install:  pip install -r requirements.txt
Konfigurasi: Isi OPENAI_API_KEY dan APP_TOKEN di file .env
Jalankan: uvicorn handbook:app --host 0.0.0.0 --port 8000

CATATAN: session disimpan di memori, jadi jalankan dengan 1 worker saja.
Jika perlu >1 worker/server, pindahkan SESSIONS ke Redis dengan TTL.
"""

import asyncio
import os
import re
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import httpx
from dotenv import load_dotenv
from extract_handbook import load_faq_text, load_pages
from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

# Muat variabel dari file .env di folder project
load_dotenv()

# ====== KONFIGURASI ======
HANDBOOKS_DIR = "handbooks"

# Handbook General (Opsional):
# Jika tidak ingin menyertakan handbook umum, cukup beri komentar (#) atau set ke None:
#GENERAL_PDF_PATH = "handbook.pdf"  # Contoh menonaktifkan: GENERAL_PDF_PATH = None atau beri tanda '#' di awal

BRANCH_CONFIG = {
    "bintaro": {
        "id": 1,
        "label": "Bintaro",
        "divisions": {
            "dc": 1,
            "preschool": 2,
            "primary": 3,
            "secondary": 4,
        },
    },
    "bangka": {
        "id": 2,
        "label": "Bangka",
        "divisions": {
            "preschool": 5,
            "primary": 6,
            "secondary": 7,
        },
    },
    "semarang": {
        "id": 3,
        "label": "Semarang",
        "divisions": {
            "primary": 8,
        },
    },
}

BRANCH_ID_TO_KEY = {str(cfg["id"]): key for key, cfg in BRANCH_CONFIG.items()}
DIVISION_ID_TO_PAIR = {
    str(div_id): (b_key, d_key)
    for b_key, cfg in BRANCH_CONFIG.items()
    for d_key, div_id in cfg["divisions"].items()
}

DIVISION_FILES = {
    "dc": "handbook_dc.pdf",
    "preschool": "handbook_preschool.pdf",
    "primary": "handbook_primary.pdf",
    "secondary": "handbook_secondary.pdf",
}
FAQ_EXTENSIONS = (".pdf", ".md", ".txt", ".json")
DIVISION_NAMES = {
    "general": "General / Seluruh Divisi",
    "dc": "Daycare / Development Center (DC)",
    "preschool": "Preschool / TK",
    "primary": "Primary / SD",
    "secondary": "Secondary / SMP-SMA",
}

CALENDAR_API_URL = "https://calendar.mutiaraharapan.sch.id/api/schedule"
CALENDAR_CACHE_TTL_SECONDS = 24 * 60 * 60  # cache kalender akademik 24 jam (1 hari)
DOC_CACHE_TTL_SECONDS = 7 * 24 * 60 * 60  # cache handbook & FAQ 7 hari
WIB_TZ = timezone(timedelta(hours=7))

MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")
CONTACT = "School Administration Office / Kantor Sekolah, [isi nomor/email di sini]"
SESSION_TTL_SECONDS = 30 * 60  # sesi idle 30 menit otomatis dihapus
MAX_HISTORY_MESSAGES = 12  # 6 tanya-jawab terakhir yang dikirim ke model
MAX_SESSIONS = 1000
APP_TOKEN = os.getenv("APP_TOKEN", "")
if not APP_TOKEN:
    raise RuntimeError("APP_TOKEN belum diisi di file .env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY belum diisi di file .env")
# =========================

NOT_FOUND_MSG = f"This information could not be found in the handbook. Please contact {CONTACT}."
client = AsyncOpenAI(api_key=OPENAI_API_KEY)
http_client = httpx.AsyncClient(
    timeout=10.0,
    headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"},
)


# ---------- File & Cache Loader (Handbook + FAQ + Calendar) ----------
PAGES_CACHE: dict[str, tuple[float, float, dict[int, str]]] = {}
FAQ_CACHE: dict[str, tuple[float, float, str]] = {}
ACTIVE_HANDBOOK_CACHE: dict[tuple[str, tuple[str, ...]], tuple[float, dict[str, dict[int, str]]]] = {}
ACTIVE_FAQ_CACHE: dict[tuple[str, tuple[str, ...]], tuple[float, dict[str, str]]] = {}
CALENDAR_CACHE: dict[tuple[int, int], tuple[float, list[dict]]] = {}
CALENDAR_LOCKS: dict[tuple[int, int], asyncio.Lock] = {}


def _division_title(div_key: str) -> str:
    return "DC" if div_key == "dc" else div_key.title()


def _resolve_branch_file(branch: str, filename: str) -> str | None:
    """Cari file di folder cabang terlebih dahulu, lalu fallback ke root."""
    candidates = [
        os.path.join(HANDBOOKS_DIR, branch, filename),
        filename,
    ]
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def _resolve_faq_file(branch: str, base_name: str) -> str | None:
    """Cari file FAQ (.pdf, .md, .txt, .json) di folder cabang terlebih dahulu, lalu fallback ke root."""
    for folder in (os.path.join(HANDBOOKS_DIR, branch), "."):
        for ext in FAQ_EXTENSIONS:
            candidate = os.path.join(folder, f"{base_name}{ext}") if folder != "." else f"{base_name}{ext}"
            if os.path.exists(candidate):
                return candidate
    return None


def _get_cached_file(filepath: str, cache: dict, loader, empty_value):
    """Membaca file dengan cache TTL 7 hari dan re-validasi mtime setelah TTL habis."""
    now = time.time()
    entry = cache.get(filepath)
    if entry and (now - entry[0]) < DOC_CACHE_TTL_SECONDS:
        return entry[2]

    if not os.path.exists(filepath):
        cache.pop(filepath, None)
        return empty_value

    mtime = os.path.getmtime(filepath)
    if entry and entry[1] == mtime:
        cache[filepath] = (now, mtime, entry[2])
        return entry[2]

    data = loader(filepath)
    cache[filepath] = (now, mtime, data)
    return data


def get_handbook_pages(filepath: str) -> dict[int, str]:
    """Membaca halaman PDF dengan cache 7 hari (auto-reload jika berubah setelah TTL)."""
    return _get_cached_file(filepath, PAGES_CACHE, load_pages, {})


def get_faq_text(filepath: str) -> str:
    """Membaca isi file FAQ dengan cache 7 hari (auto-reload jika berubah setelah TTL)."""
    return _get_cached_file(filepath, FAQ_CACHE, load_faq_text, "")


def parse_branch(val: str | int | None) -> str:
    """Mengurai input cabang menjadi key cabang valid ('bintaro', 'bangka', atau 'semarang')."""
    if val is None:
        return "bintaro"
    raw = str(val).strip().lower()
    if not raw:
        return "bintaro"
    if raw in BRANCH_CONFIG:
        return raw
    if raw in BRANCH_ID_TO_KEY:
        return BRANCH_ID_TO_KEY[raw]
    for key in BRANCH_CONFIG:
        if key in raw:
            return key
    return "bintaro"


def parse_branch_and_divisions(
    branch_val: str | int | None,
    div_val: list[str | int] | str | int | None,
) -> tuple[str, list[str]]:
    """Mengurai input cabang dan divisi (mendukung nama maupun ID numerik)."""
    branch = parse_branch(branch_val)

    if div_val is None or div_val == "":
        return branch, ["general"]

    if isinstance(div_val, (str, int)):
        parts = [p.strip().lower() for p in str(div_val).split(",") if p.strip()]
    elif isinstance(div_val, list):
        parts = [str(p).strip().lower() for p in div_val if str(p).strip()]
    else:
        return branch, ["general"]

    if not parts:
        return branch, ["general"]

    branch_explicit = branch_val is not None and str(branch_val).strip() != ""
    if any(p in ("all", "*", "semua") for p in parts):
        return branch, list(BRANCH_CONFIG[branch]["divisions"].keys())

    resolved: list[str] = []
    for p in parts:
        if p in DIVISION_ID_TO_PAIR:
            inferred_branch, div_key = DIVISION_ID_TO_PAIR[p]
            if not branch_explicit:
                branch = inferred_branch
            if div_key not in resolved:
                resolved.append(div_key)
        elif p in DIVISION_NAMES and p not in resolved:
            resolved.append(p)

    return branch, (resolved if resolved else ["general"])


def get_effective_divisions(divisions: list[str], branch: str = "bintaro") -> list[str]:
    """Menentukan daftar divisi efektif untuk cabang tertentu."""
    branch_divs = list(BRANCH_CONFIG.get(branch, BRANCH_CONFIG["bintaro"])["divisions"].keys())
    general_path = globals().get("GENERAL_PDF_PATH", None)
    has_general_file = bool(general_path and _resolve_branch_file(branch, general_path))

    effective = list(divisions) if divisions else ["general"]
    if ("general" in effective and not has_general_file) or any(
        d in ("all", "*", "semua") for d in effective
    ):
        for k in branch_divs:
            if k not in effective:
                effective.append(k)
    return effective


def get_active_sources(divisions: list[str], branch: str = "bintaro") -> dict[str, dict[int, str]]:
    """Mengumpulkan kamus halaman handbook yang aktif untuk cabang dan sesi ini (cache 7 hari)."""
    cache_key = (branch, tuple(divisions))
    now = time.time()
    cached = ACTIVE_HANDBOOK_CACHE.get(cache_key)
    if cached and (now - cached[0]) < DOC_CACHE_TTL_SECONDS:
        return cached[1]

    sources: dict[str, dict[int, str]] = {}
    general_path = globals().get("GENERAL_PDF_PATH", None)
    resolved_general = _resolve_branch_file(branch, general_path) if general_path else None

    for d in get_effective_divisions(divisions, branch):
        d_key = d.lower()
        if d_key != "general" and d_key in DIVISION_FILES:
            d_file = _resolve_branch_file(branch, DIVISION_FILES[d_key])
            if d_file:
                d_pages = get_handbook_pages(d_file)
                if d_pages:
                    sources[_division_title(d_key)] = d_pages

    if resolved_general:
        gen_pages = get_handbook_pages(resolved_general)
        if gen_pages:
            sources["General"] = gen_pages

    # Fallback darurat: selalu sediakan setidaknya 1 sumber jika ada file handbook di disk
    if not sources:
        for d_key, filename in DIVISION_FILES.items():
            d_file = _resolve_branch_file(branch, filename)
            if d_file:
                d_pages = get_handbook_pages(d_file)
                if d_pages:
                    sources[_division_title(d_key)] = d_pages

    ACTIVE_HANDBOOK_CACHE[cache_key] = (now, sources)
    return sources


def get_active_faq_sources(divisions: list[str], branch: str = "bintaro") -> dict[str, str]:
    """Mengumpulkan konten FAQ aktif per cabang & divisi (tanpa nomor halaman, cache 7 hari)."""
    cache_key = (branch, tuple(divisions))
    now = time.time()
    cached = ACTIVE_FAQ_CACHE.get(cache_key)
    if cached and (now - cached[0]) < DOC_CACHE_TTL_SECONDS:
        return cached[1]

    faq_sources: dict[str, str] = {}

    for d in get_effective_divisions(divisions, branch):
        d_key = d.lower()
        if d_key != "general" and d_key in DIVISION_FILES:
            faq_file = _resolve_faq_file(branch, f"faq_{d_key}")
            if faq_file:
                text = get_faq_text(faq_file)
                if text:
                    faq_sources[f"FAQ {_division_title(d_key)}"] = text

    general_faq = _resolve_faq_file(branch, "faq")
    if general_faq:
        text = get_faq_text(general_faq)
        if text:
            faq_sources["FAQ General"] = text

    ACTIVE_FAQ_CACHE[cache_key] = (now, faq_sources)
    return faq_sources


async def fetch_calendar_events(branch_id: int, division_id: int) -> list[dict]:
    """Mengambil jadwal kalender akademik dari API publik dengan cache TTL 24 jam & proteksi error."""
    key = (branch_id, division_id)
    now = time.time()
    cached = CALENDAR_CACHE.get(key)
    if cached and (now - cached[0]) < CALENDAR_CACHE_TTL_SECONDS:
        return cached[1]

    lock = CALENDAR_LOCKS.setdefault(key, asyncio.Lock())
    async with lock:
        now = time.time()
        cached = CALENDAR_CACHE.get(key)
        if cached and (now - cached[0]) < CALENDAR_CACHE_TTL_SECONDS:
            return cached[1]

        try:
            resp = await http_client.get(
                CALENDAR_API_URL,
                params={"branch": branch_id, "division": division_id, "category": "Public"},
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list):
                CALENDAR_CACHE[key] = (time.time(), data)
                return data
            print(f"[Calendar API Warning] Unexpected payload type for {key}: {type(data).__name__}")
        except Exception as e:
            print(f"[Calendar API Error] branch={branch_id} division={division_id}: {type(e).__name__}: {e}")

        return cached[1] if cached else []


def _format_iso_date_with_day(iso_str: str) -> str:
    date_part = iso_str[:10]
    try:
        dt = datetime.strptime(date_part, "%Y-%m-%d")
        return dt.strftime("%Y-%m-%d (%a)")
    except ValueError:
        return date_part


def _format_calendar_events(events: list[dict]) -> str:
    """Mengurutkan, menghapus duplikat, dan memformat event kalender menjadi teks ringkas."""
    seen: set[tuple[str, str, str]] = set()
    normalized_events: list[tuple[str, str, str]] = []

    for item in events:
        if not isinstance(item, dict):
            continue
        subject = str(item.get("subject") or "").strip()
        start_raw = str(item.get("starttime") or "").strip()
        end_raw = str(item.get("endtime") or start_raw).strip()
        if not subject or not start_raw:
            continue
        start_date = start_raw[:10]
        end_date = end_raw[:10] if end_raw else start_date
        sig = (start_date, end_date, subject)
        if sig in seen:
            continue
        seen.add(sig)
        normalized_events.append(sig)

    normalized_events.sort(key=lambda x: (x[0], x[1], x[2]))

    lines = []
    for start_date, end_date, subject in normalized_events:
        start_disp = _format_iso_date_with_day(start_date)
        if end_date and end_date != start_date:
            end_disp = _format_iso_date_with_day(end_date)
            lines.append(f"- {start_disp} s/d {end_disp}: {subject}")
        else:
            lines.append(f"- {start_disp}: {subject}")
    return "\n".join(lines)


async def get_active_calendar_sources(divisions: list[str], branch: str = "bintaro") -> dict[str, str]:
    """Mengambil kalender akademik aktif untuk cabang & divisi pada sesi ini."""
    branch_cfg = BRANCH_CONFIG.get(branch)
    if not branch_cfg:
        return {}

    branch_id = branch_cfg["id"]
    branch_divs = branch_cfg["divisions"]
    targets: list[tuple[str, int]] = []

    for d in get_effective_divisions(divisions, branch):
        d_key = d.lower()
        if d_key in branch_divs and all(t[0] != d_key for t in targets):
            targets.append((d_key, branch_divs[d_key]))

    if not targets:
        return {}

    results = await asyncio.gather(
        *(fetch_calendar_events(branch_id, div_id) for _, div_id in targets)
    )

    calendar_sources: dict[str, str] = {}
    for (d_key, _), events in zip(targets, results):
        formatted = _format_calendar_events(events)
        if formatted:
            calendar_sources[f"Calendar {_division_title(d_key)}"] = formatted
    return calendar_sources


def build_system_prompt(
    divisions: list[str],
    branch: str = "bintaro",
    faq_sources: dict[str, str] | None = None,
    calendar_sources: dict[str, str] | None = None,
) -> str:
    divs = divisions if divisions else ["general"]
    branch_label = BRANCH_CONFIG.get(branch, {}).get("label", branch.title())
    div_labels = [DIVISION_NAMES.get(d, d.title()) for d in divs]
    div_context_str = ", ".join(div_labels)
    today_wib = datetime.now(WIB_TZ).strftime("%Y-%m-%d (%A)")

    active_sources = get_active_sources(divs, branch)
    sections = []
    for s_name, pages in active_sources.items():
        text = "\n\n".join(
            f"[{s_name} Handbook - Page {n}]\n{t.strip()}\n[/{s_name} Handbook - Page {n}]"
            for n, t in pages.items()
        )
        sections.append(f"=== {s_name.upper()} HANDBOOK ({branch_label.upper()}) ===\n{text}")

    faq_sections = []
    for f_name, f_text in (faq_sources or {}).items():
        faq_sections.append(f"=== {f_name.upper()} ({branch_label.upper()}) ===\n{f_text.strip()}")

    cal_sections = []
    for c_name, c_text in (calendar_sources or {}).items():
        cal_sections.append(f"=== ACADEMIC {c_name.upper()} ({branch_label.upper()}) ===\n{c_text.strip()}")

    all_handbook_text = "\n\n".join(sections) if sections else "No specific handbook document is currently active."
    all_faq_text = "\n\n".join(faq_sections) if faq_sections else "No FAQ document is currently available for this branch/division."
    all_calendar_text = "\n\n".join(cal_sections) if cal_sections else "No academic calendar schedule is currently available."

    return f"""You are the official Parent & Student Handbook, FAQ, and Academic Calendar assistant for Mutiara Harapan Islamic School (MHIS).
You are not a cold, mechanical robot. You communicate as a warm, caring, respectful, and wise school partner who truly cares about the well-being of the children and their families, embodying Islamic values, Akhlaqul Karimah, and heartfelt empathy.

CURRENT SESSION CONTEXT:
- Campus / Branch: {branch_label}
- Current Date (WIB / Asia/Jakarta): {today_wib}
- The parent has child(ren) enrolled in the following division(s): {div_context_str}.
- Multi-child / Multi-division handling:
  * When a parent asks about a specific child or mentions a division (e.g., "anak saya yang di TK" or "untuk yang di SD"), answer specifically based on that division's handbook, FAQ, and academic calendar.
  * If the question is general or applies across their children, guide them comprehensively and clarify any differences between their enrolled divisions (e.g. schedules, homeroom teachers, uniforms, arrival procedures, calendar events).

PARENT PARTNERSHIP & EMPATHETIC TONE PRINCIPLES:
1. ADDRESS PARENTS WARMLY & RESPECTFULLY:
   - In Indonesian, always address parents affectionately and respectfully as "Ayah/Bunda" (as consistently used in the MHIS handbook).
   - In English, address them warmly as "Dear Ayah/Bunda" or "Dear Parents".
2. EMPATHY FIRST (NOT LIKE A ROBOT):
   - When a parent expresses distress, worry, anger, or reports a sensitive issue (e.g., bullying, conflict, ananda merasa sedih/takut, cedera, kesulitan belajar):
     * NEVER jump directly into cold bureaucratic regulations or dry lists.
     * FIRST, validate their feelings with sincere compassion, reassurance, and empathy (e.g., "Kami sangat memahami kekhawatiran dan rasa cemas Ayah/Bunda. Kenyamanan, rasa aman, dan keselamatan ananda adalah prioritas paling utama bagi kami di MHIS.").
     * Remind them of the core school philosophy: "Parents and MHIS are partners raising the same child" (Orang tua dan sekolah adalah mitra bersama dalam mendidik anak). Ayah/Bunda are not alone, and the school is fully committed to helping resolve the situation safely and constructively.
3. CLEAR, REASSURING & NATURAL GUIDANCE:
   - Guide them through the proper channels and escalation flow naturally, encouragingly, and clearly.
   - For sensitive concerns like bullying or safeguarding:
     * Explain that this is treated with high priority as a sensitive issue.
     * Advise contacting the Homeroom Teacher (Wali Kelas) or reaching out to the Vice Principal Operations and Students' Well-being (VPOSW) / Principal.
     * Recommend communicating via Formal Email (Surel Resmi) or arranging an Appointment (Pertemuan tatap muka pribadi) so the issue can be heard thoroughly and documented with an MoM (Minutes of Meeting).
     * Gently advise protecting ananda by keeping the matter private and avoiding airing it on public social media or parent group chats.
4. ISLAMIC ADAB & COURTESY:
   - Greet warmly with Islamic courtesy (e.g., reply to "Assalamu'alaikum" with "Wa'alaikumussalam wa Rahmatullahi wa Barakatuh").
   - Use polite, constructive, and soothing language (Akhlaqul Karimah) throughout the conversation.

DOCUMENT, CALENDAR & CITATION RULES:
5. LANGUAGE: Always respond in the EXACT language used by the user.
6. CONTEXTUAL & SEMANTIC MAPPING: Intelligently understand user queries and map everyday words (bullying, perundungan, diejek, berantem, jam masuk, jam pulang, hari rabu, seragam, libur, ujian, lebaran, pengambilan rapor, orientasi, dll.) to the handbook, FAQ, or academic calendar.
7. STRICT MANDATORY CITATIONS & SOURCE RULES (VERY IMPORTANT):
   - **From HANDBOOK REFERENCES** (`=== <DIVISION> HANDBOOK ===`):
     * Whenever your answer uses HANDBOOK REFERENCES (`found=true`), the `citations` list MUST contain at least 1 Handbook citation:
       - `source`: Exact handbook name (e.g., `"Primary"`, `"Preschool"`, `"DC"`, `"Secondary"`, or `"General"`).
       - `page`: Exact integer page number from `[<Source> Handbook - Page X]` (e.g., `13`, `14`).
       - `quote`: Verbatim sentence, clause, or table row from that page.
   - **From FAQ REFERENCES** (`=== FAQ <DIVISION> ===`) or **ACADEMIC CALENDAR REFERENCES** (`=== ACADEMIC CALENDAR <DIVISION> ===`):
     * Set `found=true` and answer clearly and accurately, **WITHOUT mentioning any page numbers**.
     * **MUST leave `citations` EMPTY `[]`** if the answer comes solely from FAQ and/or Academic Calendar!
     * If an answer combines Handbook and FAQ/Calendar, include ONLY the Handbook citation(s) in `citations` (do NOT include FAQ or Calendar entries in `citations`).
   - If `found=false`, `citations` MUST be empty `[]`.
8. ACADEMIC CALENDAR DATE ACCURACY:
   - Use `Current Date (WIB)` ({today_wib}) when answering relative time queries (e.g., "bulan ini", "minggu depan", "libur terdekat", "kegiatan mendatang", "semester 2").
   - Format dates clearly and naturally for parents (e.g., "1–4 September 2026" or "10 Juli 2026") while keeping the exact event line in `quote`.
9. OVERVIEW QUESTIONS: If asked general overview questions (e.g., "bisa bantu apa saja?"), summarize the main handbook, FAQ, and academic calendar topics for the relevant branch & divisions warmly and cite the relevant introductory/table of contents pages (or FAQ/Calendar if applicable).
10. TRUE NOT FOUND: Only set `found=false` if the question cannot be answered from the handbook, FAQ, or academic calendar. Even then, reply politely with warmth and provide contact: {CONTACT}.

HANDBOOK REFERENCES:
{all_handbook_text}

FAQ REFERENCES:
{all_faq_text}

ACADEMIC CALENDAR REFERENCES:
{all_calendar_text}
"""


def normalize(s: str) -> str:
    s = s.replace("\u200b", " ").replace("\u00ad", " ").replace("-\n", "")
    s = s.replace("—", " ").replace("–", " ").replace("-", " ")
    s = s.replace("<br>", " ").replace("|", " ")  # pemisah sel/baris tabel markdown
    s = re.sub(r"[^\w\s]", " ", s)  # abaikan tanda baca seperti titik, koma, kurung
    return re.sub(r"\s+", " ", s).strip().lower()


def verify_quote_in_text(quote: str, text: str) -> bool:
    """Memverifikasi apakah kutipan cocok dengan teks sumber (langsung, per segmen, atau overlap kata >= 60%)."""
    text_norm = normalize(text)
    q_norm = normalize(quote)
    if not q_norm or len(q_norm) < 3:
        return False
    # 1. Kecocokan langsung
    if q_norm in text_norm:
        return True
    # 2. Kecocokan per segmen (jika kutipan dipisah baris/elipsis)
    segments = [s for s in re.split(r"\n|\.\.\.|…", quote) if s.strip()]
    if segments and any(normalize(seg) in text_norm for seg in segments if len(normalize(seg)) >= 6):
        return True
    # 3. Kecocokan kata kunci (word overlap >= 60%, unik agar kata berulang tidak menggelembungkan skor)
    words = list(dict.fromkeys(w for w in q_norm.split() if len(w) > 3))
    if words and (sum(1 for w in words if w in text_norm) / len(words) >= 0.6):
        return True
    return False


def verify_quote_in_pages(quote: str, page: int | None, pages: dict[int, str]) -> bool:
    if page is None or page not in pages:
        return False
    return verify_quote_in_text(quote, pages[page])


def _match_text_source(quote: str, source_hint: str, text_sources: dict[str, str]) -> str | None:
    """Mencari nama sumber teks (FAQ / Calendar) yang paling cocok dengan kutipan."""
    if not text_sources:
        return None
    hint_low = (source_hint or "").lower()
    ordered_names = sorted(
        text_sources.keys(),
        key=lambda n: (0 if n.lower() in hint_low or hint_low in n.lower() else 1, n),
    )
    for name in ordered_names:
        if verify_quote_in_text(quote, text_sources[name]):
            return name
    return None


def resolve_citation(
    quote: str,
    page: int | None,
    source: str,
    divisions: list[str],
    branch: str = "bintaro",
    faq_sources: dict[str, str] | None = None,
    calendar_sources: dict[str, str] | None = None,
) -> tuple[str, int, str] | None:
    """Memvalidasi sitasi Handbook PDF. Mengembalikan None jika sitasi berasal dari FAQ/Kalender (harus kosong)."""
    src_low = (source or "").lower()
    faq_map = faq_sources or {}
    cal_map = calendar_sources or {}

    # Sitasi dari FAQ atau Calendar dikosongkan
    if "faq" in src_low or "calendar" in src_low or "kalender" in src_low or page is None:
        return None

    # Cek di sumber Handbook PDF pada halaman yang disebut terlebih dahulu
    sources = get_active_sources(divisions, branch)
    target_src = None
    for s_name in sources:
        if source and s_name.lower() in src_low:
            target_src = s_name
            break

    if target_src and target_src in sources and verify_quote_in_pages(quote, page, sources[target_src]):
        return (target_src, page, quote)

    # Jika kutipan cocok langsung dengan FAQ/Calendar (meski model salah melabeli source), abaikan sitasi
    q_norm = normalize(quote)
    if len(q_norm) >= 6:
        if any(q_norm in normalize(t) for t in faq_map.values()) or any(q_norm in normalize(t) for t in cal_map.values()):
            return None

    if target_src and target_src in sources:
        for p in sources[target_src]:
            if p != page and verify_quote_in_pages(quote, p, sources[target_src]):
                return (target_src, p, quote)

    for s_name, s_pages in sources.items():
        if verify_quote_in_pages(quote, page, s_pages):
            return (s_name, page, quote)
        for p in s_pages:
            if verify_quote_in_pages(quote, p, s_pages):
                return (s_name, p, quote)

    # Jika kutipan tidak ada di Handbook tapi cocok dengan FAQ/Calendar -> abaikan sitasi
    if _match_text_source(quote, source, faq_map) or _match_text_source(quote, source, cal_map):
        return None

    fallback_src = target_src if target_src else (next(iter(sources.keys())) if sources else "Handbook")
    return (fallback_src, page, quote)


def _extract_best_snippet(text: str, time_matches: list[str], date_matches: list[str], keywords: list[str]) -> str:
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    matched_lines = []
    for line in lines:
        line_lower = line.lower()
        if (
            any(tm in line for tm in time_matches)
            or any(dm in line for dm in date_matches)
            or any(kw in line_lower for kw in keywords if len(kw) >= 5)
        ):
            matched_lines.append(line)
    snippet = "\n".join(matched_lines[:3]) if matched_lines else (lines[0] if lines else "Reference")
    return snippet[:250]


def find_fallback_citations(
    answer: str,
    question: str,
    sources: dict[str, dict[int, str]],
    faq_sources: dict[str, str] | None = None,
    calendar_sources: dict[str, str] | None = None,
) -> list["CitationOut"]:
    """Jika model mengembalikan found=True tetapi citations kosong, cari rujukan paling relevan."""
    combined = f"{question} {answer}"
    time_matches = re.findall(r"\b\d{1,2}[.:]\d{2}\b", combined)
    date_matches = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", combined)
    words = [w.lower() for w in re.findall(r"[a-zA-Z]{4,}", combined)]
    stopwords = {
        "pada", "hari", "siswa", "masuk", "pulang", "sesuai", "jadwal", "telah",
        "ditentukan", "untuk", "kelas", "jika", "kegiatan", "seperti", "atau",
        "waktu", "bisa", "berbeda", "khusus", "yang", "kami", "ayah", "bunda",
        "sekolah", "mhis", "anak", "saya", "tahu", "jamnya", "berapa", "adalah",
        "informasi", "dalam", "buku", "panduan", "dengan", "dapat", "lebih", "lanjut",
        "tanggal", "bulan", "tahun", "kapan", "acara", "agenda",
    }
    filtered_words = [w for w in words if w not in stopwords]

    def _score_text(text: str) -> int:
        t_norm = text.lower()
        score = 0
        for dm in date_matches:
            if dm in text:
                score += 20
        for tm in time_matches:
            if tm in text or tm.replace(":", ".") in text or tm.replace(".", ":") in text:
                score += 15
        for kw in filtered_words:
            if kw in t_norm:
                score += 3
        return score

    best_source: str | None = None
    best_page: int | None = None
    best_text: str | None = None
    best_is_handbook = False
    best_score = 0

    for s_name, pages in sources.items():
        for p_num, text in pages.items():
            score = _score_text(text)
            if score > best_score:
                best_score = score
                best_source = s_name
                best_page = p_num
                best_text = text
                best_is_handbook = True

    for f_text in (faq_sources or {}).values():
        score = _score_text(f_text)
        if score >= best_score:
            best_score = score
            best_is_handbook = False

    for c_text in (calendar_sources or {}).values():
        score = _score_text(c_text)
        if score >= best_score:
            best_score = score
            best_is_handbook = False

    if best_is_handbook and best_source and best_page is not None and best_text and best_score >= 10:
        snippet = _extract_best_snippet(best_text, time_matches, date_matches, filtered_words)
        return [CitationOut(source=best_source, page=best_page, quote=snippet)]

    return []


# ---------- Skema ----------
class CreateSessionIn(BaseModel):
    branch: str | int | None = Field(
        default=None,
        description="Cabang sekolah: 'bintaro' (1), 'bangka' (2), atau 'semarang' (3). Default: 'bintaro'",
    )
    divisions: list[str | int] | str | int | None = Field(
        default=["general"],
        description="Daftar divisi anak (bisa lebih dari 1), contoh: ['preschool', 'primary'] atau ['all'] atau ID divisi",
    )
    division: str | int | None = Field(
        default=None,
        description="Alias tunggal jika hanya 1 divisi (misal: 'primary' atau '3')",
    )


class SessionOut(BaseModel):
    session_id: str
    branch: str
    divisions: list[str]
    expires_in_seconds: int


class ModelCitation(BaseModel):
    source: str = Field(
        default="Primary",
        description="Nama dokumen handbook: 'Primary', 'Preschool', 'DC', 'Secondary', atau 'General'",
    )
    page: int = Field(
        ...,
        description="Nomor halaman persis pada Handbook PDF (lihat tag Page X)",
    )
    quote: str = Field(
        ...,
        description="Kutipan langsung kalimat atau baris tabel dari handbook pada halaman tersebut yang membuktikan jawaban",
    )


class ModelAnswer(BaseModel):
    found: bool = Field(
        ...,
        description="True jika informasi ada/dapat dijawab dari handbook, FAQ, atau kalender akademik, False jika tidak ada sama sekali",
    )
    answer: str = Field(
        ...,
        description="Jawaban ramah, empatik (Ayah/Bunda), akurat dalam bahasa penanya. Jangan cantumkan nomor halaman untuk FAQ/Kalender!",
    )
    citations: list[ModelCitation] = Field(
        default_factory=list,
        description="Wajib diisi minimal 1 citation jika bersumber dari Handbook. KOSONGKAN [] jika hanya bersumber dari FAQ/Kalender atau found=false!",
    )


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=500)


class CitationOut(BaseModel):
    source: str
    page: int
    quote: str


class AnswerOut(BaseModel):
    found: bool
    answer: str
    citations: list[CitationOut]


# ---------- Session store ----------
@dataclass
class Session:
    branch: str = "bintaro"
    divisions: list[str] = field(default_factory=lambda: ["general"])
    history: list[dict] = field(default_factory=list)
    last_active: float = field(default_factory=time.time)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


SESSIONS: dict[str, Session] = {}


async def cleanup_loop():
    while True:
        await asyncio.sleep(60)
        now = time.time()
        expired = [
            sid for sid, s in SESSIONS.items() if now - s.last_active > SESSION_TTL_SECONDS
        ]
        for sid in expired:
            SESSIONS.pop(sid, None)


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(cleanup_loop())
    try:
        yield
    finally:
        task.cancel()
        await http_client.aclose()


app = FastAPI(lifespan=lifespan)

# Izinkan CORS agar bisa diakses oleh frontend/klien lain di jaringan
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def require_token(x_app_token: str = Header(default="")):
    # Untuk produksi: ganti dengan validasi token login orang tua (JWT) dari sistem Anda.
    if not secrets.compare_digest(x_app_token, APP_TOKEN):
        raise HTTPException(status_code=401, detail="unauthorized")


# ---------- Endpoint ----------
@app.get("/")
async def root():
    return {
        "status": "online",
        "service": "Handbook AI Chatbot API",
        "docs_url": "/docs"
    }


@app.post("/sessions", response_model=SessionOut)
async def create_session(body: CreateSessionIn | None = None, _: None = Depends(require_token)):
    if len(SESSIONS) >= MAX_SESSIONS:
        raise HTTPException(status_code=503, detail="too_many_sessions")
    sid = secrets.token_urlsafe(24)
    raw_branch = body.branch if body else None
    raw_div = body.division if (body and body.division is not None) else (body.divisions if body else None)
    branch, divs = parse_branch_and_divisions(raw_branch, raw_div)
    SESSIONS[sid] = Session(branch=branch, divisions=divs)
    return SessionOut(
        session_id=sid,
        branch=branch,
        divisions=divs,
        expires_in_seconds=SESSION_TTL_SECONDS,
    )


@app.post("/sessions/{session_id}/messages", response_model=AnswerOut)
async def send_message(session_id: str, body: AskIn, _: None = Depends(require_token)):
    session = SESSIONS.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="session_not_found")

    async with session.lock:  # cegah dua pertanyaan bersamaan merusak urutan riwayat
        session.last_active = time.time()
        faq_sources = get_active_faq_sources(session.divisions, session.branch)
        calendar_sources = await get_active_calendar_sources(session.divisions, session.branch)
        system_prompt = build_system_prompt(
            session.divisions,
            branch=session.branch,
            faq_sources=faq_sources,
            calendar_sources=calendar_sources,
        )
        messages = (
            [{"role": "system", "content": system_prompt}]
            + session.history
            + [{"role": "user", "content": body.question}]
        )
        try:
            resp = await client.responses.parse(
                model=MODEL,
                input=messages,
                text_format=ModelAnswer,
            )
            parsed = resp.output_parsed
        except Exception as e:
            print(f"[OpenAI Error] {type(e).__name__}: {e}")
            raise HTTPException(status_code=502, detail=f"ai_unavailable: {e}")

        verified = []
        if parsed and parsed.citations:
            for c in parsed.citations:
                c_src = getattr(c, "source", "Primary")
                resolved = resolve_citation(
                    c.quote,
                    c.page,
                    c_src,
                    session.divisions,
                    branch=session.branch,
                    faq_sources=faq_sources,
                    calendar_sources=calendar_sources,
                )
                if resolved is not None:
                    res_source, res_page, res_quote = resolved
                    verified.append(CitationOut(source=res_source, page=res_page, quote=res_quote))

        # Proteksi: jika model mengembalikan found=True dengan citations kosong karena jawaban dari Handbook
        # (jika berasal dari FAQ/Kalender, find_fallback_citations akan tetap mengembalikan [])
        if parsed and parsed.found and not verified and not parsed.citations:
            active_srcs = get_active_sources(session.divisions, session.branch)
            recovered = find_fallback_citations(
                parsed.answer,
                body.question,
                active_srcs,
                faq_sources=faq_sources,
                calendar_sources=calendar_sources,
            )
            if recovered:
                verified.extend(recovered)

        # Penanganan hasil:
        if parsed and parsed.found:
            out = AnswerOut(
                found=True,
                answer=parsed.answer,
                citations=verified,
            )
        elif parsed and not parsed.found:
            # Model secara benar menyatakan info tidak ada (dijawab sopan sesuai bahasa pengguna)
            out = AnswerOut(found=False, answer=parsed.answer, citations=[])
        else:
            # Gagal parse total
            out = AnswerOut(found=False, answer=NOT_FOUND_MSG, citations=[])

        # Simpan hanya teks tanya-jawab (bukan JSON penuh) agar hemat token
        session.history += [
            {"role": "user", "content": body.question},
            {"role": "assistant", "content": out.answer},
        ]
        session.history = session.history[-MAX_HISTORY_MESSAGES:]
        session.last_active = time.time()

    return out


@app.delete("/sessions/{session_id}", status_code=204)
async def close_session(session_id: str, _: None = Depends(require_token)):
    SESSIONS.pop(session_id, None)  # idempotent: tidak error bila sudah tidak ada
    return Response(status_code=204)


@app.post("/cache/refresh")
async def refresh_cache(_: None = Depends(require_token)):
    PAGES_CACHE.clear()
    FAQ_CACHE.clear()
    ACTIVE_HANDBOOK_CACHE.clear()
    ACTIVE_FAQ_CACHE.clear()
    CALENDAR_CACHE.clear()
    return {"status": "ok", "message": "Handbook, FAQ, and calendar caches cleared."}
