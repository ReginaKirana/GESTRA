"""Offline command matcher for Indonesian voice commands (no network, pure Python).

Each command has phrase templates with at most one slot ({app}, {site}, {folder}, {n},
{query}). Matching is fuzzy (difflib) so small STT errors ("bukak safari") still match.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from difflib import SequenceMatcher, get_close_matches
from functools import lru_cache
from pathlib import Path
from typing import Any

Action = tuple[str, dict[str, Any]]

# --------------------------------------------------------------------- slots
APP_ALIASES: dict[str, str] = {
    "safari": "Safari",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "firefox": "Firefox",
    "notion": "Notion",
    "spotify": "Spotify",
    "finder": "Finder",
    "whatsapp": "WhatsApp",
    "telegram": "Telegram",
    "zoom": "zoom.us",
    "slack": "Slack",
    "discord": "Discord",
    "vs code": "Visual Studio Code",
    "vscode": "Visual Studio Code",
    "visual studio code": "Visual Studio Code",
    "terminal": "Terminal",
    "catatan": "Notes",
    "notes": "Notes",
    "kalender": "Calendar",
    "calendar": "Calendar",
    "pengingat": "Reminders",
    "musik": "Music",
    "apple music": "Music",
    "pesan": "Messages",
    "messages": "Messages",
    "mail": "Mail",
    "email": "Mail",
    "foto": "Photos",
    "photos": "Photos",
    "pengaturan": "System Settings",
    "pengaturan sistem": "System Settings",
    "system settings": "System Settings",
    "kalkulator": "Calculator",
    "app store": "App Store",
    "peta": "Maps",
    "maps": "Maps",
    "pratinjau": "Preview",
    "preview": "Preview",
    "word": "Microsoft Word",
    "excel": "Microsoft Excel",
    "powerpoint": "Microsoft PowerPoint",
    "facetime": "FaceTime",
    "keynote": "Keynote",
    "pages": "Pages",
    "numbers": "Numbers",
}
SITE_ALIASES: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "google drive": "https://drive.google.com",
    "drive": "https://drive.google.com",
    "github": "https://github.com",
    "wikipedia": "https://id.wikipedia.org",
    "instagram": "https://www.instagram.com",
    "twitter": "https://x.com",
    "linkedin": "https://www.linkedin.com",
    "google maps": "https://maps.google.com",
    "whatsapp web": "https://web.whatsapp.com",
    "netflix": "https://www.netflix.com",
}
FOLDER_ALIASES: dict[str, str] = {
    "unduhan": "Unduhan",
    "download": "Unduhan",
    "downloads": "Unduhan",
    "dokumen": "Dokumen",
    "documents": "Dokumen",
    "desktop": "Desktop",
    "gambar": "Gambar",
    "musik": "Musik",
    "film": "Film",
    "video": "Film",
}

_UNITS = {
    "nol": 0, "satu": 1, "se": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5,
    "enam": 6, "tujuh": 7, "delapan": 8, "sembilan": 9,
}  # fmt: skip


def parse_number(text: str) -> int | None:
    """Parse '50', 'lima puluh', 'tujuh puluh lima', 'sepuluh', 'seratus' -> int."""
    text = text.replace("persen", "").strip()
    if re.fullmatch(r"\d{1,3}", text):
        return int(text)
    words = text.replace("sepuluh", "se puluh").replace("sebelas", "se belas")
    words = words.replace("seratus", "se ratus").split()
    total, current = 0, 0
    for w in words:
        if w in _UNITS:
            current += _UNITS[w]
        elif w == "puluh":
            current = (current or 1) * 10
            total, current = total + current, 0
        elif w == "belas":
            current = 10 + (current or 1)
        elif w == "ratus":
            total, current = total + (current or 1) * 100, 0
        else:
            return None
    value = total + current
    return value if words else None


def normalize(text: str) -> str:
    """Lowercase, '%' -> 'persen', drop punctuation, collapse spaces."""
    text = unicodedata.normalize("NFKC", text).lower().replace("%", " persen ")
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_CLAUSE = re.compile(r"[,.;!?]+")


def collapse_repeats(text: str) -> str:
    """Normalise, strip fillers per clause, and drop identical repeated phrases.

    'Buka safari, buka safari.' -> 'buka safari'; 'buka safari buka safari' ->
    'buka safari'. Only whole phrases are collapsed (consecutive identical clauses, or an
    utterance that is one phrase said k times), so a query like 'cari bora bora' is kept.
    """
    kept: list[str] = []
    for clause in (strip_fillers(normalize(c)) for c in _CLAUSE.split(text)):
        if clause and (not kept or clause != kept[-1]):
            kept.append(clause)
    words = " ".join(kept).split()
    n = len(words)
    for size in range(1, n // 2 + 1):
        if n % size == 0 and words == words[:size] * (n // size):
            return " ".join(words[:size])
    return " ".join(words)


_LEADING_FILLERS = {"tolong", "coba", "hai", "halo", "gestra", "bisa", "bisakah", "please", "mohon"}
_TRAILING_FILLERS = {"ya", "yah", "dong", "deh", "sih", "please", "kah", "sekarang ya"}


def strip_fillers(text: str) -> str:
    """Remove polite filler words at the start/end ("tolong buka safari ya")."""
    words = text.split()
    while len(words) > 1 and words[0] in _LEADING_FILLERS:
        words.pop(0)
    while len(words) > 1 and words[-1] in _TRAILING_FILLERS:
        words.pop()
    return " ".join(words)


def installed_apps(roots: Iterable[Path] | None = None) -> dict[str, str]:
    """Map lowercase app names found in /Applications folders -> real app names."""
    roots = roots or (
        Path("/Applications"),
        Path("/System/Applications"),
        Path("/System/Applications/Utilities"),
        Path.home() / "Applications",
    )
    found: dict[str, str] = {}
    for root in roots:
        try:
            for p in root.iterdir():
                if p.suffix == ".app":
                    found[normalize(p.stem)] = p.stem
        except OSError:
            continue
    return found


# ------------------------------------------------------------------ commands
@dataclass(frozen=True, slots=True)
class Command:
    """One offline command with phrase templates and an action builder."""

    id: str
    templates: tuple[str, ...]
    build: Callable[[dict[str, str]], list[Action]]


def _c(cid: str, templates: Iterable[str], *actions: Action) -> Command:
    return Command(cid, tuple(templates), lambda _s, a=list(actions): [(n, dict(x)) for n, x in a])


def _slot(cid: str, templates: Iterable[str], fn: Callable[[dict[str, str]], list[Action]]):
    return Command(cid, tuple(templates), fn)


COMMANDS: tuple[Command, ...] = (
    # Apps
    _slot("buka_aplikasi", ["buka {app}", "buka aplikasi {app}", "jalankan {app}"],
          lambda s: [("open_app", {"name": s["app"]})]),
    _slot("tutup_aplikasi", ["tutup {app}", "tutup aplikasi {app}", "keluar dari {app}"],
          lambda s: [("quit_app", {"name": s["app"]})]),
    _slot("pindah_aplikasi", ["pindah ke {app}", "beralih ke {app}"],
          lambda s: [("open_app", {"name": s["app"]})]),
    # Web
    _slot("buka_situs", ["buka {site}", "buka situs {site}", "buka website {site}"],
          lambda s: [("open_url", {"url": s["site"]})]),
    _slot("cari_web", ["cari {query} di google", "cari {query}", "carikan {query}",
                       "googling {query}"],
          lambda s: [("web_search", {"query": s["query"]})]),
    # Files
    _slot("buka_folder", ["buka folder {folder}", "tampilkan folder {folder}", "buka {folder}"],
          lambda s: [("open_folder", {"folder": s["folder"]})]),
    _slot("daftar_file", ["tampilkan file di {folder}", "ada file apa di {folder}",
                          "lihat isi folder {folder}"],
          lambda s: [("list_files", {"folder": s["folder"]})]),
    _c("urungkan", ["batalkan aksi terakhir", "urungkan", "urungkan aksi terakhir", "undo",
                    "kembalikan aksi terakhir"], ("undo_last", {})),
    # Volume
    _c("volume_naik", ["naikkan volume", "besarkan volume", "keraskan suara", "volume naik",
                       "perbesar suara", "besarkan suara"], ("volume_change", {"delta": 10})),
    _c("volume_turun", ["turunkan volume", "kecilkan volume", "pelankan suara", "volume turun",
                        "kecilkan suara"], ("volume_change", {"delta": -10})),
    _c("bisukan", ["bisukan suara", "matikan suara", "mute", "senyapkan suara", "bisukan"],
       ("volume_mute", {"muted": True})),
    _c("bunyikan", ["nyalakan suara", "aktifkan suara", "unmute", "bunyikan suara"],
       ("volume_mute", {"muted": False})),
    _slot("volume_atur", ["atur volume ke {n}", "atur volume {n}", "volume {n}",
                          "volume {n} persen", "atur volume ke {n} persen", "set volume {n}"],
          lambda s: [("volume_set", {"level": int(s["n"])})]),
    # Brightness
    _c("terang_naik", ["naikkan kecerahan", "terangkan layar", "tambah kecerahan",
                       "layar lebih terang"], ("brightness_change", {"direction": "up"})),
    _c("terang_turun", ["turunkan kecerahan", "redupkan layar", "kurangi kecerahan",
                        "layar lebih redup"], ("brightness_change", {"direction": "down"})),
    # Screenshot / display
    _c("screenshot", ["ambil tangkapan layar", "tangkapan layar", "screenshot",
                      "ambil screenshot", "foto layar"], ("screenshot", {})),
    _c("matikan_layar", ["matikan layar", "tidurkan layar", "kunci layar"],
       ("sleep_display", {})),
    _c("mode_gelap", ["aktifkan mode gelap", "mode gelap", "nyalakan mode gelap"],
       ("set_dark_mode", {"enabled": True})),
    _c("mode_terang", ["matikan mode gelap", "mode terang", "aktifkan mode terang"],
       ("set_dark_mode", {"enabled": False})),
    # Media
    _c("putar_musik", ["putar musik", "lanjutkan musik", "mainkan musik", "putar lagu", "play"],
       ("media_control", {"action": "play_pause"})),
    _c("jeda_musik", ["jeda musik", "hentikan musik", "pause musik", "stop musik", "pause"],
       ("media_control", {"action": "play_pause"})),
    _c("lagu_berikutnya", ["lagu berikutnya", "lagu selanjutnya", "putar lagu berikutnya",
                           "next"], ("media_control", {"action": "next"})),
    _c("lagu_sebelumnya", ["lagu sebelumnya", "putar lagu sebelumnya", "previous"],
       ("media_control", {"action": "previous"})),
    # Head cursor
    _c("jeda_kursor", ["jeda kursor", "jeda kendali", "bekukan kursor", "hentikan kursor"],
       ("cursor_control", {"action": "pause"})),
    _c("lanjut_kursor", ["lanjutkan kursor", "lanjut kendali", "aktifkan kursor",
                         "lanjutkan kendali"], ("cursor_control", {"action": "resume"})),
    _c("kalibrasi", ["kalibrasi kursor", "kalibrasi ulang", "kalibrasi kepala",
                     "atur ulang kursor"], ("cursor_control", {"action": "recalibrate"})),
    _c("klik", ["klik", "klik kiri", "klik di sini", "klik sekarang", "tekan klik"],
       ("cursor_control", {"action": "click"})),
    # Keyboard shortcuts / window
    _c("tab_baru", ["buka tab baru", "tab baru"], ("press_shortcut", {"shortcut": "new_tab"})),
    _c("tutup_tab", ["tutup tab", "tutup tab ini"], ("press_shortcut", {"shortcut": "close_tab"})),
    _c("salin", ["salin", "copy", "salin teks"], ("press_shortcut", {"shortcut": "copy"})),
    _c("tempel", ["tempel", "paste", "tempelkan"], ("press_shortcut", {"shortcut": "paste"})),
    _c("pilih_semua", ["pilih semua", "blok semua"],
       ("press_shortcut", {"shortcut": "select_all"})),
    _c("muat_ulang", ["muat ulang", "muat ulang halaman", "refresh halaman", "segarkan halaman"],
       ("press_shortcut", {"shortcut": "reload"})),
    _c("kecilkan_jendela", ["kecilkan jendela", "minimalkan jendela"],
       ("press_shortcut", {"shortcut": "minimize"})),
    _c("layar_penuh", ["layar penuh", "mode layar penuh"],
       ("press_shortcut", {"shortcut": "fullscreen"})),
    _c("spotlight", ["buka spotlight", "buka pencarian"],
       ("press_shortcut", {"shortcut": "spotlight"})),
    _c("mission_control", ["tampilkan semua jendela", "mission control"],
       ("press_shortcut", {"shortcut": "mission_control"})),
    _c("gulir_bawah", ["gulir ke bawah", "scroll ke bawah", "turunkan halaman"],
       ("scroll_page", {"direction": "down"})),
    _c("gulir_atas", ["gulir ke atas", "scroll ke atas", "naikkan halaman"],
       ("scroll_page", {"direction": "up"})),
    # Info
    _c("jam", ["jam berapa sekarang", "sekarang jam berapa", "pukul berapa sekarang"],
       ("tell_time", {})),
    _c("tanggal", ["tanggal berapa hari ini", "hari ini tanggal berapa", "hari apa sekarang"],
       ("tell_date", {})),
    # Do Not Disturb (system setting: risky, always gated)
    _c("jangan_ganggu_nyala", ["aktifkan jangan ganggu", "nyalakan jangan ganggu",
                               "mode jangan ganggu", "aktifkan mode senyap", "mode senyap"],
       ("set_do_not_disturb", {"enabled": True})),
    _c("jangan_ganggu_mati", ["matikan jangan ganggu", "nonaktifkan jangan ganggu",
                              "matikan mode senyap"],
       ("set_do_not_disturb", {"enabled": False})),
    # Messages (draft only)
    _c("email_baru", ["buat email baru", "tulis email baru", "email baru"],
       ("compose_email", {})),
    # Macros (steps are fixed in executor/macros.py and gated one by one)
    _c("mode_kerja", ["mode kerja", "aktifkan mode kerja"],
       ("run_macro", {"name": "mode_kerja"})),
    _c("mode_fokus", ["mode fokus", "aktifkan mode fokus"],
       ("run_macro", {"name": "mode_fokus"})),
    _c("mode_presentasi", ["mode presentasi", "aktifkan mode presentasi", "siapkan presentasi"],
       ("run_macro", {"name": "mode_presentasi"})),
    _c("mode_kuliah", ["mode kuliah", "aktifkan mode kuliah", "siap kuliah"],
       ("run_macro", {"name": "mode_kuliah"})),
)  # fmt: skip

# ------------------------------------------------------------- confirmation
_YES = {"ya", "iya", "ia", "yes", "oke", "ok", "okay", "lanjut", "lanjutkan", "setuju",
        "benar", "betul", "boleh", "silakan", "silahkan", "yup", "yap", "konfirmasi"}  # fmt: skip
_NO = {"batal", "batalkan", "tidak", "enggak", "nggak", "gak", "ga", "jangan", "stop",
       "cancel", "tolak", "no", "tak", "gausah", "nanti"}  # fmt: skip


def interpret_confirmation(text: str) -> bool | None:
    """Local yes/no for the safety gate; any 'no' word wins. None = not an answer."""
    words = set(normalize(text).split())
    if words & _NO:
        return False
    if words & _YES:
        return True
    return None


# ------------------------------------------------------------------- matcher
@dataclass(frozen=True, slots=True)
class MatchResult:
    """Best offline match for an utterance."""

    command_id: str
    score: float
    actions: list[Action] = field(default_factory=list)
    slots: dict[str, str] = field(default_factory=dict)


def _ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def command_vocabulary(commands: Iterable[Command] = COMMANDS) -> str:
    """Distinct words used by command templates (to bias STT towards command words)."""
    seen: dict[str, None] = {}
    for cmd in commands:
        for tpl in cmd.templates:
            for w in re.sub(r"\{\w+\}", " ", tpl).split():
                seen.setdefault(w, None)
    return ", ".join(seen)


class OfflineMatcher:
    """Fuzzy template matcher; never touches the network."""

    def __init__(
        self,
        commands: Iterable[Command] = COMMANDS,
        extra_apps: dict[str, str] | None = None,
    ) -> None:
        self.commands = tuple(commands)
        self.apps = {**(extra_apps or {}), **APP_ALIASES}
        self._templates = [(cmd, t) for cmd in self.commands for t in cmd.templates]
        self._resolve_slot = lru_cache(maxsize=2048)(self._resolve_slot_uncached)

    def __len__(self) -> int:
        return len(self.commands)

    def _resolve_slot_uncached(self, kind: str, span: str) -> tuple[str, str] | None:
        """Return (text used for scoring, canonical value) or None."""
        if kind == "query":
            return (span, span) if span else None
        if kind == "n":
            n = parse_number(span)
            return (span, str(n)) if n is not None and 0 <= n <= 100 else None
        table = {"app": self.apps, "site": SITE_ALIASES, "folder": FOLDER_ALIASES}[kind]
        if span in table:
            return span, table[span]
        close = get_close_matches(span, table.keys(), n=1, cutoff=0.8)
        return (close[0], table[close[0]]) if close else None

    def _match_template(self, text: str, words: list[str], tpl: str) -> tuple[float, dict]:
        slot = re.search(r"\{(\w+)\}", tpl)
        if slot is None:
            return _ratio(text, tpl), {}
        kind = slot.group(1)
        left = tpl[: slot.start()].strip()
        right = tpl[slot.end() :].strip()
        best: tuple[float, dict] = (0.0, {})
        n = len(words)
        # A free-text slot can absorb anything, so its literal words must be near-exact.
        min_literal = 0.9 if kind == "query" else 0.6
        for i in range(n + 1):
            prefix = " ".join(words[:i])
            if _ratio(prefix, left) < min_literal:
                continue
            for j in range(i + 1, n + 1):
                suffix = " ".join(words[j:])
                if _ratio(suffix, right) < min_literal:
                    continue
                resolved = self._resolve_slot(kind, " ".join(words[i:j]))
                if resolved is None:
                    continue
                shown, value = resolved
                candidate = " ".join(x for x in (left, shown, right) if x)
                score = _ratio(text, candidate)
                if score > best[0]:
                    best = (score, {kind: value})
        return best

    def match(self, text: str) -> MatchResult | None:
        """Best match for `text`, or None if nothing plausible."""
        norm = strip_fillers(collapse_repeats(text))
        if not norm:
            return None
        words = norm.split()
        best: MatchResult | None = None
        best_key = (0.0, 0)
        for cmd, tpl in self._templates:
            score, slots = self._match_template(norm, words, tpl)
            if score <= 0:
                continue
            literal_len = len(re.sub(r"\{\w+\}", "", tpl).replace(" ", ""))
            key = (round(score, 4), literal_len)  # tie-break: more specific template
            if key > best_key:
                best_key = key
                best = MatchResult(cmd.id, score, cmd.build(slots), slots)
        return best
