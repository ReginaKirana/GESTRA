"""The offline matcher: >= 30 Indonesian commands, all without network."""

import pytest

from agent.offline_matcher import (
    COMMANDS,
    OfflineMatcher,
    collapse_repeats,
    interpret_confirmation,
    normalize,
    parse_number,
)

THRESHOLD = 0.85

# (utterance as STT might produce it, expected tool, expected args subset)
CASES = [
    ("Buka Safari.", "open_app", {"name": "Safari"}),
    ("buka aplikasi spotify", "open_app", {"name": "Spotify"}),
    ("tutup Chrome", "quit_app", {"name": "Google Chrome"}),
    ("pindah ke notion", "open_app", {"name": "Notion"}),
    ("Buka YouTube", "open_url", {"url": "https://www.youtube.com"}),
    ("cari resep rendang di google", "web_search", {"query": "resep rendang"}),
    ("buka folder unduhan", "open_folder", {"folder": "Unduhan"}),
    ("ada file apa di dokumen", "list_files", {"folder": "Dokumen"}),
    ("urungkan aksi terakhir", "undo_last", {}),
    ("naikkan volume", "volume_change", {"delta": 10}),
    ("kecilkan suara", "volume_change", {"delta": -10}),
    ("bisukan suara", "volume_mute", {"muted": True}),
    ("nyalakan suara", "volume_mute", {"muted": False}),
    ("Atur volume ke 50%.", "volume_set", {"level": 50}),
    ("volume tujuh puluh lima persen", "volume_set", {"level": 75}),
    ("naikkan kecerahan", "brightness_change", {"direction": "up"}),
    ("redupkan layar", "brightness_change", {"direction": "down"}),
    ("ambil tangkapan layar", "screenshot", {}),
    ("matikan layar", "sleep_display", {}),
    ("aktifkan mode gelap", "set_dark_mode", {"enabled": True}),
    ("mode terang", "set_dark_mode", {"enabled": False}),
    ("putar musik", "media_control", {"action": "play_pause"}),
    ("jeda musik", "media_control", {"action": "play_pause"}),
    ("lagu berikutnya", "media_control", {"action": "next"}),
    ("lagu sebelumnya", "media_control", {"action": "previous"}),
    ("jeda kursor", "cursor_control", {"action": "pause"}),
    ("lanjutkan kendali", "cursor_control", {"action": "resume"}),
    ("kalibrasi ulang", "cursor_control", {"action": "recalibrate"}),
    ("Klik.", "cursor_control", {"action": "click"}),
    ("klik di sini", "cursor_control", {"action": "click"}),
    ("buka tab baru", "press_shortcut", {"shortcut": "new_tab"}),
    ("tutup tab", "press_shortcut", {"shortcut": "close_tab"}),
    ("salin", "press_shortcut", {"shortcut": "copy"}),
    ("tempel", "press_shortcut", {"shortcut": "paste"}),
    ("pilih semua", "press_shortcut", {"shortcut": "select_all"}),
    ("muat ulang halaman", "press_shortcut", {"shortcut": "reload"}),
    ("kecilkan jendela", "press_shortcut", {"shortcut": "minimize"}),
    ("layar penuh", "press_shortcut", {"shortcut": "fullscreen"}),
    ("buka spotlight", "press_shortcut", {"shortcut": "spotlight"}),
    ("tampilkan semua jendela", "press_shortcut", {"shortcut": "mission_control"}),
    ("gulir ke bawah", "scroll_page", {"direction": "down"}),
    ("scroll ke atas", "scroll_page", {"direction": "up"}),
    ("jam berapa sekarang", "tell_time", {}),
    ("hari ini tanggal berapa", "tell_date", {}),
    ("buat email baru", "compose_email", {}),
    ("aktifkan jangan ganggu", "set_do_not_disturb", {"enabled": True}),
    ("matikan mode senyap", "set_do_not_disturb", {"enabled": False}),
    ("mode kerja", "run_macro", {"name": "mode_kerja"}),
    ("aktifkan mode fokus", "run_macro", {"name": "mode_fokus"}),
    ("mode presentasi", "run_macro", {"name": "mode_presentasi"}),
    ("Mode kuliah.", "run_macro", {"name": "mode_kuliah"}),
]


@pytest.fixture(scope="module")
def matcher() -> OfflineMatcher:
    return OfflineMatcher()


def test_at_least_30_commands() -> None:
    assert len(COMMANDS) >= 30
    assert len({c.id for c in COMMANDS}) == len(COMMANDS)


def test_cases_cover_at_least_30_distinct_commands(matcher: OfflineMatcher) -> None:
    ids = {matcher.match(text).command_id for text, _, _ in CASES}
    assert len(ids) >= 30


@pytest.mark.parametrize(("text", "tool", "args"), CASES)
def test_offline_command_matches_without_network(
    block_network: list[str], matcher: OfflineMatcher, text: str, tool: str, args: dict
) -> None:
    result = matcher.match(text)
    assert result is not None
    assert result.score >= THRESHOLD, (text, result)
    first_tool, first_args = result.actions[0]
    assert first_tool == tool
    for key, value in args.items():
        assert first_args[key] == value
    assert block_network == []


@pytest.mark.parametrize(
    "text",
    ["bukak safari", "tolong buka safari ya", "gestra, naikkan volume dong", "Buka  Safari!!"],
)
def test_tolerates_stt_noise_and_fillers(matcher: OfflineMatcher, text: str) -> None:
    result = matcher.match(text)
    assert result is not None and result.score >= THRESHOLD


@pytest.mark.parametrize(
    "text",
    [
        "hapus semua file tmp di unduhan",
        "kirim pesan ke ibu bilang aku telat",
        "naik kan follow me",  # STT error must not become a web search
        "pindahkan laporan ke dokumen",
    ],
)
def test_unknown_commands_stay_below_threshold(matcher: OfflineMatcher, text: str) -> None:
    result = matcher.match(text)
    assert result is None or result.score < THRESHOLD


def test_macros_resolve_to_run_macro_only(matcher: OfflineMatcher) -> None:
    # The matcher only names the macro; its steps live in executor/macros.py.
    assert matcher.match("mode kerja").actions == [("run_macro", {"name": "mode_kerja"})]


def test_every_offline_action_is_a_valid_catalog_call(matcher: OfflineMatcher) -> None:
    from executor.catalog import build_catalog
    from executor.registry import validate_args

    catalog = build_catalog()
    for text, _, _ in CASES:
        for tool, args in matcher.match(text).actions:
            validate_args(catalog[tool], args)


@pytest.mark.parametrize(
    ("text", "value"),
    [("50", 50), ("lima puluh", 50), ("tujuh puluh lima", 75), ("sepuluh", 10),
     ("sebelas", 11), ("seratus", 100), ("dua", 2), ("banyak", None)],
)  # fmt: skip
def test_parse_number(text: str, value: int | None) -> None:
    assert parse_number(text) == value


def test_normalize() -> None:
    assert normalize("  Atur Volume ke 50%! ") == "atur volume ke 50 persen"


@pytest.mark.parametrize(
    ("text", "answer"),
    [("Ya.", True), ("iya, lanjutkan", True), ("oke", True), ("Batal", False),
     ("tidak", False), ("ya jangan", False), ("buka safari", None), ("", None)],
)  # fmt: skip
def test_interpret_confirmation(text: str, answer: bool | None) -> None:
    assert interpret_confirmation(text) is answer


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Buka safari, buka safari.", "buka safari"),
        ("buka safari buka safari", "buka safari"),
        ("Naikkan volume. Naikkan volume. Naikkan volume!", "naikkan volume"),
        ("salin salin", "salin"),
        ("cari bora bora", "cari bora bora"),  # partial repeats inside a phrase stay
        ("buka safari, tutup safari", "buka safari tutup safari"),
        ("Atur volume ke 50%.", "atur volume ke 50 persen"),
        ("", ""),
    ],
)
def test_collapse_repeats(text: str, expected: str) -> None:
    assert collapse_repeats(text) == expected


@pytest.mark.parametrize(
    ("text", "tool", "args"),
    [
        ("Buka safari, buka safari.", "open_app", {"name": "Safari"}),
        ("tolong buka safari, buka safari ya", "open_app", {"name": "Safari"}),
        ("Mode kuliah. Mode kuliah.", "run_macro", {"name": "mode_kuliah"}),
    ],
)
def test_repeated_phrases_match_offline(matcher: OfflineMatcher, text, tool, args) -> None:
    result = matcher.match(text)
    assert result is not None and result.score >= THRESHOLD
    assert result.actions[0] == (tool, args)


def test_repeated_command_never_reaches_gemini() -> None:
    from agent.router import Router
    from core.events import CommandIntent

    class NoGemini:
        def plan(self, *a, **k):
            raise AssertionError("must stay offline")

    plan = Router(OfflineMatcher(), NoGemini(), THRESHOLD, False).route(  # type: ignore[arg-type]
        CommandIntent("Buka safari, buka safari.")
    )
    assert plan.origin == "offline" and [s.tool for s in plan.steps] == ["open_app"]
