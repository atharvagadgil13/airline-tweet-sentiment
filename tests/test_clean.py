"""Tests for the pure text-cleaning functions in src.clean."""

import pytest
import pandas as pd

from src.clean import (
    clean_dataframe,
    clean_text,
    derive_airline,
    normalize_hashtags,
    normalize_whitespace,
    strip_airline_handles,
    strip_other_mentions,
    strip_urls,
    unescape_html,
    undo_label_injection,
)

HANDLES = [
    "united", "usairways", "americanair",
    "southwestair", "jetblue", "virginamerica", "delta",
]

DISPLAY_NAMES = {
    "united": "United",
    "usairways": "US Airways",
    "americanair": "American",
    "southwestair": "Southwest",
    "jetblue": "JetBlue",
    "virginamerica": "Virgin America",
}

CONFIG = {
    "clean": {
        "airline_handles": HANDLES,
        "airline_display_names": DISPLAY_NAMES,
        "drop_urls": True,
        "strip_all_mentions": True,
        "keep_hashtag_words": True,
    },
}


INJECTION_FIXES = [
    ["Cancelled Flightlations", "cancellations"],
    ["Cancelled Flightation", "cancelation"],
    ["Cancelled Flightations", "cancelations"],
    ["Cancelled Flightlation", "cancellation"],
    ["Cancelled Flightling", "cancelling"],
    ["Cancelled Flighting", "canceling"],
    ["Cancelled Flightled", "cancelled"],
    ["Cancelled Flighted", "canceled"],
    ["Cancelled Flights", "cancels"],
    ["Cancelled Flight", "cancel"],
    ["reFlight Booking Problemss", "rebooks"],
    ["reFlight Booking Problems", "rebook"],
    ["Flight Booking Problems", "booking"],
    ["escaLate Flightd", "escalated"],
    ["escaLate Flight", "escalate"],
    ["isoLate Flightd", "isolated"],
    ["isoLate Flight", "isolate"],
    ["popuLate Flightd", "populated"],
    ["popuLate Flight", "popular"],
    ["unreLate Flightd", "unrelated"],
    ["reLate Flightd", "related"],
    ["reLate Flight", "relate"],
    ["Late Flightst", "latest"],
    ["Late Flightly", "lately"],
    ["Late Flightr", "later"],
    ["Late Flightd", "lated"],
    ["Late Flights", "lates"],
    ["Late Flight", "late"],
]


# ── undo_label_injection ─────────────────────────────────────────────

class TestUndoLabelInjection:

    def test_cancelled_flightled_to_cancelled(self):
        text = "is flight 882 Cancelled Flightled"
        assert undo_label_injection(text, INJECTION_FIXES) == "is flight 882 cancelled"

    def test_cancelled_flighted_to_canceled(self):
        text = "flight was Cancelled Flighted"
        assert undo_label_injection(text, INJECTION_FIXES) == "flight was canceled"

    def test_cancelled_flightation_to_cancelation(self):
        text = "the Cancelled Flightation was sudden"
        assert undo_label_injection(text, INJECTION_FIXES) == "the cancelation was sudden"

    def test_cancelled_flightlation_to_cancellation(self):
        text = "no Cancelled Flightlation notice"
        assert undo_label_injection(text, INJECTION_FIXES) == "no cancellation notice"

    def test_cancelled_flightlations_to_cancellations(self):
        text = "multiple Cancelled Flightlations"
        assert undo_label_injection(text, INJECTION_FIXES) == "multiple cancellations"

    def test_cancelled_flightling_to_cancelling(self):
        text = "stop Cancelled Flightling flights"
        assert undo_label_injection(text, INJECTION_FIXES) == "stop cancelling flights"

    def test_cancelled_flighting_to_canceling(self):
        text = "keep Cancelled Flighting flights"
        assert undo_label_injection(text, INJECTION_FIXES) == "keep canceling flights"

    def test_cancelled_flights_to_cancels(self):
        text = "united Cancelled Flights the flight"
        assert undo_label_injection(text, INJECTION_FIXES) == "united cancels the flight"

    def test_cancelled_flight_to_cancel(self):
        text = "I will Cancelled Flight my reservation"
        assert undo_label_injection(text, INJECTION_FIXES) == "I will cancel my reservation"

    def test_late_flightr_to_later(self):
        text = "arriving Late Flightr than expected"
        assert undo_label_injection(text, INJECTION_FIXES) == "arriving later than expected"

    def test_late_flightly_to_lately(self):
        text = "Late Flightly you always delay"
        assert undo_label_injection(text, INJECTION_FIXES) == "lately you always delay"

    def test_late_flightst_to_latest(self):
        text = "the Late Flightst update"
        assert undo_label_injection(text, INJECTION_FIXES) == "the latest update"

    def test_late_flightd_to_lated(self):
        text = "unreLate Flightd to weather"
        assert undo_label_injection(text, INJECTION_FIXES) == "unrelated to weather"

    def test_late_flight_to_late(self):
        text = "pilot was Late Flight and we waited"
        assert undo_label_injection(text, INJECTION_FIXES) == "pilot was late and we waited"

    def test_reflight_booking_problems_to_rebook(self):
        text = "waiting for reFlight Booking Problems"
        assert undo_label_injection(text, INJECTION_FIXES) == "waiting for rebook"

    def test_flight_booking_problems_to_booking(self):
        text = "issues during Flight Booking Problems"
        assert undo_label_injection(text, INJECTION_FIXES) == "issues during booking"

    def test_escalate_flight_to_escalate(self):
        text = "need to escaLate Flight to supervisor"
        assert undo_label_injection(text, INJECTION_FIXES) == "need to escalate to supervisor"

    def test_populate_flightd_to_populated(self):
        text = "very popuLate Flightd area"
        assert undo_label_injection(text, INJECTION_FIXES) == "very populated area"

    def test_isolate_flightd_to_isolated(self):
        text = "not an isoLate Flightd incident"
        assert undo_label_injection(text, INJECTION_FIXES) == "not an isolated incident"

    def test_no_injection_unchanged(self):
        text = "just a normal tweet about a flight"
        assert undo_label_injection(text, INJECTION_FIXES) == text

    def test_multiple_injections_in_one_tweet(self):
        text = "Cancelled Flightled and arrived Late Flightr"
        assert undo_label_injection(text, INJECTION_FIXES) == "cancelled and arrived later"


# ── strip_airline_handles ─────────────────────────────────────────────

class TestStripAirlineHandles:

    def test_multiple_handles_in_one_tweet(self):
        text = "@united @jetblue why is my flight delayed?"
        result = strip_airline_handles(text, HANDLES)
        assert "@united" not in result
        assert "@jetblue" not in result
        assert "why is my flight delayed?" in result

    def test_handle_mid_sentence(self):
        text = "I love flying with @united on weekdays"
        result = strip_airline_handles(text, HANDLES)
        assert result == "I love flying with  on weekdays"

    def test_mixed_case(self):
        for variant in ("@United", "@united", "@UNITED", "@uNiTeD"):
            result = strip_airline_handles(f"{variant} is great", HANDLES)
            assert "united" not in result.lower() or "united" in "is great"
            assert "is great" in result

    def test_tweet_that_is_only_a_handle(self):
        result = strip_airline_handles("@americanair", HANDLES)
        assert result.strip() == ""

    def test_non_airline_handle_untouched(self):
        text = "@randomuser hello @united"
        result = strip_airline_handles(text, HANDLES)
        assert "@randomuser" in result
        assert "@united" not in result


# ── strip_other_mentions ──────────────────────────────────────────────

class TestStripOtherMentions:

    def test_removes_non_airline_mentions(self):
        text = "hey @randomuser check this out @friend"
        result = strip_other_mentions(text)
        assert "@randomuser" not in result
        assert "@friend" not in result
        assert "hey" in result

    def test_no_mentions_unchanged(self):
        text = "just a regular tweet"
        assert strip_other_mentions(text) == text


# ── strip_urls ────────────────────────────────────────────────────────

class TestStripUrls:

    def test_removes_http_url(self):
        text = "look at http://example.com please"
        result = strip_urls(text)
        assert "http://example.com" not in result
        assert "look at" in result

    def test_removes_https_url(self):
        text = "check https://t.co/abc123 out"
        result = strip_urls(text)
        assert "https://t.co/abc123" not in result

    def test_no_url_unchanged(self):
        text = "no links here"
        assert strip_urls(text) == text


# ── normalize_hashtags ────────────────────────────────────────────────

class TestNormalizeHashtags:

    def test_drops_hash_keeps_word(self):
        assert normalize_hashtags("#flight") == "flight"

    def test_multiple_hashtags(self):
        result = normalize_hashtags("#delayed #canceled")
        assert result == "delayed canceled"

    def test_hashtag_mid_sentence(self):
        text = "this is #ridiculous service"
        assert normalize_hashtags(text) == "this is ridiculous service"


# ── unescape_html ─────────────────────────────────────────────────────

class TestUnescapeHtml:

    def test_ampersand(self):
        assert unescape_html("you &amp; me") == "you & me"

    def test_lt_gt(self):
        assert unescape_html("a &lt; b &gt; c") == "a < b > c"

    def test_combined_entities(self):
        assert unescape_html("&amp;&lt;&gt;") == "&<>"

    def test_no_entities_unchanged(self):
        text = "plain text"
        assert unescape_html(text) == text


# ── normalize_whitespace ──────────────────────────────────────────────

class TestNormalizeWhitespace:

    def test_collapses_multiple_spaces(self):
        assert normalize_whitespace("hello    world") == "hello world"

    def test_strips_edges(self):
        assert normalize_whitespace("  hello  ") == "hello"

    def test_tabs_and_newlines(self):
        assert normalize_whitespace("a\t\nb") == "a b"


# ── derive_airline ────────────────────────────────────────────────────

class TestDeriveAirline:

    def test_jetblue_mislabelled_as_delta(self):
        """The airline column says Delta, but the tweet @-mentions JetBlue."""
        text = "@JetBlue why did you cancel my flight?"
        airline_col_value = "Delta"  # what the raw CSV says (wrong)
        result = derive_airline(text, HANDLES, DISPLAY_NAMES)
        assert result == "JetBlue"
        assert result != airline_col_value

    def test_returns_first_airline_handle(self):
        text = "@united @americanair please help"
        assert derive_airline(text, HANDLES, DISPLAY_NAMES) == "United"

    def test_mixed_case_handle(self):
        result = derive_airline("@VirginAmerica great flight!", HANDLES, DISPLAY_NAMES)
        assert result == "Virgin America"

    def test_no_airline_handle_returns_none(self):
        assert derive_airline("hello @randomuser", HANDLES, DISPLAY_NAMES) is None

    def test_non_airline_mention_before_airline(self):
        text = "@someuser @southwestair help me"
        assert derive_airline(text, HANDLES, DISPLAY_NAMES) == "Southwest"

    def test_delta_handle_skipped_for_jetblue(self):
        """@delta is in handles but not in display_names; the next airline wins."""
        text = "@delta @jetblue help me with my bag"
        result = derive_airline(text, HANDLES, DISPLAY_NAMES)
        assert result == "JetBlue"


# ── clean_text (composition) ─────────────────────────────────────────

class TestCleanText:

    def test_url_and_hashtag_together(self):
        text = "@united check https://t.co/xyz #delayed"
        result = clean_text(text, CONFIG)
        assert "https://t.co/xyz" not in result
        assert "#" not in result
        assert "delayed" in result

    def test_html_entity_and_handles(self):
        text = "@JetBlue service was good &amp; fast"
        result = clean_text(text, CONFIG)
        assert "&amp;" not in result
        assert "&" in result
        assert "@JetBlue" not in result

    def test_whitespace_normalised_after_stripping(self):
        text = "@united   @americanair   hello   world"
        result = clean_text(text, CONFIG)
        assert "  " not in result
        assert result == "hello world"

    def test_only_handle_produces_empty(self):
        result = clean_text("@united", CONFIG)
        assert result == ""

    def test_non_airline_mention_stripped_when_configured(self):
        text = "@united @friend great flight"
        result = clean_text(text, CONFIG)
        assert "@friend" not in result
        assert "great flight" in result


# ── clean_dataframe (fallback integration) ────────────────────────────

class TestCleanDataframeFallback:

    @pytest.fixture()
    def fallback_config(self, tmp_path):
        """Minimal config sufficient for clean_dataframe."""
        return {
            "seed": 42,
            "data": {
                "processed_path": str(tmp_path / "clean.parquet"),
            },
            "clean": {
                "min_chars": 5,
                "min_words": 2,
                "keep_languages": ["en"],
                "language_confidence": 0.5,
                "min_tokens_for_language_check": 5,
                "airline_handles": HANDLES,
                "airline_display_names": DISPLAY_NAMES,
                "label_injection_fixes": INJECTION_FIXES,
                "drop_urls": True,
                "strip_all_mentions": True,
                "keep_hashtag_words": True,
            },
            "paths": {
                "reports": str(tmp_path / "reports"),
            },
        }

    def test_mid_sentence_airline_resolved_via_fallback(self, fallback_config):
        """A tweet with no @-handle but the airline name in the body
        should be resolved to the correct display name by the fallback
        logic in clean_dataframe (not by derive_airline alone)."""
        df = pd.DataFrame({
            "text": [
                "@united I need help with my booking right now please",
                "Had a really great experience flying with jetblue today",
            ],
        })

        result = clean_dataframe(df, fallback_config)

        normal_row = result[result["text_raw"].str.contains("@united")]
        assert normal_row.iloc[0]["airline_true"] == "United"

        fallback_row = result[result["text_raw"].str.contains("jetblue")]
        assert fallback_row.iloc[0]["airline_true"] == "JetBlue"

        assert result["airline_true"].notna().all()
