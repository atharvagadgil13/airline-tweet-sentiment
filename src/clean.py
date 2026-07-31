"""Text cleaning pipeline for airline tweets.

Composes pure string transformations, derives the true airline carrier,
and filters the DataFrame by length, duplicates, and language.
No stopword removal, stemming, or lemmatisation is performed.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd
from lingua import Language, LanguageDetectorBuilder

from src.config import load_config
from src.load import load_raw

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#(\w+)")
_WHITESPACE_RE = re.compile(r"\s+")


def undo_label_injection(s: str, mapping: list[list[str]]) -> str:
    """Reverse find-and-replace label injection in tweet text.

    The source dataset had negativereason category strings injected into
    the ``text`` column (e.g. ``cancel`` became ``Cancelled Flight``),
    mangling inflected forms.  This function applies a list of
    ``[pattern, replacement]`` pairs (longest first) to undo the damage.

    Args:
        s: Raw or partially-cleaned tweet text.
        mapping: List of ``[injected_pattern, correct_word]`` pairs,
            ordered longest-first from config.

    Returns:
        Text with label injections reversed.
    """
    for pattern, replacement in mapping:
        if pattern in s:
            s = s.replace(pattern, replacement)
    return s


def strip_airline_handles(s: str, handles: list[str]) -> str:
    """Remove airline @-handles from text, case-insensitively.

    Args:
        s: Input text.
        handles: Airline handle names without the leading '@'.

    Returns:
        Text with all airline @-handles removed.
    """
    pattern = re.compile(
        r"@(" + "|".join(re.escape(h) for h in handles) + r")\b",
        re.IGNORECASE,
    )
    return pattern.sub("", s)


def strip_other_mentions(s: str) -> str:
    """Remove all remaining @-mentions from text.

    Args:
        s: Input text (airline handles should already be stripped).

    Returns:
        Text with every @-mention removed.
    """
    return _MENTION_RE.sub("", s)


def strip_urls(s: str) -> str:
    """Remove http/https URLs from text.

    Args:
        s: Input text.

    Returns:
        Text with URLs removed.
    """
    return _URL_RE.sub("", s)


def normalize_hashtags(s: str) -> str:
    """Drop the '#' symbol but keep the hashtag word.

    Args:
        s: Input text.

    Returns:
        Text with '#' removed and tag words preserved.
    """
    return _HASHTAG_RE.sub(r"\1", s)


def unescape_html(s: str) -> str:
    """Convert HTML entities to their plain-text characters.

    Handles ``&amp;``, ``&lt;``, ``&gt;``, and any other standard entities
    present in the tweet data.

    Args:
        s: Input text.

    Returns:
        Text with HTML entities decoded.
    """
    return html.unescape(s)


def normalize_whitespace(s: str) -> str:
    """Collapse runs of whitespace to a single space and strip edges.

    Args:
        s: Input text.

    Returns:
        Text with normalised whitespace.
    """
    return _WHITESPACE_RE.sub(" ", s).strip()


def derive_airline(
    s: str,
    handles: list[str],
    display_names: dict[str, str],
) -> str | None:
    """Return the display-ready carrier name from the first airline @-handle.

    The raw ``airline`` column is wrong for one carrier -- all rows labelled
    "Delta" are actually tweets to @JetBlue.  This function derives the
    correct airline by scanning for the first airline @-handle in the tweet
    and mapping it through the ``display_names`` dict from config.

    Handles that appear in ``handles`` but NOT in ``display_names`` (e.g.
    ``delta``) are silently skipped so that the next airline handle in the
    tweet can match instead.

    Args:
        s: Raw tweet text.
        handles: Airline handle names without '@', from config.
        display_names: Mapping of lowercase handle to display-ready name,
            read from ``config["clean"]["airline_display_names"]``.

    Returns:
        The display name of the first matching airline, or ``None``
        if no recognised airline handle is found.
    """
    handles_lower = {h.lower() for h in handles}
    for match in _MENTION_RE.finditer(s):
        mention = match.group()[1:].lower()
        if mention in handles_lower and mention in display_names:
            return display_names[mention]
    return None


def clean_text(s: str, config: dict) -> str:
    """Apply the full text-cleaning pipeline to a single tweet.

    Composition order: unescape HTML → strip airline handles → strip URLs
    (if configured) → strip remaining @-mentions (if configured) →
    normalise hashtags (if configured) → normalise whitespace.

    Args:
        s: Raw tweet text.
        config: Project configuration dictionary.

    Returns:
        Cleaned text ready for embedding.
    """
    clean_cfg = config["clean"]
    handles = clean_cfg["airline_handles"]
    injection_fixes: list[list[str]] = clean_cfg.get("label_injection_fixes", [])

    s = undo_label_injection(s, injection_fixes)
    s = unescape_html(s)
    s = strip_airline_handles(s, handles)

    if clean_cfg["drop_urls"]:
        s = strip_urls(s)

    if clean_cfg["strip_all_mentions"]:
        s = strip_other_mentions(s)

    if clean_cfg["keep_hashtag_words"]:
        s = normalize_hashtags(s)

    s = normalize_whitespace(s)
    return s


def _normalize_for_dedup(s: str) -> str:
    """Lowercase and strip non-alphanumeric characters for dedup comparison."""
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return _WHITESPACE_RE.sub(" ", s).strip()


def clean_dataframe(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Run the full cleaning pipeline on the raw DataFrame.

    Steps (row counts printed before and after each):
      1. Preserve raw text in ``text_raw``; derive ``airline_true``.
      2. Apply :func:`clean_text` to produce the cleaned ``text`` column.
      3. Drop rows shorter than ``min_chars``.
      4. Drop rows with fewer than ``min_words`` words.
      5. Deduplicate on a normalised form of the cleaned text.
      6. Language filter (inverted): keep rows that are too short for
         reliable detection, keep rows detected as a target language,
         keep uncertain rows, and only drop rows *confidently* detected
         as a non-target language. Runs on ``text_raw`` so handles and
         hashtags are still present for detection.
      7. Write the result to the configured parquet path.

    Args:
        df: Raw DataFrame as returned by :func:`src.load.load_raw`.
        config: Project configuration dictionary.

    Returns:
        The cleaned DataFrame.
    """
    clean_cfg = config["clean"]
    handles = clean_cfg["airline_handles"]
    display_names: dict[str, str] = clean_cfg["airline_display_names"]
    injection_fixes: list[list[str]] = clean_cfg.get("label_injection_fixes", [])
    reports_dir = Path(config["paths"]["reports"])

    steps: list[dict[str, object]] = []

    df = df.copy()

    # --- undo label injection BEFORE anything else ---
    if injection_fixes:
        n_before = len(df)
        original_text = df["text"].copy()
        df["text"] = df["text"].apply(undo_label_injection, mapping=injection_fixes)
        repaired_mask = df["text"] != original_text
        n_repaired = repaired_mask.sum()
        print(f"Label injection fix: repaired {n_repaired:,} of {n_before:,} rows")
        steps.append({
            "step": "undo_label_injection",
            "rows_before": n_before,
            "rows_after": len(df),
            "dropped": 0,
        })

    df["text_raw"] = df["text"]
    df["airline_true"] = df["text_raw"].apply(
        derive_airline, handles=handles, display_names=display_names,
    )

    # --- null airline fallback: search for handle word anywhere in text ---
    null_mask = df["airline_true"].isna()
    if null_mask.any():
        def _fallback_airline(text_raw: str) -> str | None:
            text_lower = text_raw.lower()
            best_pos = len(text_lower)
            best_handle: str | None = None
            for handle in handles:
                if handle not in display_names:
                    continue
                match = re.search(r"\b" + re.escape(handle) + r"\b", text_lower)
                if match and match.start() < best_pos:
                    best_pos = match.start()
                    best_handle = handle
            return display_names[best_handle] if best_handle else None

        df.loc[null_mask, "airline_true"] = (
            df.loc[null_mask, "text_raw"].apply(_fallback_airline)
        )

        resolved = null_mask.sum() - df["airline_true"].isna().sum()
        print(f"Airline fallback resolved {resolved} of {null_mask.sum()} null rows")

    still_null = df["airline_true"].isna().sum()
    n_before_airline = len(df)
    if still_null > 0:
        df = df[df["airline_true"].notna()].reset_index(drop=True)
        print(f"Dropped {still_null} rows with no resolvable airline: "
              f"{n_before_airline:,} -> {len(df):,} rows")

    steps.append({
        "step": "derive_airline",
        "rows_before": n_before_airline,
        "rows_after": len(df),
        "dropped": n_before_airline - len(df),
    })

    assert df["airline_true"].notna().all(), "airline_true still has nulls"

    df["text"] = df["text_raw"].apply(clean_text, config=config)
    print(f"After cleaning text: {len(df):,} rows")

    # --- min_chars ---
    n_before = len(df)
    min_chars: int = clean_cfg["min_chars"]
    df = df[df["text"].str.len() >= min_chars].reset_index(drop=True)
    print(f"After min_chars ({min_chars}): {n_before:,} -> {len(df):,} rows")
    steps.append({
        "step": f"min_chars ({min_chars})",
        "rows_before": n_before,
        "rows_after": len(df),
        "dropped": n_before - len(df),
    })

    # --- min_words ---
    n_before = len(df)
    min_words: int = clean_cfg["min_words"]
    df = df[df["text"].str.split().str.len() >= min_words].reset_index(drop=True)
    print(f"After min_words ({min_words}): {n_before:,} -> {len(df):,} rows")
    steps.append({
        "step": f"min_words ({min_words})",
        "rows_before": n_before,
        "rows_after": len(df),
        "dropped": n_before - len(df),
    })

    # --- deduplication ---
    n_before = len(df)
    df["_dedup_key"] = df["text"].apply(_normalize_for_dedup)
    df = df.drop_duplicates(subset="_dedup_key", keep="first").reset_index(drop=True)
    df = df.drop(columns="_dedup_key")
    print(f"After deduplication: {n_before:,} -> {len(df):,} rows")
    steps.append({
        "step": "deduplication",
        "rows_before": n_before,
        "rows_after": len(df),
        "dropped": n_before - len(df),
    })

    # --- language filter (inverted: drop only confidently non-target) ---
    n_before = len(df)
    keep_langs = clean_cfg["keep_languages"]
    confidence: float = clean_cfg["language_confidence"]
    min_tokens_lang: int = clean_cfg["min_tokens_for_language_check"]

    lang_map = {"en": Language.ENGLISH}
    target_langs = frozenset(lang_map[lang] for lang in keep_langs)

    detector = (
        LanguageDetectorBuilder.from_all_languages()
        .build()
    )

    def _detect_non_target(text_raw: str) -> str | None:
        """Return detected language name if row should be dropped, else None.

        Returns None (keep) when the text is too short for reliable
        detection, when the top detection is a target language, or when
        the detector is not confident enough.
        """
        if len(text_raw.split()) < min_tokens_lang:
            return None
        result = detector.compute_language_confidence_values(text_raw)
        if not result:
            return None
        top = result[0]
        if top.language in target_langs:
            return None
        if top.value >= confidence:
            return top.language.name
        return None

    drop_lang = df["text_raw"].apply(_detect_non_target)
    dropped_langs = drop_lang.dropna()
    df = df[drop_lang.isna()].reset_index(drop=True)
    print(f"After language filter ({keep_langs}): {n_before:,} -> {len(df):,} rows")
    steps.append({
        "step": f"language_filter ({keep_langs})",
        "rows_before": n_before,
        "rows_after": len(df),
        "dropped": n_before - len(df),
    })

    if len(dropped_langs) > 0:
        lang_dist = dropped_langs.value_counts()
        print(f"  Dropped {len(dropped_langs)} rows; detected-language distribution:")
        for lang_name, count in lang_dist.items():
            print(f"    {lang_name}: {count}")

    # --- assert no negativereason leakage remains ---
    leakage_patterns = [
        "Cancelled Flight", "Late Flight", "Flight Booking Problems",
    ]
    for pat in leakage_patterns:
        hits = df["text"].str.contains(re.escape(pat), case=True, na=False).sum()
        assert hits == 0, (
            f"Label leakage: '{pat}' still present in {hits} rows after cleaning"
        )

    # --- write cleaning steps CSV ---
    steps_df = pd.DataFrame(steps)
    reports_dir.mkdir(parents=True, exist_ok=True)
    steps_path = reports_dir / "cleaning_steps.csv"
    steps_df.to_csv(steps_path, index=False)
    print(f"Saved cleaning steps to {steps_path}")

    # --- write parquet ---
    out_path = Path(config["data"]["processed_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"Saved cleaned data to {out_path}: {len(df):,} rows")

    return df


if __name__ == "__main__":
    cfg = load_config("configs/base.yaml")
    raw_df = load_raw(cfg)
    clean_df = clean_dataframe(raw_df, cfg)

    print(f"\nFinal shape: {clean_df.shape}")
    print(f"\n--- airline_true value counts ---")
    print(clean_df["airline_true"].value_counts().to_string())
