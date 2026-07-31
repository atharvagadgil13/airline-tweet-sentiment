"""Audit label-string injection in the raw tweet text column."""

from __future__ import annotations

import os
import re
import sys

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

import pandas as pd

from src.config import load_config

NEGATIVE_REASONS = [
    "Customer Service Issue",
    "Late Flight",
    "Can't Tell",
    "Cancelled Flight",
    "Lost Luggage",
    "Bad Flight",
    "Flight Booking Problems",
    "Flight Attendant Complaints",
    "longlines",
    "Damaged Luggage",
]


def main() -> None:
    cfg = load_config("configs/base.yaml")
    df = pd.read_csv(cfg["data"]["raw_path"])

    print(f"Raw dataset: {len(df):,} rows")
    print(f"\n{'='*80}")
    print("PHASE 1: Count occurrences of each negativereason string in text")
    print(f"{'='*80}")

    total_affected_rows = set()

    for reason in NEGATIVE_REASONS:
        mask = df["text"].str.contains(re.escape(reason), case=True, na=False)
        count = mask.sum()
        if count > 0:
            total_affected_rows.update(df.index[mask].tolist())
            print(f"\n  '{reason}': {count} rows")

            sample = df.loc[mask, "text"].head(10).tolist()
            for i, t in enumerate(sample, 1):
                idx = t.find(reason)
                start = max(0, idx - 20)
                end = min(len(t), idx + len(reason) + 20)
                context = t[start:end]
                if start > 0:
                    context = "..." + context
                if end < len(t):
                    context = context + "..."
                print(f"    {i:2d}. {context}")
        else:
            print(f"\n  '{reason}': 0 rows (not found in text)")

    print(f"\n{'='*80}")
    print(f"TOTAL UNIQUE ROWS AFFECTED: {len(total_affected_rows):,}")
    print(f"{'='*80}")

    print(f"\n{'='*80}")
    print("PHASE 2: Find mangled inflected forms around injected strings")
    print(f"{'='*80}")

    mangled_patterns = {
        "Cancelled Flight": [
            (r"Cancelled Flightled", "cancelled"),
            (r"Cancelled Flighted", "canceled"),
            (r"Cancelled Flightation", "cancelation"),
            (r"Cancelled Flightling", "cancelling"),
            (r"Cancelled Flightlation", "cancellation"),
            (r"Cancelled Flightations", "cancelations"),
            (r"Cancelled Flightlations", "cancellations"),
            (r"Cancelled Flightlings", "cancellings"),
            (r"Cancelled Flights", "cancels"),
            (r"Cancelled Flighting", "canceling"),
        ],
        "Late Flight": [
            (r"Late Flightr", "later"),
            (r"Late Flightd", "lated"),
            (r"Late Flightst", "latest"),
            (r"Late Flightly", "lately"),
            (r"Late Flights", "lates"),
        ],
        "Flight Booking Problems": [
            (r"Flight Booking Problemsing", "booking"),
            (r"reFlight Booking Problems", "rebook"),
        ],
        "Bad Flight": [
            (r"Bad Flightly", "badly"),
        ],
        "Lost Luggage": [
            (r"Lost Luggages", "losses"),
        ],
    }

    all_mangled: dict[str, int] = {}

    for base_reason, variants in mangled_patterns.items():
        for mangled, correct in variants:
            mask = df["text"].str.contains(re.escape(mangled), case=True, na=False)
            count = mask.sum()
            if count > 0:
                all_mangled[mangled] = count
                print(f"\n  '{mangled}' -> should be '{correct}': {count} rows")
                sample = df.loc[mask, "text"].head(5).tolist()
                for i, t in enumerate(sample, 1):
                    idx = t.find(mangled)
                    start = max(0, idx - 15)
                    end = min(len(t), idx + len(mangled) + 15)
                    context = t[start:end]
                    if start > 0:
                        context = "..." + context
                    if end < len(t):
                        context = context + "..."
                    print(f"      {i}. {context}")

    also_check = [
        (r"popuLate Flight", "popular"),
        (r"reLate Flight", "relate"),
        (r"Late Flightr\b", "later"),
        (r"eLate Flight", "elate"),
        (r"isoLate Flight", "isolate"),
        (r"transLate Flight", "translate"),
        (r"escaLate Flight", "escalate"),
    ]
    for mangled, correct in also_check:
        mask = df["text"].str.contains(mangled, case=True, na=False, regex=True)
        count = mask.sum()
        if count > 0:
            all_mangled[mangled] = count
            print(f"\n  '{mangled}' -> should be '{correct}': {count} rows")
            sample = df.loc[mask, "text"].head(5).tolist()
            for i, t in enumerate(sample, 1):
                match = re.search(mangled, t)
                if match:
                    idx = match.start()
                    start = max(0, idx - 15)
                    end = min(len(t), match.end() + 15)
                    context = t[start:end]
                    if start > 0:
                        context = "..." + context
                    if end < len(t):
                        context = context + "..."
                    print(f"      {i}. {context}")

    print(f"\n{'='*80}")
    print("PHASE 3: Brute-force scan for ANY remaining injected patterns")
    print(f"{'='*80}")

    for reason in NEGATIVE_REASONS:
        pattern = re.compile(r"\w" + re.escape(reason), re.IGNORECASE)
        mask = df["text"].apply(lambda t: bool(pattern.search(t)) if isinstance(t, str) else False)
        count = mask.sum()
        if count > 0:
            print(f"\n  prefix-attached '{reason}': {count} rows")
            for t in df.loc[mask, "text"].head(3):
                m = pattern.search(t)
                if m:
                    start = max(0, m.start() - 10)
                    end = min(len(t), m.end() + 10)
                    print(f"    ...{t[start:end]}...")

        pattern2 = re.compile(re.escape(reason) + r"\w", re.IGNORECASE)
        mask2 = df["text"].apply(lambda t: bool(pattern2.search(t)) if isinstance(t, str) else False)
        count2 = mask2.sum()
        if count2 > 0:
            print(f"\n  suffix-attached '{reason}': {count2} rows")
            for t in df.loc[mask2, "text"].head(3):
                m = pattern2.search(t)
                if m:
                    start = max(0, m.start() - 10)
                    end = min(len(t), m.end() + 10)
                    print(f"    ...{t[start:end]}...")

    print("\nDone.")


if __name__ == "__main__":
    main()
