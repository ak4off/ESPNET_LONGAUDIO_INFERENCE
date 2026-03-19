"""
Post-processor for Tamil ASR inference CSV output.

Usage:
    python3 postprocess.py --input <raw_csv_path> --output <clean_csv_path>

What it does:
    1. TIME CONTINUITY CHECK
       Verifies that every row's start time == previous row's end time.
       Logs any gaps or overlaps found in the timeline.

    2. BOUNDARY DEDUPLICATION
       Removes words from the start of a row that already appeared at the
       end of the previous row (repeated due to model boundary re-encoding).
       Uses normalised token matching (punctuation-stripped, lowercased).
       Requires a match of at least 2 consecutive words to avoid false positives.

    3. MID-WORD / FRAGMENT FLAGGING
       Flags rows where the text appears to begin or end mid-word/mid-sentence.
       Flags are written to a separate log file for manual review.
       Rows are NOT removed — only flagged.

All changes are logged to stdout and to a .log file alongside the output CSV.
"""

import csv
import re
import os
import argparse
from datetime import datetime

# ── Tunable constants ──────────────────────────────────────────────────────────

# How many words from the tail of the previous row to search for repeated prefix.
DEDUP_WINDOW = 20

# Minimum number of consecutive matching words required to trigger deduplication.
# Higher = fewer false positives on common short Tamil words.
DEDUP_MIN_MATCH = 3

# Maximum Levenshtein edit distance allowed between two tokens to still consider
# them a "match" during fuzzy deduplication. Tamil words are long (8-15 chars),
# so 3 edits covers common morphological variation (e.g. மாளிகம் vs மாளிகை)
# without being loose enough to match completely different words.
FUZZY_MAX_EDIT = 3

# Maximum allowed gap/overlap (in seconds) before flagging a time continuity issue.
# Floating point arithmetic can produce tiny sub-millisecond differences — allow those.
TIME_TOLERANCE = 0.001  # seconds

# Tamil and general Unicode word characters — used to detect mid-word cuts.
# A row ending without punctuation (., ?, !, ்) is likely a mid-sentence cut.
SENTENCE_END_CHARS = {".", "?", "!", "।", "\u0964"}  # includes Tamil/Devanagari danda

# Tamil virama (pulli) — ் — marks an incomplete consonant.
# A word ending with virama is a sure sign of a mid-word cut.
TAMIL_VIRAMA = "\u0bcd"


# ── Helper functions ───────────────────────────────────────────────────────────

def normalise_token(word):
    """Strip leading/trailing punctuation for comparison, lowercase."""
    return re.sub(r"^[^\w]+|[^\w]+$", "", word, flags=re.UNICODE).lower()


def levenshtein(a, b):
    """
    Compute character-level Levenshtein edit distance between two strings.
    Used to compare Tamil tokens that may differ slightly due to model variation
    (e.g. மாளிகம் vs மாளிகை — same root, different ending).
    """
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    # Standard DP approach — O(len(a) * len(b))
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(
                prev[j + 1] + 1,   # deletion
                curr[j] + 1,       # insertion
                prev[j] + (ca != cb)  # substitution
            ))
        prev = curr
    return prev[len(b)]


def fuzzy_tokens_match(tok_a, tok_b):
    """
    Two normalised tokens match if their edit distance <= FUZZY_MAX_EDIT.
    We also require the distance to be <= 40% of the longer token's length,
    so short common words (e.g. "அந்த", 4 chars) are not matched too loosely.
    """
    dist = levenshtein(tok_a, tok_b)
    max_len = max(len(tok_a), len(tok_b), 1)
    return dist <= FUZZY_MAX_EDIT and dist <= 0.4 * max_len


def deduplicate_boundary(prev_text, new_text, log_lines):
    """
    Strip the TAIL of prev_text that is repeated at the START of new_text.

    Rationale: the model timestamps mark where genuine new content begins in
    new_text, so new_text's start is correct. The repeated words at the end of
    prev_text are just boundary bleed — the model re-encoded the tail of the
    previous chunk. We therefore keep new_text intact and trim prev_text instead.

    Strategy:
      - Take up to DEDUP_WINDOW words from the end of prev_text (the tail).
      - Find the longest suffix of the tail whose tokens all fuzzy-match the
        corresponding prefix of new_text (sliding from longest to shortest).
      - Require at least DEDUP_MIN_MATCH consecutive fuzzy matches.
      - Return prev_text with those tail words removed.
      - Return prev_text unchanged if no match (safe fallback).
    """
    if not prev_text or not new_text:
        return prev_text

    prev_words = prev_text.split()
    new_words  = new_text.split()
    tail       = prev_words[-DEDUP_WINDOW:]

    for match_len in range(min(DEDUP_WINDOW, len(tail), len(new_words)), DEDUP_MIN_MATCH - 1, -1):
        tail_suffix = [normalise_token(w) for w in tail[-match_len:]]
        new_prefix  = [normalise_token(w) for w in new_words[:match_len]]
        # All token pairs must fuzzy-match
        if all(fuzzy_tokens_match(a, b) for a, b in zip(tail_suffix, new_prefix)):
            # Strip the matched words from the END of prev_text
            trimmed = " ".join(prev_words[:-match_len]).strip()
            msg = (f"[DEDUP-FUZZY] Row trimmed — removed {match_len} word(s) "
                   f"from end of previous row: {' '.join(prev_words[-match_len:])!r}")
            print(msg)
            log_lines.append(msg)
            # Safety: never return empty string
            return trimmed if trimmed else prev_text

    return prev_text


def check_time_continuity(rows, log_lines):
    """
    Check that each row's start == previous row's end (within TIME_TOLERANCE).
    Logs gaps and overlaps. Returns a list of (row_index, issue_type, delta) tuples.
    """
    issues = []
    for i in range(1, len(rows)):
        prev_end   = float(rows[i - 1]["end"])
        curr_start = float(rows[i]["start"])
        delta = curr_start - prev_end

        if abs(delta) <= TIME_TOLERANCE:
            continue  # perfectly contiguous (within float tolerance)
        elif delta > 0:
            msg = (f"[TIME GAP]     Row {i+1}: gap of {delta:.3f}s "
                   f"(prev end={prev_end:.3f}s, curr start={curr_start:.3f}s)")
            issues.append((i, "gap", delta))
        else:
            msg = (f"[TIME OVERLAP] Row {i+1}: overlap of {abs(delta):.3f}s "
                   f"(prev end={prev_end:.3f}s, curr start={curr_start:.3f}s)")
            issues.append((i, "overlap", delta))

        print(msg)
        log_lines.append(msg)

    if not issues:
        msg = "[TIME] ✓ All rows are perfectly contiguous — no gaps or overlaps."
        print(msg)
        log_lines.append(msg)

    return issues


def flag_midword_cuts(rows, log_lines):
    """
    Flag rows where text likely begins or ends mid-word or mid-sentence.

    Heuristics:
      - Row text ends without sentence-ending punctuation → likely mid-sentence cut
      - Row text ends with Tamil virama (்) → definite mid-word cut
      - Row text starts with a lowercase ASCII letter → mid-sentence start
        (Tamil script doesn't have case, so this only catches mixed-script content)
    """
    flags = []
    for i, row in enumerate(rows):
        text = row["text"].strip()
        if not text:
            continue

        issues_for_row = []

        last_char = text[-1]
        first_char = text[0]

        # End-of-row checks
        if last_char == TAMIL_VIRAMA:
            issues_for_row.append("ends with Tamil virama (mid-word cut)")
        elif last_char not in SENTENCE_END_CHARS and last_char not in {'"', "'", ")"}:
            issues_for_row.append(f"ends without sentence-ending punctuation (last char: {last_char!r})")

        # Start-of-row checks
        if first_char.islower() and first_char.isascii():
            issues_for_row.append("starts with lowercase ASCII (mid-sentence start)")

        if issues_for_row:
            msg = (f"[FRAGMENT] Row {i+1} ({row['start']}s → {row['end']}s): "
                   f"{'; '.join(issues_for_row)}\n"
                   f"           Text: {text[:80]}{'...' if len(text) > 80 else ''}")
            print(msg)
            log_lines.append(msg)
            flags.append(i)

    if not flags:
        msg = "[FRAGMENT] ✓ No mid-word/fragment rows detected."
        print(msg)
        log_lines.append(msg)

    return flags


# ── Main ───────────────────────────────────────────────────────────────────────

def postprocess(input_file, output_file):
    log_lines = []
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_lines.append(f"Post-processing run: {timestamp}")
    log_lines.append(f"Input : {input_file}")
    log_lines.append(f"Output: {output_file}")
    log_lines.append("-" * 70)

    # Read input CSV
    with open(input_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"\nLoaded {len(rows)} rows from {input_file}\n")
    log_lines.append(f"Total rows loaded: {len(rows)}")
    log_lines.append("")

    # ── Step 1: Time continuity check ─────────────────────────────────────────
    log_lines.append("=== STEP 1: TIME CONTINUITY ===")
    time_issues = check_time_continuity(rows, log_lines)
    log_lines.append("")

    # ── Step 2: Boundary deduplication ────────────────────────────────────────
    # We trim the TAIL of each row by comparing it against the START of the next
    # row. This preserves the correct start of each new row (which aligns with
    # the audio timestamps) and removes boundary bleed from the previous row.
    log_lines.append("=== STEP 2: BOUNDARY DEDUPLICATION ===")
    dedup_count = 0
    for i in range(1, len(rows)):
        original_prev = rows[i - 1]["text"]
        trimmed_prev  = deduplicate_boundary(original_prev, rows[i]["text"], log_lines)
        if trimmed_prev != original_prev:
            rows[i - 1]["text"] = trimmed_prev
            dedup_count += 1

    if dedup_count == 0:
        msg = "[DEDUP] ✓ No boundary repetitions found."
        print(msg)
        log_lines.append(msg)
    else:
        msg = f"[DEDUP] {dedup_count} row(s) cleaned."
        print(msg)
        log_lines.append(msg)
    log_lines.append("")

    # ── Step 3: Mid-word / fragment flagging ──────────────────────────────────
    log_lines.append("=== STEP 3: FRAGMENT / MID-WORD FLAGS ===")
    fragment_flags = flag_midword_cuts(rows, log_lines)
    log_lines.append("")

    # ── Summary ───────────────────────────────────────────────────────────────
    log_lines.append("=== SUMMARY ===")
    log_lines.append(f"Total rows          : {len(rows)}")
    log_lines.append(f"Time issues found   : {len(time_issues)}")
    log_lines.append(f"Rows deduplicated   : {dedup_count}")
    log_lines.append(f"Fragment rows flagged: {len(fragment_flags)}")
    log_lines.append("  (Flagged rows are kept in the CSV — review manually)")

    # ── Write output CSV ───────────────────────────────────────────────────────
    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["start", "end", "text"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCleaned CSV written to: {output_file}")

    # ── Write log file ─────────────────────────────────────────────────────────
    log_file = os.path.splitext(output_file)[0] + "_postprocess.log"
    with open(log_file, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    print(f"Log written to        : {log_file}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  type=str, required=True,
                        help="Path to the raw inference CSV")
    parser.add_argument("--output", type=str, required=True,
                        help="Path for the cleaned output CSV")
    args = parser.parse_args()

    postprocess(args.input, args.output)
