"""
Usage :

python3 inference.py --model <model_path> --config <config_path> --audio <audio_path> --lang <language_symbol> --output_path <output_path>

Key design decisions
--------------------
* TWO separate cursors:
    - `feed_start`      : where we slice audio to feed the model (can rewind for overlap)
    - `last_written_end`: where the CSV timeline is up to (only ever moves forward)
  This ensures CSV rows are always perfectly contiguous (row[n].end == row[n+1].start)
  regardless of any overlap rewind in the feed position.

* OVERLAP: the model feed position rewinds by OVERLAP seconds after each chunk so the
  model has acoustic context at boundaries. The CSV cursor does NOT rewind.

* MIN_CHUNK_SAMPLES: chunks shorter than the model's conv padding (256 samples) crash
  with "Padding size should be less than the corresponding input dimension". We skip them.
"""
import os
import argparse
import librosa
from espnet2.bin.asr_inference import Speech2Text
import soundfile as sf
import time
import torch
import re
import warnings
import csv

torch.set_num_threads(1)

CTC_WEIGHT = 0.3
PREDICT_TIME = True
NGPU = 1  # only 0 and 1 supported (0 throws some error)
MAXLENRATIO = 0.5
MINLENRATIO = 0.0
BEAM_SIZE = 60
model_SR = 16000
SEGMENT_SIZE = 20  # seconds per chunk
OVERLAP = 0        # seconds — set to 0 to avoid repeated text at chunk boundaries.
                   # Increase (e.g. to 2) only if you want acoustic context overlap,
                   # but be aware that will cause text content repetition between rows.

# Model's conv layers require input > padding (256 samples each side).
# Chunks shorter than this trigger:
#   RuntimeError: Padding size should be less than the corresponding input dimension
MIN_CHUNK_SAMPLES = 512  # ~32ms at 16kHz, safely above the 256-sample conv padding


def write_csv(csv_writer, outf, start_sample, end_sample, clean_text):
    """Write one CSV row. start/end are in samples; converted to seconds on write."""
    if clean_text is None or clean_text.strip() == "":
        return
    row = [str(start_sample / model_SR), str(end_sample / model_SR), clean_text]
    print("Writing CSV row:", row)
    csv_writer.writerow(row)
    outf.flush()


def infer(model, config, audio_path, lang_sym, task_sym, out_file):
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"{audio_path} not found")

    assert os.path.exists(model) and model.endswith(".pth"), f"{model} does not exist"
    assert os.path.exists(config) and config.endswith(".yaml"), f"{config} does not exist"

    lang_sym = f"<{lang_sym.lstrip('<').rstrip('>')}>"
    task_sym = f"<{task_sym.lstrip('<').rstrip('>')}>"

    device = "cuda" if NGPU >= 1 else "cpu"
    print("decoding on device : ", device)

    if os.path.exists(out_file):
        os.remove(out_file)

    outf = open(out_file, "a", newline="", encoding="utf-8")
    csv_writer = csv.writer(outf)
    if outf.tell() == 0:
        csv_writer.writerow(["start", "end", "text"])

    run_start_time = time.time()
    speech2text = Speech2Text(config,
                              model,
                              maxlenratio=MAXLENRATIO,
                              minlenratio=MINLENRATIO,
                              beam_size=BEAM_SIZE,
                              ctc_weight=CTC_WEIGHT,
                              device=device)

    print("loading audio and applying VAD ...")
    speech, sr = sf.read(audio_path)
    assert sr == model_SR, f"Expected sample rate {model_SR}, but got {sr}"

    overlap_samples = int(model_SR * OVERLAP)
    total_len = len(speech)

    feed_start = 0        # model feed cursor (can rewind for overlap)
    last_written_end = 0  # CSV timeline cursor (strictly forward-only)

    pattern1 = r"<\d+\s*.\s*\d+>.*?<\d+\s*.\s*\d+>"
    pattern2 = r"<\d+\s*.\s*\d+>"
    pattern3 = r"<.*?>"

    while feed_start < total_len:
        feed_end = min(total_len, feed_start + int(model_SR * SEGMENT_SIZE))
        speech_segment = speech[feed_start:feed_end]

        # Skip chunks too short for the model's conv layers — prevents RuntimeError.
        if len(speech_segment) < MIN_CHUNK_SAMPLES:
            print(f"Skipping chunk at {feed_start/model_SR:.2f}s — too short "
                  f"({len(speech_segment)} samples < {MIN_CHUNK_SAMPLES} minimum)")
            feed_start = feed_end
            continue

        results = speech2text(speech=speech_segment)
        if isinstance(results, tuple):
            results, _ = results
        text = results[0][0]

        segments = re.findall(pattern1, text)
        print("TEXT : ", text)
        print("SEGMENTS : ", segments)

        if len(segments) == 0:
            # No timestamps from model — write everything from CSV cursor to chunk end.
            clean_text = re.sub(r"<[^>]*>", " ", text).strip()
            clean_text = re.sub(r"\s+", " ", clean_text).strip()

            print(f"Processing recognized segment from "
                  f"{last_written_end/model_SR:.2f} to {feed_end/model_SR:.2f} seconds")
            write_csv(csv_writer, outf, last_written_end, feed_end, clean_text)

            last_written_end = feed_end
            feed_start = feed_end  # no overlap on fallback — avoid infinite loop

        elif len(segments) == 1:
            end_time = float(re.findall(pattern2, segments[0])[-1].strip("<>"))
            if end_time > SEGMENT_SIZE:
                end_time = SEGMENT_SIZE

            # Absolute sample position of the segment boundary in the full audio.
            abs_end = feed_start + int(model_SR * end_time)

            clean_text = re.sub(pattern3, " ", segments[0]).strip()
            clean_text = re.sub(r"\s+", " ", clean_text).strip()

            # CSV row: from last_written_end (NOT feed_start) → abs_end.
            # This keeps the CSV timeline contiguous even when feed_start rewound.
            print(f"Processing recognized segment from "
                  f"{last_written_end/model_SR:.2f} to {abs_end/model_SR:.2f} seconds")
            write_csv(csv_writer, outf, last_written_end, abs_end, clean_text)
            last_written_end = abs_end

            # Rewind feed position for overlap context. CSV cursor stays at abs_end.
            next_feed = abs_end - overlap_samples
            feed_start = next_feed if next_feed > feed_start else abs_end

        else:
            # Multiple timestamped segments — split them, write contiguously.
            chunk_feed_start = feed_start  # fixed reference for relative→absolute conversion

            for seg in segments:
                times = re.findall(pattern2, seg)
                seg_end_time = float(times[-1].strip("<>"))
                if seg_end_time > SEGMENT_SIZE:
                    seg_end_time = SEGMENT_SIZE

                abs_end = chunk_feed_start + int(model_SR * seg_end_time)

                clean_text = re.sub(pattern3, " ", seg).strip()
                clean_text = re.sub(r"\s+", " ", clean_text).strip()

                print(f"Processing recognized segment from "
                      f"{last_written_end/model_SR:.2f} to {abs_end/model_SR:.2f} seconds")
                write_csv(csv_writer, outf, last_written_end, abs_end, clean_text)
                last_written_end = abs_end

            # Rewind feed from the last segment's absolute end.
            last_end_time = float(re.findall(pattern2, segments[-1])[-1].strip("<>"))
            if last_end_time > SEGMENT_SIZE:
                last_end_time = SEGMENT_SIZE
            last_abs_end = chunk_feed_start + int(model_SR * last_end_time)
            next_feed = last_abs_end - overlap_samples
            feed_start = next_feed if next_feed > chunk_feed_start else last_abs_end

    run_end_time = time.time()
    print("time taken to process : ", run_end_time - run_start_time)
    outf.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to the model file (.pth)")
    parser.add_argument("--config", type=str, required=True, help="Path to the config file (.yaml)")
    parser.add_argument("--audio", type=str, required=True, help="Path to the audio file (.wav)")
    parser.add_argument("--lang", type=str, required=True, help="Language symbol (e.g., <hi>)")
    parser.add_argument("--output_path", type=str, required=True, help="Path to the output directory")
    args = parser.parse_args()

    model = args.model
    config = args.config
    audio_path = args.audio
    lang_sym = args.lang
    out_dir = args.output_path
    task_sym = "<asr>"

    out_file = os.path.join(out_dir, f"{lang_sym.strip('<>')}_{os.path.basename(audio_path).split('.')[0]}.csv")

    infer(model, config, audio_path, lang_sym, task_sym, out_file)
    print(f"Transcription saved to {out_file}")
