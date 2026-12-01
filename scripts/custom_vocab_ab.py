#!/usr/bin/env python3
"""Compare native fw transcribe with and without custom vocabulary (#21).

From the repository root, with Python 3 and FFmpeg built with the flite filter:

    cargo +1.95.0 build --locked --release --bin fw --example wer_probe
    python3 scripts/custom_vocab_ab.py /path/to/ggml-tiny.en.bin > vocab-ab.json

Use --fw and --wer-probe for a non-default target directory. The JSON contains
the audio hashes, both transcripts for every clip, corpus word error rate from
the repository's wer_probe, and silence outcomes. Exact recovery is reported
separately for six names and two SKUs. SKU references use their printed form
while the synthesizer speaks the letters and digits. The term metric preserves
internal hyphens; the standard corpus WER uses the repository's normalization.
The synthetic utterances are a reproducible smoke corpus for one voice.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Utterance:
    reference: str
    spoken: str = ""
    group: str = "proper_name"


CASES = {
    "Kubernetes": Utterance("We use Kubernetes for our service."),
    "Copeland": Utterance("The condenser is a Copeland scroll."),
    "Danfoss": Utterance("Please send a Danfoss compressor."),
    "Lennox": Utterance("Call the Lennox service desk."),
    "Emerson": Utterance("Replace the Emerson contactor."),
    "Heatcraft": Utterance("The evaporator is a Heatcraft unit."),
    "MTR-4482": Utterance(
        "Please order part MTR-4482.", "Please order part em tee are four four eight two.", "sku"
    ),
    "ZB45KCE": Utterance(
        "We need the ZB45KCE compressor.", "We need the zee bee four five kay see ee compressor.", "sku"
    ),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fixtures(directory):
    paths = {}
    for term, case in CASES.items():
        sentence = case.spoken or case.reference
        wav = directory / (term + ".wav")
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
            f"flite=text={sentence}:voice=slt", "-ar", "16000", "-ac", "1",
            "-c:a", "pcm_s16le", str(wav),
        ], check=True)
        paths[term] = wav
    for seconds in (2, 4, 8):
        key = f"silence-{seconds}s"
        wav = directory / (key + ".wav")
        subprocess.run([
            "ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i",
            "anullsrc=r=16000:cl=mono", "-t", str(seconds), "-c:a", "pcm_s16le", str(wav),
        ], check=True)
        paths[key] = wav
    paths["jfk"] = directory / "jfk.wav"
    shutil.copyfile(ROOT / "tests/fixtures/native/jfk_cut8.bin", paths["jfk"])
    return paths


def transcribe(args, paths, biased):
    command = [
        str(args.fw), "transcribe", "--backend", "whisper-cpp", "--model", str(args.model),
        "--language", "en", "--no-timestamps", "--no-fallback", "--temperature", "0",
        "--beam-size", "1", "--threads", "2", "--no-gpu", "--no-diarize", "--no-persist", "--json",
    ]
    if biased:
        command += ["--custom-vocab", ",".join(CASES), "--custom-vocab-bias", "2"]
    for path in paths.values():
        command += ["--input", str(path)]
    env = {**os.environ, "FRANKEN_WHISPER_NATIVE_ROLLOUT_STAGE": "sole"}
    result = subprocess.run(command, env=env, stdout=subprocess.PIPE, text=True)
    records = [json.loads(line) for line in result.stdout.splitlines()]
    for row in records:
        if row["status"] != "ok":
            raise RuntimeError(f"{row['input']}: {row['error']}")
    result.check_returncode()
    if [row["input"] for row in records] != [str(path) for path in paths.values()]:
        raise RuntimeError("fw did not return one batch report per input in order")
    return {key: row["report"]["result"]["transcript"] for key, row in zip(paths, records)}


def word_errors(scorer, directory, reference, transcript):
    ref = directory / "reference.txt"
    hyp = directory / "hypothesis.txt"
    ref.write_text(reference, encoding="utf-8")
    hyp.write_text(transcript, encoding="utf-8")
    result = subprocess.check_output([scorer, ref, hyp], text=True)
    fields = dict(field.split("=") for field in result.split()[1:])
    return int(fields["edits"]), int(fields["ref_words"])


def literal_words(text):
    return re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower())


def contains_term(words, term):
    # Match consecutive complete words. Preserve internal punctuation in a code
    # so MTR-4482, MTR 4482, and MTR-4482-A have distinct term-level outcomes.
    target = literal_words(term)
    return any(words[start:start + len(target)] == target
               for start in range(len(words) - len(target) + 1))


def score(transcripts, scorer, directory):
    edits = reference_words = targets_recovered = 0
    silence_with_text = silence_clips = 0
    rows = {}
    groups = {case.group: {"targets": 0, "recovered": 0} for case in CASES.values()}
    for key, transcript in transcripts.items():
        words = literal_words(transcript)
        detected = [term for term in CASES if contains_term(words, term)]
        row = {"transcript": transcript, "vocabulary_terms": detected}
        if key in CASES:
            case = CASES[key]
            n_edits, n_ref = word_errors(scorer, directory, case.reference, transcript)
            found = key in detected
            groups[case.group]["targets"] += 1
            groups[case.group]["recovered"] += found
            row.update(reference=case.reference, spoken=case.spoken or case.reference, group=case.group,
                       edits=n_edits, reference_words=n_ref, target_recovered=found)
            edits += n_edits
            reference_words += n_ref
            targets_recovered += found
        elif key.startswith("silence-"):
            silence_clips += 1
            silence_with_text += bool(transcript.strip())
        rows[key] = row
    return {
        "clips": rows,
        "domain": {"edits": edits, "reference_words": reference_words,
                   "wer": edits / reference_words, "targets": len(CASES),
                   "targets_recovered": targets_recovered, "by_group": groups},
        "silence": {"clips": silence_clips, "with_text": silence_with_text,
                    "false_positive_rate": silence_with_text / silence_clips},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    release = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "release"
    parser.add_argument("model", type=Path, help="local English-capable GGML Whisper model")
    parser.add_argument("--fw", type=Path, default=release / "fw")
    parser.add_argument("--wer-probe", type=Path, default=release / "examples/wer_probe")
    args = parser.parse_args()
    args.model = args.model.resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="fw-vocab-ab-") as temp:
        directory = Path(temp)
        paths = fixtures(directory)
        report = {
            "model": args.model.name, "model_sha256": sha256(args.model),
            "fw_sha256": sha256(args.fw),
            "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
            "audio_sha256": {key: sha256(path) for key, path in paths.items()},
            "bias": 2, "beam_size": 1, "temperature": 0, "threads": 2,
        }
        for name, biased in (("baseline", False), ("custom_vocab", True)):
            report[name] = score(transcribe(args, paths, biased), args.wer_probe, directory)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
