#!/usr/bin/env python3
"""Prepare the ICSI Meeting Corpus as recording-level Kaldi ASR data.

Each meeting is one recording.  The four far-field table microphones
(``chanE.sph``, ``chanF.sph``, ``chan6.sph``, ``chan7.sph``) are decoded in
that order and merged into one 16-kHz, four-channel WAV file.  NITE
segment annotations provide speaker and segment boundaries; referenced lexical
``w`` elements provide the transcript.

The script intentionally keeps ``text`` word based.  Uppercasing and whitespace
normalisation match the other S3PRL preparation scripts; character tokens and
``|`` word boundaries are created later by the shared dictionary/ASR code.

Example:
    python data_prep/prepare_icsi.py \
        --input-root /net/vol/deegen/db/isci \
        --output-root /path/to/icsi --sph2pipe /path/to/sph2pipe
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import soundfile as sf

try:
    from notsofar_text import normalize_transcript
except ImportError:
    from data_prep.notsofar_text import normalize_transcript


DEFAULT_DEV = {"Bmr021", "Bns001"}
DEFAULT_TEST = {"Bmr013", "Bmr018", "Bro021"}
# Fixed ICSI table-microphone order.  Do not derive this from filename sorting:
# the filename suffixes are not the physical microphone order.
TABLE_CHANNELS = ("chanE.sph", "chanF.sph", "chan6.sph", "chan7.sph")
REF_RE = re.compile(r"id\(([^)]+)\)(?:\.\.id\(([^)]+)\))?")


@dataclass(frozen=True)
class Word:
    element_id: str
    text: str
    category: str


@dataclass(frozen=True)
class Segment:
    segment_id: str
    speaker: str
    start: float
    end: float
    text: str


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def reject(rejected: list[dict], meeting: str, reason: str, **details: object) -> None:
    item = {"meeting": meeting, "reason": reason}
    item.update(details)
    rejected.append(item)


def parse_split_file(path: Path) -> set[str]:
    meetings = set()
    with path.open(encoding="utf-8") as file:
        for line in file:
            line = line.split("#", 1)[0].strip()
            if line:
                meetings.add(line.split()[0])
    return meetings


def parse_split_definitions(definitions: list[str], available: set[str]) -> dict[str, set[str]]:
    if not definitions:
        return {
            "dev": DEFAULT_DEV & available,
            "test": DEFAULT_TEST & available,
            "train": available - DEFAULT_DEV - DEFAULT_TEST,
        }
    result: dict[str, set[str]] = {}
    for definition in definitions:
        if "=" not in definition:
            raise ValueError(f"--split must have NAME=PATH format: {definition}")
        name, split_path = definition.split("=", 1)
        if not name or not split_path:
            raise ValueError(f"--split must have NAME=PATH format: {definition}")
        result[name] = parse_split_file(Path(split_path))
    return result


def find_meetings(signals_root: Path) -> set[str]:
    return {path.name for path in signals_root.iterdir() if path.is_dir()}


def channel_files(meeting_dir: Path) -> list[Path]:
    """Return exactly the four far-field channels in D1--D4 order."""
    return [meeting_dir / name for name in TABLE_CHANNELS if (meeting_dir / name).is_file()]


def decode_and_merge_audio(
    channels: list[Path], output: Path, sph2pipe: str, sample_rate: int
) -> None:
    if len(channels) != len(TABLE_CHANNELS):
        raise ValueError(
            f"expected {len(TABLE_CHANNELS)} table channels, got {len(channels)}"
        )
    if shutil.which(sph2pipe) is None and not Path(sph2pipe).is_file():
        raise FileNotFoundError(
            f"sph2pipe not found: {sph2pipe}. Install sph2pipe or pass --sph2pipe."
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="icsi_sph_") as temp_dir:
        decoded: list[Path] = []
        for index, source in enumerate(channels):
            target = Path(temp_dir) / f"channel_{index:03d}.wav"
            command = [sph2pipe, "-f", "wav", str(source), str(target)]
            subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            decoded.append(target)
        merged = Path(temp_dir) / "merged.wav"
        command = ["sox", "--combine", "merge", *map(str, decoded), str(merged)]
        subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        command = ["sox", str(merged), str(output), "rate", str(sample_rate)]
        subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def word_index(path: Path) -> tuple[dict[str, Word], list[str]]:
    tree = ET.parse(path)
    by_id: dict[str, Word] = {}
    ordered_ids: list[str] = []
    for element in tree.getroot().iter():
        element_id = element.attrib.get("{http://nite.sourceforge.net/}id") or element.attrib.get("nite:id")
        if not element_id:
            continue
        ordered_ids.append(element_id)
        if local_name(element.tag) == "w":
            by_id[element_id] = Word(
                element_id=element_id,
                text="".join(element.itertext()),
                category=element.attrib.get("c", ""),
            )
    return by_id, ordered_ids


def referenced_ids(href: str, ordered_ids: list[str]) -> list[str]:
    match = REF_RE.search(href)
    if not match:
        return []
    start, end = match.groups()
    if end is None:
        return [start]
    try:
        start_index = ordered_ids.index(start)
        end_index = ordered_ids.index(end)
    except ValueError:
        return [start, end]
    if start_index > end_index:
        start_index, end_index = end_index, start_index
    return ordered_ids[start_index : end_index + 1]


def parse_segments(
    segment_path: Path,
    words_path: Path,
    meeting: str,
    rejected: list[dict],
    strict: bool = False,
) -> list[Segment]:
    words, ordered_ids = word_index(words_path)
    tree = ET.parse(segment_path)
    result: list[Segment] = []
    for element in tree.getroot().iter():
        if local_name(element.tag) != "segment":
            continue
        segment_id = element.attrib.get("{http://nite.sourceforge.net/}id") or element.attrib.get("nite:id", "segment")
        speaker = element.attrib.get("participant", "").strip()
        try:
            start = float(element.attrib["starttime"])
            end = float(element.attrib["endtime"])
        except (KeyError, ValueError):
            if strict:
                raise ValueError(f"invalid segment time in {segment_path}:{segment_id}")
            reject(rejected, meeting, "invalid_segment_time", segment_id=segment_id)
            continue
        if not speaker or start < 0 or end <= start:
            if strict:
                raise ValueError(f"invalid segment in {segment_path}:{segment_id}")
            reject(rejected, meeting, "invalid_segment", segment_id=segment_id, speaker=speaker, start=start, end=end)
            continue

        refs: list[str] = []
        for child in element.iter():
            if local_name(child.tag) != "child":
                continue
            refs.extend(referenced_ids(child.attrib.get("href", ""), ordered_ids))
        lexical_words = [words[element_id] for element_id in refs if element_id in words and words[element_id].category in {"W", "TRUNCW"}]
        text = normalize_transcript(" ".join(word.text for word in lexical_words))
        if not text:
            if strict:
                raise ValueError(f"no lexical transcript in {segment_path}:{segment_id}")
            reject(rejected, meeting, "no_lexical_transcript", segment_id=segment_id)
            continue
        result.append(Segment(segment_id, speaker, start, end, text))
    return result


def write_split(
    split: str,
    meetings: Iterable[str],
    signals_root: Path,
    annotation_root: Path,
    output_root: Path,
    sph2pipe: str,
    sample_rate: int,
    strict: bool,
) -> None:
    output = output_root / "MDM" / split
    wav_dir = output / "wav"
    output.mkdir(parents=True, exist_ok=True)
    wav_dir.mkdir(parents=True, exist_ok=True)
    rejected: list[dict] = []
    rows = {name: [] for name in ("wav", "segments", "text", "utt2spk", "reco2dur")}

    for meeting in sorted(meetings):
        meeting_dir = signals_root / meeting
        channels = channel_files(meeting_dir) if meeting_dir.is_dir() else []
        missing_channels = [
            name for name in TABLE_CHANNELS
            if not meeting_dir.is_dir() or not (meeting_dir / name).is_file()
        ]
        if missing_channels:
            message = (
                f"{meeting}: missing required ICSI table microphone(s): "
                + ", ".join(missing_channels)
            )
            if strict:
                raise FileNotFoundError(message)
            reject(
                rejected,
                meeting,
                "missing_required_channels",
                missing_channels=missing_channels,
                required_channels=list(TABLE_CHANNELS),
            )
            continue
        audio_path = wav_dir / f"{meeting}.wav"
        try:
            if not audio_path.exists():
                decode_and_merge_audio(channels, audio_path, sph2pipe, sample_rate)
            info = sf.info(audio_path)
            if info.samplerate != sample_rate:
                raise ValueError(f"expected {sample_rate} Hz, got {info.samplerate}")
            if info.channels != len(TABLE_CHANNELS):
                raise ValueError(
                    f"expected {len(TABLE_CHANNELS)} channels, got {info.channels}"
                )
            duration = info.frames / info.samplerate
        except Exception as error:
            if strict:
                raise
            reject(rejected, meeting, "audio_error", error=str(error))
            continue

        rows["wav"].append(f"{meeting} {audio_path}\n")
        rows["reco2dur"].append(f"{meeting} {duration:.6f}\n")
        segment_files = sorted(annotation_root.glob(f"{meeting}.*.segs.xml"))
        if not segment_files:
            reject(rejected, meeting, "missing_segments_xml")
            continue
        for segment_path in segment_files:
            layer = segment_path.name.split(".")[1]
            words_path = annotation_root.parent / "Words" / f"{meeting}.{layer}.words.xml"
            if not words_path.is_file():
                reject(rejected, meeting, "missing_words_xml", segment_file=str(segment_path))
                continue
            try:
                segments = parse_segments(segment_path, words_path, meeting, rejected, strict=strict)
            except Exception as error:
                if strict:
                    raise
                reject(rejected, meeting, "xml_error", file=str(segment_path), error=str(error))
                continue
            for index, segment in enumerate(segments):
                if segment.end > duration + 0.01:
                    if strict:
                        raise ValueError(
                            f"segment {segment.segment_id} exceeds {meeting} duration"
                        )
                    reject(rejected, meeting, "segment_outside_audio", segment_id=segment.segment_id, end=segment.end, duration=duration)
                    continue
                start_cs, end_cs = round(segment.start * 100), round(segment.end * 100)
                utt = f"{meeting}_{segment.speaker}_{start_cs:07d}_{end_cs:07d}_{layer}_{index:04d}"
                rows["segments"].append(f"{utt} {meeting} {segment.start:.3f} {segment.end:.3f}\n")
                rows["text"].append(f"{utt} {segment.text}\n")
                rows["utt2spk"].append(f"{utt} {segment.speaker}\n")

    for name, lines in rows.items():
        (output / f"{name}.scp" if name == "wav" else output / name).write_text("".join(lines), encoding="utf-8")
    (output / "rejected.jsonl").write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rejected), encoding="utf-8")
    print(f"{split}: {len(rows['wav'])} recordings, {len(rows['text'])} utterances, {len(rejected)} rejects")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--sph2pipe", default="sph2pipe")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--split", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    signals_root = args.input_root / "Signals"
    annotation_root = args.input_root / "ICSIplus" / "Segments"
    available = find_meetings(signals_root)
    splits = parse_split_definitions(args.split, available)
    for split, meetings in splits.items():
        write_split(split, meetings, signals_root, annotation_root, args.output_root, args.sph2pipe, args.sample_rate, args.strict)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
