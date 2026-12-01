"""Create one shared character dictionary from Kaldi ASR text files.

The output uses the same ``symbol count`` format as the existing ASR
``char.dict`` files.  The normalization function is intentionally public so
that dataset loaders and metric code can use the exact same token policy.
"""

import argparse
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator, Sequence

WORD_BOUNDARY = "|"
_WHITESPACE = re.compile(r"\s+")


def normalize_transcript(text: str) -> str:
    # Lateinische Buchstaben großschreiben
    chars = []

    for char in text:
        if "LATIN" in unicodedata.name(char, ""):
            chars.append(char.upper())
        else:
            chars.append(char)

    text = "".join(chars)

    # Whitespace vereinheitlichen
    text = re.sub(r"\s+", " ", text).strip()

    if not text:
        return ""

    # Wortgrenzen durch | ersetzen
    text = text.replace(" ", "|")

    # Das abschließende Boundary-Symbol explizit als Target mitführen.  So ist
    # die Konvention unabhängig davon, ob der Encoder später noch eines ergänzt.
    return text if text.endswith(WORD_BOUNDARY) else text + WORD_BOUNDARY


# def normalize_transcript(text: str) -> str:
#     chars = []

#     for char in text:
#         if "LATIN" in unicodedata.name(char, ""):
#             chars.append(char.upper())
#         else:
#             chars.append(char)

#     text = "".join(chars)

#     # Whitespace vereinheitlichen
#     text = re.sub(r"\s+", " ", text).strip()

#     return text


# def normalize_transcript(text: str) -> list[str]:
#     """Normalize a transcript into the character tokens used by CTC.

#     Latin text is uppercased, while non-Latin Unicode characters are kept.
#     Runs of whitespace become one word-boundary token and one final boundary
#     token is appended, matching the existing AMI/DiPCo target convention.
#     """
#     text = _WHITESPACE.sub(" ", text.strip()).upper()
#     if not text:
#         return [WORD_BOUNDARY]

#     text = text.replace(" ", WORD_BOUNDARY)
#     tokens = list(text)
#     if not tokens or tokens[-1] != WORD_BOUNDARY:
#         tokens.append(WORD_BOUNDARY)
#     return tokens


def normalized_transcript_text(text: str) -> str:
    """Return normalized tokens in the space-separated runtime format."""
    return " ".join(normalize_transcript(text))


def iter_transcripts(
    text_files: Sequence[Path], strict: bool = False
) -> Iterator[tuple[Path, str, list[str]]]:
    """Yield ``(source_file, utterance_id, normalized_tokens)`` records."""
    for text_file in text_files:
        with text_file.open("r", encoding="utf-8") as file:
            for line_number, raw_line in enumerate(file, start=1):
                line = raw_line.rstrip("\n\r")
                if not line.strip():
                    if strict:
                        raise ValueError(f"Empty line in {text_file}:{line_number}")
                    continue

                fields = line.split(None, 1)
                if len(fields) != 2 or not fields[1].strip():
                    message = f"Malformed line in {text_file}:{line_number}"
                    if strict:
                        raise ValueError(message)
                    continue

                utterance_id, transcript = fields
                yield text_file, utterance_id, normalize_transcript(transcript)


def resolve_text_files(
    text_files: Iterable[str], data_dirs: Iterable[str]
) -> list[Path]:
    """Resolve explicit text files and dataset directories to text files."""
    resolved = [Path(path) for path in text_files]
    resolved.extend(Path(path) / "text" for path in data_dirs)
    if not resolved:
        raise ValueError("Provide at least one --text-file or --data-dir")

    missing = [path for path in resolved if not path.is_file()]
    if missing:
        missing_text = "\n".join(f"  {path}" for path in missing)
        raise FileNotFoundError(f"Missing text file(s):\n{missing_text}")
    return resolved


def write_dictionary(counts: Counter[str], output_file: Path) -> None:
    """Write counts in the legacy Fairseq-compatible dictionary format."""
    if WORD_BOUNDARY not in counts:
        raise ValueError("No word-boundary token '|' was found")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    ordered_symbols = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    with output_file.open("w", encoding="utf-8") as file:
        for symbol, count in ordered_symbols:
            if any(character.isspace() for character in symbol):
                print(f"Whitespace-bearing symbol is invalid: {symbol}")
                raise ValueError(f"Whitespace-bearing symbol is invalid: {symbol!r}")
            file.write(f"{symbol} {count}\n")


def build_dictionary(
    text_files: Sequence[Path], output_file: Path, strict: bool = False
) -> dict[str, int]:
    """Build and write a shared dictionary, returning summary statistics."""
    counts: Counter[str] = Counter()
    utterance_count = 0
    skipped_count = 0

    for text_file in text_files:
        before = utterance_count
        for _, _, tokens in iter_transcripts([text_file], strict=strict):
            counts.update(tokens)
            utterance_count += 1
        with text_file.open("r", encoding="utf-8") as file:
            skipped_count += sum(
                1 for line in file if not line.strip() or len(line.split(None, 1)) != 2
            )
        if utterance_count == before and strict:
            raise ValueError(f"No valid transcripts found in {text_file}")

    write_dictionary(counts, output_file)
    return {
        "files": len(text_files),
        "utterances": utterance_count,
        "skipped_lines": skipped_count,
        "symbols": len(counts),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a shared character dictionary from Kaldi text files."
    )
    parser.add_argument(
        "--text-file",
        action="append",
        default=[],
        help="Kaldi text file; repeat for each training split.",
    )
    parser.add_argument(
        "--data-dir",
        action="append",
        default=[],
        help="Kaldi data directory containing text; repeat for each dataset.",
    )
    parser.add_argument(
        "--output-file",
        required=True,
        help="Output path for the shared symbol-count dictionary.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail instead of skipping empty or malformed text lines.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    text_files = resolve_text_files(args.text_file, args.data_dir)
    summary = build_dictionary(
        text_files=text_files,
        output_file=Path(args.output_file),
        strict=args.strict,
    )
    print(
        "Created shared dictionary: "
        f"{args.output_file} "
        f"({summary['symbols']} symbols from {summary['utterances']} utterances; "
        f"{summary['skipped_lines']} skipped lines)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
