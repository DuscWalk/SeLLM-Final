"""Fetch pinned arXiv papers, verify them, and make the reading guide work offline."""

import argparse
import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path

PAPERS = Path(__file__).resolve().parents[1] / "papers"


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != expected:
        raise SystemExit(
            f"{path.name}: SHA-256 mismatch; got {actual}, expected {expected}"
        )


def extract_pages(pdf: Path) -> None:
    # Some typeset equations contain literal form feeds, so get actual PDF page numbers.
    info = subprocess.check_output(["pdfinfo", pdf], env={**os.environ, "LC_ALL": "C"})
    count = int(re.search(rb"^Pages:\s*(\d+)", info, re.M)[1])
    pages = []
    for n in range(1, count + 1):
        text = subprocess.check_output(
            ["pdftotext", "-layout", "-f", str(n), "-l", str(n), pdf, "-"]
        ).decode("utf-8")
        text = re.sub(r"[\x00-\x08\x0b-\x1f]", " ", text).strip()
        pages.append(f"=== PDF page {n}/{count} ===\n{text}\n")
    out = PAPERS / "text" / f"{pdf.stem}.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(pages), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Only verify local copies; no network or writes",
    )
    mode.add_argument(
        "--text", action="store_true", help="Extract searchable text with Poppler"
    )
    args = parser.parse_args()
    guide = (PAPERS / "README.md").read_text(encoding="utf-8")
    for line in (PAPERS / "SHA256SUMS").read_text().splitlines():
        expected, filename = line.split()
        pdf = PAPERS / filename
        version = pdf.stem.rsplit("-", 1)[1]
        url = f"https://arxiv.org/pdf/{version}"
        if url not in guide:
            raise SystemExit(f"Missing reading guide entry: {version}")
        if not pdf.exists():
            if args.check:
                raise SystemExit(
                    f"Missing {pdf.name}; run scripts/papers.py to download it"
                )
            with tempfile.TemporaryDirectory(dir=PAPERS, prefix=".fetch-") as tmp:
                part = Path(tmp) / filename
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--retry",
                        "2",
                        "--max-time",
                        "90",
                        "-o",
                        str(part),
                        url,
                    ],
                    check=True,
                )
                verify(part, expected)
                part.replace(pdf)
        else:
            verify(pdf, expected)
        guide = guide.replace(url, filename)
        print(f"OK  {filename}")
        if args.text:
            extract_pages(pdf)

    if "https://arxiv.org/pdf/" in guide:
        raise SystemExit("Reading guide contains an unpinned PDF")
    if not args.check:
        (PAPERS / "index.local.md").write_text(guide, encoding="utf-8")


if __name__ == "__main__":
    main()
