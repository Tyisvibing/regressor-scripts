#!/usr/bin/env python3
"""Extract chapter text from a novgo.net novel by chapter number.

Examples:
    python novgo_scraper.py --start 50 --end 70
    python novgo_scraper.py --start 100            # 100 to the last chapter
    python novgo_scraper.py --list                 # show the chapter list
    python novgo_scraper.py https://novgo.net/some-other-novel.html --start 1 --end 5
"""
import argparse
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

DEFAULT_NOVEL = "https://novgo.net/a-regressors-tale-of-cultivation.html"
DEFAULT_OUTPUT_DIR = str(Path.home() / "chapters" / "chapter")
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/120 Safari/537.36"),
}


def fetch(session, url, retries=3, **kw):
    for attempt in range(1, retries + 1):
        try:
            r = session.get(url, headers=HEADERS, timeout=30, **kw)
            r.raise_for_status()
            return r.text
        except requests.RequestException as e:
            if attempt == retries:
                raise
            print(f"  retry {attempt} after error: {e}", file=sys.stderr)
            time.sleep(3 * attempt)


def novel_index_url(url):
    """Accept the novel page or any chapter URL; return the novel page URL."""
    p = urlparse(url)
    parts = [s for s in p.path.split("/") if s]
    slug = parts[0].removesuffix(".html")
    return f"{p.scheme}://{p.netloc}/{slug}.html"


def get_chapter_list(session, novel_url):
    """Return [(number, title, url)] for every chapter, in site order.
    The prologue gets number 0."""
    index_html = fetch(session, novel_url)
    soup = BeautifulSoup(index_html, "html.parser")
    root = soup.find(attrs={"data-novel-id": True})
    if not root:
        sys.exit(f"Could not find the novel id on {novel_url}")
    novel_id = root["data-novel-id"]

    opts_html = fetch(session, urljoin(novel_url, "/ajax-chapter-option"),
                      params={"novelId": novel_id})
    chapters = []
    for opt in BeautifulSoup(opts_html, "html.parser").find_all("option"):
        title = opt.get_text(strip=True)
        href = opt.get("value", "")
        m = re.match(r"chapter\s+(\d+)", title, re.I) or re.search(r"/chapter-(\d+)-", href)
        num = int(m.group(1)) if m else (0 if "prologue" in title.lower() else None)
        chapters.append((num, title, urljoin(novel_url, href)))
    return chapters


def parse_chapter(html, url):
    soup = BeautifulSoup(html, "html.parser")
    content = soup.find(id="chapter-content")
    if content is None:
        raise ValueError(f"No #chapter-content found at {url}")

    for tag in content.find_all(["script", "style", "iframe", "ins", "noscript"]):
        tag.decompose()
    for tag in content.find_all(class_=re.compile(r"(ad|slot|fwn-slot)", re.I)):
        tag.decompose()

    paragraphs = [re.sub(r"\s+", " ", p.get_text(" ", strip=True))
                  for p in content.find_all("p")]
    paragraphs = [p for p in paragraphs if p]
    if not paragraphs:
        paragraphs = [l.strip() for l in content.get_text("\n").splitlines() if l.strip()]
    return paragraphs


def safe_name(s):
    return re.sub(r"[^\w\-. ()]+", "_", s).strip()[:120]


def chapter_file(out_dir, url):
    """Path a chapter at `url` is saved to inside `out_dir`."""
    slug = url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".html")
    return Path(out_dir) / f"{safe_name(slug)}.md"


def chapter_text(session, title, url):
    """Download a chapter and return (markdown text, paragraph count)."""
    paragraphs = parse_chapter(fetch(session, url), url)
    return f"# {title}\n\n" + "\n\n".join(paragraphs) + "\n", len(paragraphs)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("novel_url", nargs="?", default=DEFAULT_NOVEL,
                    help="novel page or any chapter URL (default: A Regressor's Tale)")
    ap.add_argument("-s", "--start", type=int, default=1, help="first chapter number")
    ap.add_argument("-e", "--end", type=int, help="last chapter number (default: last)")
    ap.add_argument("-o", "--output-dir", default=DEFAULT_OUTPUT_DIR,
                    help=f"directory for one .md per chapter (default: {DEFAULT_OUTPUT_DIR})")
    ap.add_argument("--single-file", help="write everything into this one file instead")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-download chapters that already exist")
    ap.add_argument("--list", action="store_true", help="print the chapter list and exit")
    ap.add_argument("--delay", type=float, default=1.5,
                    help="seconds between requests (default 1.5)")
    args = ap.parse_args()

    session = requests.Session()
    chapters = get_chapter_list(session, novel_index_url(args.novel_url))

    if args.list:
        for num, title, url in chapters:
            print(f"{'' if num is None else num:>5}  {title}")
        print(f"{len(chapters)} entries")
        return

    end = args.end if args.end is not None else float("inf")
    selected = [c for c in chapters if c[0] is not None and args.start <= c[0] <= end]
    if not selected:
        sys.exit(f"No chapters numbered {args.start}-{args.end or 'end'} found.")
    print(f"Fetching {len(selected)} chapter(s): {selected[0][1]} -> {selected[-1][1]}")

    out_dir = Path(args.output_dir)
    if not args.single_file:
        out_dir.mkdir(parents=True, exist_ok=True)
    combined = open(args.single_file, "a", encoding="utf-8") if args.single_file else None

    done = 0
    try:
        for i, (num, title, url) in enumerate(selected, 1):
            out = chapter_file(out_dir, url)
            if not combined and out.exists() and not args.overwrite:
                print(f"[{i}/{len(selected)}] skip {title} (already downloaded)")
                continue

            text, n_paragraphs = chapter_text(session, title, url)
            if combined:
                combined.write(text + "\n---\n\n")
                combined.flush()
            else:
                out.write_text(text, encoding="utf-8")
            done += 1
            print(f"[{i}/{len(selected)}] {title} ({n_paragraphs} paragraphs)")
            if i < len(selected):
                time.sleep(args.delay)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
    finally:
        if combined:
            combined.close()

    print(f"Done: {done} chapter(s) downloaded.")


if __name__ == "__main__":
    main()
