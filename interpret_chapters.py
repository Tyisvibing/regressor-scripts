#!/usr/bin/env python3
"""Run scraped chapters through a local LLM (llama-server / any
OpenAI-compatible endpoint) and save an interpretation for each chapter.

If nothing is answering at --url, llama-server is started automatically
(Qwen3-8B, 16k context) and stopped when the script finishes:
    python interpret_chapters.py chapters/

Scrape a chapter (or range) from novgo.net and interpret it in one go
(already-downloaded chapters are reused):
    python interpret_chapters.py --chapter 91
    python interpret_chapters.py --chapter 91-95 --color-dialogue

Colour each character's dialogue (main character in white, everyone else
gets an auto-generated colour that stays the same across chapters):
    python interpret_chapters.py chapters/ --color-dialogue
    python interpret_chapters.py chapters/ --only-color      # skip interpretations

Write one combined summary of key events and prominent characters across a
range (chapters that are already interpreted are reused, not redone):
    python interpret_chapters.py chapters/read -s 1 -e 164 --digest digest-1-164.md
"""
import argparse
import atexit
import colorsys
import json
import re
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import requests

DEFAULT_PROMPT = """You are helping a reader follow a translated Korean cultivation web novel \
("A Regressor's Tale of Cultivation"). For the chapter below, write:

## Summary
A concise summary of what happens (4-6 sentences).

## Key Events & Developments
Short bullet points of important plot events, power/cultivation progress, and revelations.

## Characters
Characters who appear and what they do or how they change (one line each).

## Terms & Concepts
Briefly explain cultivation terms, techniques, realms, or setting lore that matter \
in this chapter (e.g. Qi Refining stars, True Words, spiritual meridians).

## Interpretation
2-4 sentences on what this chapter means for the larger story: motivations, \
foreshadowing, themes.

Be concise. Ignore translator notes, Discord links or donation messages at the end."""

SPEAKER_PROMPT = """You identify who speaks each line of dialogue in a chapter of a \
first-person web novel. Every quoted line is tagged with an id like [Q12] just before \
the opening quote mark.

The narrator ("I") is the main character, {mc}. For any line spoken by the narrator, \
answer MC.

Output exactly one line per id, in order, in the form:
Q1: Name
Q2: MC
...
Use each character's name as the text spells it, and keep the same spelling every time. \
If a character is only described (e.g. "the old man"), use that description. \
If you truly cannot tell who speaks, answer Unknown. Output nothing else."""

DEFAULT_CHAPTERS_DIR = str(Path.home() / "chapters" / "chapter")
DEFAULT_FORMATTED_DIR = str(Path(DEFAULT_CHAPTERS_DIR) / "coloured chapters")
DEFAULT_INTERP_DIR = str(Path(DEFAULT_CHAPTERS_DIR) / "interpretations")
# {parallel} slots share one pool of {ctx} tokens of KV cache (llama-server's
# unified KV: any one slot may use the whole pool, so it need not grow with the
# slot count). Without flash attention the compute buffer also grows with ctx,
# so VRAM is roughly model 4.7 GiB + ctx * (144 KiB KV + ~64 KiB compute).
DEFAULT_SERVER_CMD = ("llama-server -hf Qwen/Qwen3-8B-GGUF:Q4_K_M "
                      "-np {parallel} -c {ctx} --kv-unified --port {port}")


# Largest pool that leaves ~2.5 GiB spare on a 16 GiB card next to the desktop
# (~13.5 GiB in total). Six average chapters (~5.5k tokens each) use ~33k of it.
DEFAULT_CTX = 40960
MC_COLOR = "#ffffff"
UNKNOWN_COLOR = "#9e9e9e"
MC_ALIASES = {"mc", "i", "me", "narrator", "the narrator", "protagonist",
              "the protagonist", "main character"}
# Opening curly or straight double quote up to the matching close (or end of paragraph).
QUOTE_RE = re.compile(r"“[^”\n]*(?:”|$)|\"[^\"\n]*(?:\"|$)", re.M)


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


_local = threading.local()


def _session():
    """One keep-alive requests.Session per worker thread."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
    return _local.session


def chat(base_url, model, system, user, temperature, max_tokens, timeout):
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        # Turn off "thinking" for Qwen3-style models; other servers ignore this.
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = _session().post(f"{base_url}/chat/completions", json=payload, timeout=timeout)
    if not r.ok:  # surface the server's reason (e.g. "exceeds the available context size")
        try:
            msg = r.json()["error"]["message"]
        except Exception:
            msg = r.text[:300]
        raise requests.HTTPError(f"{r.status_code}: {msg}", response=r)
    text = r.json()["choices"][0]["message"]["content"] or ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def server_up(base_url):
    health = base_url.rsplit("/v1", 1)[0] + "/health"
    try:
        return requests.get(health, timeout=5).status_code == 200
    except requests.RequestException:
        return False


def wait_for_server(base_url, timeout=600, proc=None):
    start = time.time()
    while time.time() - start < timeout:
        if server_up(base_url):
            return True
        if proc is not None and proc.poll() is not None:
            return False  # the server we started has died
        print("Waiting for LLM server (model may still be loading)...", file=sys.stderr)
        time.sleep(5)
    return False


def start_server(args):
    """Launch llama-server on the port from --url. Returns the process."""
    u = urlparse(args.url)
    if u.hostname not in ("localhost", "127.0.0.1", "::1"):
        sys.exit(f"LLM server at {args.url} not reachable (not local, so not auto-starting).")
    port = u.port or 8080
    cmd = shlex.split(args.server_cmd.format(
        port=port, parallel=args.parallel, ctx=args.ctx or DEFAULT_CTX))
    log = open(args.server_log, "a", encoding="utf-8")
    print(f"Starting LLM server: {' '.join(cmd)}  (log: {args.server_log})", file=sys.stderr)
    try:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL)
    except FileNotFoundError:
        sys.exit(f"Could not run {cmd[0]!r}; install it or pass --server-cmd.")
    if not args.keep_server:
        def stop():
            if proc.poll() is None:
                print("Stopping LLM server.", file=sys.stderr)
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
        atexit.register(stop)
    return proc


# ---------------------------------------------------------------- scraping

def parse_chapter_range(spec):
    """'91' -> (91, 91); '91-95' -> (91, 95)."""
    m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", spec)
    if not m:
        raise argparse.ArgumentTypeError(f"expected N or N-M, got {spec!r}")
    lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
    if hi < lo:
        raise argparse.ArgumentTypeError(f"range end {hi} is before start {lo}")
    return lo, hi


def scrape_chapters(lo, hi, args):
    """Download chapters lo..hi with novgo_scraper (skipping ones already on
    disk) and return their file paths in order."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import novgo_scraper as ns

    session = requests.Session()
    chapters = ns.get_chapter_list(session, ns.novel_index_url(args.novel_url))
    selected = [c for c in chapters if c[0] is not None and lo <= c[0] <= hi]
    if not selected:
        sys.exit(f"No chapters numbered {lo}-{hi} found on {args.novel_url}")

    out_dir = Path(args.chapters_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, fetched = [], 0
    for num, title, url in selected:
        path = ns.chapter_file(out_dir, url)
        if path.exists() and not args.rescrape:
            print(f"Using saved {path.name}", flush=True)
        else:
            if fetched:
                time.sleep(args.delay)
            print(f"Scraping {title} ...", end="", flush=True)
            text, n = ns.chapter_text(session, title, url)
            path.write_text(text, encoding="utf-8")
            fetched += 1
            print(f" {n} paragraphs -> {path}", flush=True)
        files.append(path)
    return files


# ---------------------------------------------------------------- dialogue colours

class Palette:
    """Speaker -> colour map, saved to JSON so a character keeps its colour
    across chapters and runs. New speakers get hues spaced by the golden
    ratio, at a lightness that reads well on a dark background."""

    def __init__(self, path):
        self.path = path
        self.colors = json.loads(path.read_text()) if path.exists() else {}
        self.lock = threading.Lock()  # shared by the worker threads

    def get(self, speaker):
        if speaker == "MC":
            return MC_COLOR
        if speaker == "Unknown":
            return UNKNOWN_COLOR
        key = speaker.lower()
        with self.lock:
            if key not in self.colors:
                hue = (0.07 + len(self.colors) * 0.618033988749895) % 1.0
                r, g, b = colorsys.hls_to_rgb(hue, 0.66, 0.75)
                self.colors[key] = "#{:02x}{:02x}{:02x}".format(
                    round(r * 255), round(g * 255), round(b * 255))
            return self.colors[key]

    def save(self):
        with self.lock:
            data = json.dumps(self.colors, indent=2, ensure_ascii=False)
            self.path.write_text(data)


def normalize_speaker(name, mc_name):
    name = re.sub(r"[*_`\"“”\[\]]", "", name).strip().rstrip(".")
    low = name.lower()
    if not name or low in {"unknown", "?", "n/a", "none"}:
        return "Unknown"
    if low in MC_ALIASES or low == mc_name.lower() or (
            mc_name and low in mc_name.lower().split()):
        return "MC"
    return name


def attribute_speakers(chapter, args):
    """Return (quote matches, {index: speaker}) for the chapter text."""
    quotes = list(QUOTE_RE.finditer(chapter))
    if not quotes:
        return quotes, {}
    parts, last = [], 0
    for n, m in enumerate(quotes, 1):
        parts += [chapter[last:m.start()], f"[Q{n}]", m.group(0)]
        last = m.end()
    parts.append(chapter[last:])
    marked = "".join(parts)

    system = SPEAKER_PROMPT.format(mc=args.main_character)
    reply = chat(args.url, args.model, system, f"CHAPTER TEXT:\n\n{marked}",
                 0.1, 200 + 20 * len(quotes), args.timeout)
    speakers = {}
    for qid, name in re.findall(r"Q(\d+)\s*[:\-–—]\s*(.+)", reply):
        speakers[int(qid)] = normalize_speaker(name, args.main_character)
    return quotes, speakers


def render_colored(chapter, quotes, speakers, palette):
    out, last, used = [], 0, {}
    for n, m in enumerate(quotes, 1):
        who = speakers.get(n, "Unknown")
        color = palette.get(who)
        used.setdefault(who, color)
        out += [chapter[last:m.start()],
                f'<span style="color:{color}">{m.group(0)}</span>']
        last = m.end()
    out.append(chapter[last:])
    body = "".join(out)

    if used:
        legend = " · ".join(
            f'<span style="color:{c}">{"Main character" if w == "MC" else w}</span>'
            for w, c in used.items())
        title, _, rest = body.partition("\n")
        if not title.startswith("#"):
            title = "# " + title
        body = f"{title}\n\n> Speakers: {legend}\n{rest}"
    return body


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?",
                    help="chapter .md/.txt file or directory of them "
                         "(not needed with --chapter)")
    scr = ap.add_argument_group("scrape then interpret")
    scr.add_argument("-c", "--chapter", type=parse_chapter_range, metavar="N[-M]",
                     help="scrape chapter N (or N-M) from novgo.net, then interpret it")
    scr.add_argument("--novel-url", default="https://novgo.net/a-regressors-tale-of-cultivation.html",
                     help="novel page or any chapter URL to scrape from")
    scr.add_argument("--chapters-dir", default=DEFAULT_CHAPTERS_DIR,
                     help=f"where scraped chapters are saved (default: {DEFAULT_CHAPTERS_DIR})")
    scr.add_argument("--rescrape", action="store_true",
                     help="download the chapter again even if it is already saved")
    scr.add_argument("--delay", type=float, default=1.5,
                     help="seconds between chapter downloads (default 1.5)")
    ap.add_argument("-o", "--output-dir", default=DEFAULT_INTERP_DIR,
                    help=f"where interpretations go (default: {DEFAULT_INTERP_DIR})")
    ap.add_argument("--url", default="http://localhost:8080/v1",
                    help="OpenAI-compatible base URL (llama-server: :8080/v1, "
                         "Ollama: :11434/v1, LM Studio: :1234/v1)")
    ap.add_argument("--model", default="local", help="model name (needed for Ollama)")
    ap.add_argument("--prompt-file", help="file with a custom instruction prompt")
    ap.add_argument("--no-context", action="store_true",
                    help="don't pass the previous chapter's summary for continuity")
    ap.add_argument("--overwrite", action="store_true",
                    help="redo chapters that already have output")
    ap.add_argument("--combined", help="also append all results into this file")
    ap.add_argument("--digest", metavar="FILE",
                    help="also write one combined summary of key events and prominent "
                         "characters across all the chapters to FILE (overwritten)")
    ap.add_argument("--digest-group", type=int, default=10, metavar="N",
                    help="chapters per group in the digest's first pass (default 10)")
    ap.add_argument("--digest-max-tokens", type=int, default=1500,
                    help="max tokens per group digest; the final overview gets twice "
                         "this (default 1500)")
    ap.add_argument("-s", "--start", type=int, help="only chapters numbered >= this")
    ap.add_argument("-e", "--end", type=int, help="only chapters numbered <= this")
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--max-tokens", type=int, default=1000)
    ap.add_argument("-j", "--parallel", type=int, default=6,
                    help="chapters processed at once (default 6). Chapters are split "
                         "into this many runs in order, so each run still passes the "
                         "previous chapter's summary along. Should match the server's "
                         "slot count (-np), which autostart sets for you")
    srv_ctx_help = ("total KV-cache tokens shared by all slots when autostarting "
                    f"(default: {DEFAULT_CTX})")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per chapter")
    srv = ap.add_argument_group("server autostart")
    srv.add_argument("--no-autostart", action="store_true",
                     help="don't launch llama-server if nothing is answering at --url")
    srv.add_argument("--server-cmd", default=DEFAULT_SERVER_CMD,
                     help="command used to start the server; {port} is filled in "
                          f"(default: {DEFAULT_SERVER_CMD})")
    srv.add_argument("--server-log", default="llama-server.log",
                     help="where the server's output goes (default: llama-server.log)")
    srv.add_argument("--ctx", type=int, help=srv_ctx_help)
    srv.add_argument("--keep-server", action="store_true",
                     help="leave the auto-started server running when done")
    col = ap.add_argument_group("dialogue colouring")
    col.add_argument("--color-dialogue", action="store_true",
                     help="also write a copy of each chapter with every speaker's "
                          "dialogue in its own colour (main character in white)")
    col.add_argument("--only-color", action="store_true",
                     help="only do the dialogue colouring, skip interpretations")
    col.add_argument("--formatted-dir", default=DEFAULT_FORMATTED_DIR,
                     help=f"where coloured chapters go (default: {DEFAULT_FORMATTED_DIR})")
    col.add_argument("--main-character", default="Seo Eun-hyun",
                     help="the narrator's name; their lines are white")
    args = ap.parse_args()
    do_color = args.color_dialogue or args.only_color
    do_interp = not args.only_color

    if args.chapter:
        if args.input:
            ap.error("give either an input path or --chapter, not both")
        src = Path(args.chapters_dir)
        files = scrape_chapters(*args.chapter, args)
    elif args.input:
        src = Path(args.input)
        if src.is_dir():
            files = sorted([*src.glob("*.md"), *src.glob("*.txt")], key=natural_key)
        else:
            files = [src]
    else:
        ap.error("give an input file/directory, or --chapter N to scrape one")

    def chap_num(p):
        m = re.search(r"chapter-(\d+)", p.name)
        return int(m.group(1)) if m else None
    if not args.chapter and (args.start is not None or args.end is not None):
        lo = args.start if args.start is not None else 0
        hi = args.end if args.end is not None else float("inf")
        files = [f for f in files if chap_num(f) is not None and lo <= chap_num(f) <= hi]
    if not files:
        sys.exit(f"No .md or .txt chapter files found in {src}")

    system = Path(args.prompt_file).read_text() if args.prompt_file else DEFAULT_PROMPT
    out_dir = Path(args.output_dir)
    fmt_dir = Path(args.formatted_dir)
    if do_interp:
        out_dir.mkdir(parents=True, exist_ok=True)
    palette = None
    if do_color:
        fmt_dir.mkdir(parents=True, exist_ok=True)
        palette = Palette(fmt_dir / "speaker_colors.json")

    proc = None
    if not server_up(args.url) and not args.no_autostart:
        proc = start_server(args)
    if not wait_for_server(args.url, proc=proc):
        sys.exit(f"LLM server at {args.url} not reachable."
                 + (f" See {args.server_log}." if proc else ""))

    total = len(files)

    def process_chapter(i, f, prev_summary):
        """Interpret and/or colour one chapter; return its summary for the next."""
        chapter = f.read_text(encoding="utf-8")
        title = chapter.splitlines()[0].lstrip("# ").strip() if chapter else f.stem
        tag = f"[{i}/{total}]"

        # ---- interpretation
        out = out_dir / f"{f.stem}.md"
        if do_interp:
            if out.exists() and not args.overwrite:
                print(f"{tag} skip interpretation of {f.name} (already done)", flush=True)
                prev_summary = _extract_summary(out.read_text())
            else:
                user = ""
                if prev_summary and not args.no_context:
                    user += (f"For context, summary of the previous chapter:\n"
                             f"{prev_summary}\n\n---\n\n")
                user += f"CHAPTER TEXT:\n\n{chapter}"

                t0 = time.time()
                try:
                    result = chat(args.url, args.model, system, user,
                                  args.temperature, args.max_tokens, args.timeout)
                except requests.RequestException as e:
                    print(f"{tag} {title} FAILED: {e}", flush=True)
                    result = None
                if result is not None:
                    print(f"{tag} {title} done in {time.time() - t0:.0f}s", flush=True)
                    doc = f"# {title}\n\n{result}\n"
                    out.write_text(doc, encoding="utf-8")
                    prev_summary = _extract_summary(doc)

        # ---- dialogue colouring
        if do_color:
            fout = fmt_dir / f"{f.stem}.md"
            if fout.exists() and not args.overwrite:
                print(f"{tag} skip colouring of {f.name} (already done)", flush=True)
                return prev_summary
            t0 = time.time()
            try:
                quotes, speakers = attribute_speakers(chapter, args)
            except requests.RequestException as e:
                print(f"{tag} colouring {title} FAILED: {e}", flush=True)
                return prev_summary
            fout.write_text(render_colored(chapter, quotes, speakers, palette),
                            encoding="utf-8")
            palette.save()
            names = sorted({s for s in speakers.values() if s not in ("MC", "Unknown")})
            print(f"{tag} coloured {title}: {len(quotes)} lines, {len(names)} "
                  f"speakers, {time.time() - t0:.0f}s", flush=True)
        return prev_summary

    def run_chunk(start, stop):
        """Process files[start:stop] in order, chaining summaries."""
        prev_summary = None
        if start > 0:  # seed from the chapter before this chunk, if it's done
            before = out_dir / f"{files[start - 1].stem}.md"
            if before.exists():
                prev_summary = _extract_summary(before.read_text(encoding="utf-8"))
        for i in range(start, stop):
            prev_summary = process_chapter(i + 1, files[i], prev_summary)

    # Split into contiguous chunks, one per worker, so each worker keeps the
    # previous-chapter context while the server works on several at once.
    n = max(1, min(args.parallel, total))
    bounds = [round(k * total / n) for k in range(n + 1)]
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures = [pool.submit(run_chunk, bounds[k], bounds[k + 1]) for k in range(n)]
        for fut in futures:
            fut.result()  # re-raise any unexpected error from a worker
    print(f"Finished {total} chapter(s) in {time.time() - t_start:.0f}s "
          f"with {n} worker(s).", flush=True)

    # Build the combined file afterwards so it stays in chapter order.
    if do_interp and args.combined:
        with open(args.combined, "a", encoding="utf-8") as c:
            for f in files:
                out = out_dir / f"{f.stem}.md"
                if out.exists():
                    c.write(out.read_text(encoding="utf-8") + "\n---\n\n")

    if do_interp and args.digest:
        build_digest(files, out_dir, args)


# ---------------------------------------------------------------- multi-chapter digest

GROUP_DIGEST_PROMPT = """You are given per-chapter notes for a consecutive run of chapters \
of a translated Korean cultivation web novel ("A Regressor's Tale of Cultivation"). \
Merge them into one digest of this stretch of the story:

## Summary
One paragraph (5-8 sentences) on what happens across these chapters.

## Key Events
The most important plot events in chronological order, one bullet each, \
tagged with the chapter number, e.g. "- (Ch. 12) ...". Leave out minor details.

## Prominent Characters
The characters who matter most in this stretch: one bullet each with their \
name, who they are, and what they do or how they change here. Skip one-off extras.

Be concise. Output only these three sections."""

FINAL_DIGEST_PROMPT = """You are given digests of consecutive stretches of a translated \
Korean cultivation web novel ("A Regressor's Tale of Cultivation"), in story order. \
Combine them into a single overview of the whole range:

## Overall Summary
Two or three paragraphs covering the story arc across the whole range.

## Key Events
The most important events in chronological order, one bullet each, tagged with \
chapter numbers, e.g. "- (Ch. 40-42) ...". Keep only events that matter to the \
larger story.

## Prominent Characters
The most important characters across the whole range: one bullet each with their \
name, role, relationship to the main character, and how they develop. Merge \
mentions of the same character.

Be concise. Output only these three sections."""

DIGEST_SECTIONS = ("Summary", "Key Events", "Characters")


def _sections(md, names):
    """Return just the named '## ' sections of an interpretation."""
    keep = []
    for block in re.split(r"\n(?=##\s)", md):
        head = block.lstrip("# ").split("\n", 1)[0]
        if any(head.startswith(n) for n in names):
            keep.append(block.strip())
    return "\n\n".join(keep) or md.strip()


def build_digest(files, out_dir, args):
    """Write a digest of key events and prominent characters across all
    interpreted chapters: digest groups of chapters, then merge the groups."""
    notes = []  # (chapter number or None, title, trimmed notes)
    for f in files:
        out = out_dir / f"{f.stem}.md"
        if not out.exists():
            print(f"digest: no interpretation for {f.name}, leaving it out", flush=True)
            continue
        md = out.read_text(encoding="utf-8")
        title = md.splitlines()[0].lstrip("# ").strip() if md else f.stem
        m = re.search(r"chapter-(\d+)", f.name)
        notes.append((int(m.group(1)) if m else None, title,
                      _sections(md, DIGEST_SECTIONS)))
    if not notes:
        print("digest: nothing to digest", flush=True)
        return

    size = max(1, args.digest_group)
    groups = [notes[k:k + size] for k in range(0, len(notes), size)]

    def label(group):
        a, b = group[0][0], group[-1][0]
        if a is None or b is None:
            return f"{group[0][1]} – {group[-1][1]}"
        return f"Chapters {a}-{b}" if a != b else f"Chapter {a}"

    def digest_group(k):
        group = groups[k]
        user = "\n\n---\n\n".join(f"# {t}\n\n{body}" for _, t, body in group)
        t0 = time.time()
        text = chat(args.url, args.model, GROUP_DIGEST_PROMPT, user,
                    args.temperature, args.digest_max_tokens, args.timeout)
        print(f"digest: {label(group)} done in {time.time() - t0:.0f}s", flush=True)
        return text

    print(f"digest: {len(notes)} chapter(s) in {len(groups)} group(s) of up to {size}",
          flush=True)
    with ThreadPoolExecutor(max_workers=max(1, min(args.parallel, len(groups)))) as pool:
        group_texts = list(pool.map(digest_group, range(len(groups))))

    first, last = label(groups[0]), label(groups[-1])
    span = (f"Chapters {notes[0][0]}-{notes[-1][0]}"
            if notes[0][0] is not None and notes[-1][0] is not None
            else f"{first} – {last}")
    doc = [f"# Digest: {span}\n"]
    if len(groups) > 1:
        user = "\n\n---\n\n".join(f"# {label(g)}\n\n{t}" for g, t in zip(groups, group_texts))
        t0 = time.time()
        final = chat(args.url, args.model, FINAL_DIGEST_PROMPT, user,
                     args.temperature, args.digest_max_tokens * 2, args.timeout)
        print(f"digest: overall summary done in {time.time() - t0:.0f}s", flush=True)
        doc.append(final + "\n\n---\n\n# By section\n")
        for g, t in zip(groups, group_texts):
            doc.append(f"## {label(g)}\n\n" + re.sub(r"^## ", "### ", t, flags=re.M) + "\n")
    else:
        doc.append(group_texts[0] + "\n")
    Path(args.digest).write_text("\n".join(doc), encoding="utf-8")
    print(f"digest: written to {args.digest}", flush=True)


def _extract_summary(md):
    m = re.search(r"##\s*Summary\s*\n(.*?)(?=\n##\s|\Z)", md, flags=re.S)
    return (m.group(1) if m else md[:1500]).strip()


if __name__ == "__main__":
    main()
