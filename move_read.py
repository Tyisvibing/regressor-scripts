#!/usr/bin/env python3
"""Move every chapter before the one you're currently reading into chapter/read/.

The current chapter is the note last opened in Obsidian (the chapter/ folder is
an Obsidian vault; Obsidian records open notes in .obsidian/workspace.json).

Usage:
    move_read.py        # current = chapter last opened in Obsidian
    move_read.py 200    # treat chapter 200 as current; moves 1-199
"""
import json
import re
import shutil
import sys
from pathlib import Path

CHAPTER_DIR = Path.home() / "chapters" / "chapter"
READ_DIR = CHAPTER_DIR / "read"
WORKSPACE = CHAPTER_DIR / ".obsidian" / "workspace.json"
PATTERN = re.compile(r"^chapter-(\d+)(?:-.*)?\.md$")


def chapter_num(path):
    """Chapter number for a top-level chapter file path, else None."""
    if not path or "/" in path:  # skip read/, interpretations/, etc.
        return None
    m = PATTERN.match(path)
    return int(m.group(1)) if m else None


def find_leaf(node, leaf_id):
    if isinstance(node, dict):
        if node.get("id") == leaf_id:
            return node
        node = list(node.values())
    if isinstance(node, list):
        for child in node:
            found = find_leaf(child, leaf_id)
            if found:
                return found
    return None


def last_opened_chapter():
    """Chapter open in Obsidian's active tab, else the most recent one in its history."""
    ws = json.loads(WORKSPACE.read_text())

    active = find_leaf(ws.get("main", {}), ws.get("active"))
    if active:
        num = chapter_num(active.get("state", {}).get("state", {}).get("file"))
        if num is not None:
            return num

    for path in ws.get("lastOpenFiles", []):  # newest first
        num = chapter_num(path)
        if num is not None:
            return num
    return None


def main():
    if len(sys.argv) > 1:
        current = int(sys.argv[1])
    else:
        current = last_opened_chapter()
        if current is None:
            sys.exit("Couldn't find a chapter open in Obsidian; pass a chapter number.")
        print(f"Last opened chapter in Obsidian: {current}")

    READ_DIR.mkdir(exist_ok=True)
    moved = 0
    for f in sorted(CHAPTER_DIR.iterdir()):
        num = chapter_num(f.name)
        if f.is_file() and num is not None and num < current:
            dest = READ_DIR / f.name
            if dest.exists():
                print(f"skip (already in read): {f.name}")
                continue
            shutil.move(str(f), dest)
            moved += 1

    print(f"Moved {moved} chapter(s) before chapter {current} into {READ_DIR}")


if __name__ == "__main__":
    main()
