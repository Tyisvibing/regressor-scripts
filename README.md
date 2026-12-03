# regressor-scripts

Tools for reading *A Regressor's Tale of Cultivation* (a translated Korean web novel). They download chapters as Markdown, have a local LLM write a summary of each chapter, and keep an Obsidian vault of chapters tidy.

| Script | What it does |
| --- | --- |
| `novgo_scraper.py` | Downloads chapters from novgo.net into one `.md` file per chapter |
| `interpret_chapters.py` | Sends chapters to a local LLM and saves a summary/interpretation for each one, plus optional coloured dialogue and multi-chapter digests |
| `move_read.py` | Moves chapters you've already read into `read/`, based on the note open in Obsidian |

By default all three use `~/chapters/chapter/` as the chapter folder.

## Requirements

- Python 3
- `pip install requests beautifulsoup4`
- For `interpret_chapters.py`: [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`, or any other OpenAI-compatible endpoint (Ollama, LM Studio, ...)

## novgo_scraper.py

```sh
python novgo_scraper.py --list                 # show the chapter list
python novgo_scraper.py --start 50 --end 70    # chapters 50-70
python novgo_scraper.py --start 100            # 100 to the last chapter
python novgo_scraper.py https://novgo.net/some-other-novel.html -s 1 -e 5
```

Options: `-o/--output-dir`, `--single-file FILE` (puts every chapter in one file), `--overwrite`, `--delay SECONDS` (pause between requests, default 1.5).

## interpret_chapters.py

For each chapter, the script writes a Markdown note with **Summary**, **Key Events & Developments**, **Characters**, **Terms & Concepts** and **Interpretation** sections. The previous chapter's summary is passed along so the model has context from one chapter to the next.

If nothing is answering at `--url` (default `http://localhost:8080/v1`), the script starts `llama-server` itself with Qwen3-8B (Q4_K_M) and stops it again when finished.

```sh
# Interpret a folder of chapters
python interpret_chapters.py ~/chapters/chapter

# Download chapters 91-95, then interpret them
python interpret_chapters.py --chapter 91-95

# Also save a copy of each chapter with every speaker's dialogue in its own colour
python interpret_chapters.py ~/chapters/chapter --color-dialogue
python interpret_chapters.py ~/chapters/chapter --only-color

# Write one combined digest of chapters 1-164 (reuses existing interpretations)
python interpret_chapters.py ~/chapters/chapter/read -s 1 -e 164 --digest digest-1-164.md
```

Useful options:

- `-s/--start`, `-e/--end`: limit the run to a range of chapter numbers
- `-j/--parallel N`: how many chapters to process at once (default 6; should match the server's `-np` slot count)
- `--prompt-file FILE`: use your own instruction prompt instead of the built-in one
- `--url`, `--model`: point at Ollama (`:11434/v1`), LM Studio (`:1234/v1`), etc.
- `--no-autostart`, `--server-cmd`, `--ctx`, `--keep-server`: control the auto-started server
- `--overwrite`: redo chapters that already have output

Run `python interpret_chapters.py --help` for the full list.

Interpretations go to `~/chapters/chapter/interpretations/` and coloured chapters go to `~/chapters/chapter/coloured chapters/`.

## move_read.py

The chapter folder doubles as an Obsidian vault. This script reads `.obsidian/workspace.json` to find the chapter you have open, then moves every earlier chapter into `read/`.

```sh
python move_read.py        # uses the chapter open in Obsidian
python move_read.py 200    # moves chapters 1-199
```

## Note

Only the scripts are in this repo. The chapter text belongs to its author and translators and is not included.
