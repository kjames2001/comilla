#!/usr/bin/env python3
"""Build a character-level Chinese LM corpus from a Wikipedia parquet shard.

    ./export-venv/bin/python export/build_lm.py zhwiki_shard2.parquet zh_corpus.txt

Extracts title+text, strips wiki markup, keeps lines with enough CJK content,
and character-segments CJK (ASCII words stay intact) so any n-gram tokenizer
sees characters as tokens.
"""
import re
import sys

import duckdb

CJK = re.compile(r"[\u4e00-\u9fff]")
ASCII_CH = re.compile(r"[A-Za-z]")


def clean(text: str) -> str:
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S)
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", text)  # [[a|b]] -> b
    text = re.sub(r"\{\{[^}]*\}\}", "", text, flags=re.S)
    text = re.sub(r"'+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def segment(line: str) -> str:
    seg = []
    for w in line.split(" "):
        if not w:
            continue
        if ASCII_CH.match(w[0]) and not CJK.search(w):
            seg.append(w)          # pure ASCII word: keep whole
        else:
            seg.extend(list(w))    # CJK (or mixed): character-split
    return " ".join(seg)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    con = duckdb.connect()
    n_out = n_chars = 0
    with open(dst, "w", encoding="utf-8") as out:
        cur = con.execute("SELECT title, text FROM read_parquet(?)", [src])
        while True:
            rows = cur.fetchmany(5000)
            if not rows:
                break
            for title, text in rows:
                if not text:
                    continue
                body = clean(text)
                cjk = sum(1 for c in body if CJK.match(c))
                if cjk < 20:
                    continue
                line = (title + " " if title else "") + body
                out.write(segment(line) + "\n")
                n_out += 1
                n_chars += cjk
    print(f"articles={n_out} cjk_chars={n_chars} -> {dst}")


if __name__ == "__main__":
    main()
