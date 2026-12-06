"""Faithful port of pocket_tts/models/text_chunking.py, used as the chunker oracle.

The reference is the Python package (kyutai-labs/pocket-tts). Its tokenizer is
SentencePiece; this file embeds a minimal SentencePiece ModelProto reader so the
oracle runs without the `sentencepiece` package.

Usage:
    python scripts/verify/chunker_ref.py <bundle_dir> <text> [--max-tokens N]
    python scripts/verify/chunker_ref.py <bundle_dir> --json  # corpus -> chunker_golden.json
"""

import json
import re
import sys

import numpy as np

SPACE = "\u2581"

TERMINAL_PUNCTUATION = ".!?\u2026"
WEAK_PUNCTUATION = ",;:-\u2013\u2014"
CLOSERS = "\"'\u201d\u2019)]\u00bb"
OPENERS = "\"'\u201c\u2018([\u00ab"
CLOSERS_OR_PARTIAL = CLOSERS + "\ufffd"
TITLES = {"Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Rev.", "vs.", "e.g.", "i.e."}
MAX_CLOSER_TOKENS = 8


def parse_sentencepiece(path):
    b = open(path, "rb").read()

    def varint(p):
        r = 0
        s = 0
        while True:
            c = b[p]
            p += 1
            r |= (c & 0x7F) << s
            s += 7
            if not c & 0x80:
                return r, p

    pieces = []
    p = 0
    while p < len(b):
        tag, p = varint(p)
        field, wire = tag >> 3, tag & 7
        if wire == 2:
            ln, p = varint(p)
            end = p + ln
            if field == 1:
                text, score = "", 0.0
                j = p
                while j < end:
                    pt, j = varint(j)
                    pf, pw = pt >> 3, pt & 7
                    if pw == 2:
                        pl, j = varint(j)
                        if pf == 1:
                            text = b[j : j + pl].decode("utf-8", "replace")
                        j += pl
                    elif pw == 5:
                        if pf == 2:
                            score = float(np.frombuffer(b[j : j + 4], dtype="<f4")[0])
                        j += 4
                    elif pw == 1:
                        j += 8
                    elif pw == 0:
                        _, j = varint(j)
                pieces.append((text, score))
            p = end
        elif wire == 0:
            _, p = varint(p)
        elif wire == 5:
            p += 4
        elif wire == 1:
            p += 8
    return pieces


class Tok:
    def __init__(self, path):
        self.pieces = parse_sentencepiece(path)
        self.id = {t: i for i, (t, _) in enumerate(self.pieces)}
        self.score = [s for _, s in self.pieces]
        self.byte_id = {}
        for i, (t, _) in enumerate(self.pieces):
            if len(t) == 6 and t.startswith("<0x") and t.endswith(">"):
                self.byte_id[int(t[3:5], 16)] = i
        self.min_score = min(self.score)
        self.max_chars = max(len(t) for t, _ in self.pieces)

    def encode(self, text):
        chars = list(SPACE + text.replace(" ", SPACE))
        n = len(chars)
        best = [-1e18] * (n + 1)
        back = [(-1, 0)] * (n + 1)
        best[0] = 0.0
        unk = self.min_score - 10.0
        for i in range(n):
            if best[i] == -1e18:
                continue
            buf = ""
            for ln in range(1, min(self.max_chars, n - i) + 1):
                buf += chars[i + ln - 1]
                pid = self.id.get(buf)
                if pid is not None:
                    s = best[i] + self.score[pid]
                    if s > best[i + ln]:
                        best[i + ln] = s
                        back[i + ln] = (pid, i)
            s = best[i] + unk
            if s > best[i + 1]:
                best[i + 1] = s
                back[i + 1] = (-1, i)
        ids = []
        pos = n
        segs = []
        while pos > 0:
            pid, st = back[pos]
            segs.append((pid, st, pos))
            pos = st
        for pid, st, en in reversed(segs):
            if pid >= 0:
                ids.append(pid)
            else:
                for byte in "".join(chars[st:en]).encode():
                    ids.append(self.byte_id[byte])
        return ids

    def decode(self, ids):
        out = []
        for i in ids:
            t = self.pieces[i][0]
            if len(t) == 6 and t.startswith("<0x") and t.endswith(">"):
                out.append(bytes([int(t[3:5], 16)]))
            else:
                out.append(t.encode())
        s = b"".join(out).decode("utf-8", "replace").replace(SPACE, " ")
        return s[1:] if s.startswith(" ") else s


def apply_replace(text, replace_characters):
    table = {ord(k): v for k, v in (replace_characters or {}).items()}
    return " ".join(text.translate(table).split())


def ensure_terminal_punctuation(text):
    core = text.rstrip(CLOSERS + " ")
    closers = text[len(core) :].strip()
    if not core or core[-1] in TERMINAL_PUNCTUATION:
        return text
    if core[-1] in WEAK_PUNCTUATION:
        return core.rstrip(WEAK_PUNCTUATION + " ") + "." + closers
    return text + "."


def collapse_punct_comma(text):
    out = []
    i = 0
    while i < len(text):
        c = text[i]
        out.append(c)
        i += 1
        if c in ".!?\u2026":
            j = i
            while j < len(text) and text[j] in " \t":
                j += 1
            if j < len(text) and text[j] in ",;:":
                i = j + 1
                if i < len(text) and text[i] == " ":
                    i += 1
    return "".join(out)


def prepare_text_prompt(
    text,
    pad_with_spaces_for_short_inputs=False,
    remove_semicolons=False,
    append_terminal_punctuation=True,
    capitalize_first_letter=True,
    replace_characters=None,
):
    text = text.strip()
    if replace_characters:
        text = apply_replace(text, replace_characters)
    text = collapse_punct_comma(text)
    if text == "":
        raise ValueError("Text prompt cannot be empty")
    text = text.replace("\n", " ").replace("\r", " ").replace("  ", " ")
    if remove_semicolons:
        text = text.replace(";", ",")
    words = len(text.split())
    frames_after_eos_guess = 3 if words <= 4 else 1
    if capitalize_first_letter:
        start = len(text) - len(text.lstrip(OPENERS))
        if start < len(text) and not text[start].isupper():
            text = text[:start] + text[start].upper() + text[start + 1 :]
    if append_terminal_punctuation:
        text = ensure_terminal_punctuation(text)
    if pad_with_spaces_for_short_inputs and len(text.split()) < 5:
        text = " " * 8 + text
    return text, frames_after_eos_guess


def is_inner_punctuation(tokens, idx, tok):
    after = tok.decode(tokens[idx - 1 : idx + 1])
    if len(after) >= 2 and after[1].isalnum():
        return True
    window_start = max(0, idx - 6)
    words = tok.decode(tokens[window_start:idx]).split()
    return bool(words) and words[-1] in TITLES and (len(words) > 1 or window_start == 0)


def skip_closers(tokens, idx, tok):
    punctuation = tok.decode(tokens[idx - 1 : idx])
    start = idx
    stop = min(len(tokens), idx + MAX_CLOSER_TOKENS)
    for end in range(idx + 1, stop + 1):
        window = tok.decode(tokens[idx - 1 : end])
        after = window[len(punctuation) :]
        if not after or any(c not in CLOSERS_OR_PARTIAL for c in after):
            break
        if "\ufffd" not in after:
            start = end
    return start


def find_boundary_indices(tokens, boundary_tokens, tok=None, skip_inner_punctuation=False):
    bset = set(boundary_tokens)
    indices = [0]
    prev_boundary = False
    for idx, token in enumerate(tokens):
        if token in bset:
            prev_boundary = True
        else:
            if prev_boundary:
                if skip_inner_punctuation and tok is not None and is_inner_punctuation(tokens, idx, tok):
                    prev_boundary = False
                    continue
                start = idx if tok is None else skip_closers(tokens, idx, tok)
                if start < len(tokens):
                    indices.append(start)
                prev_boundary = False
    indices.append(len(tokens))
    return indices


def segments_from_boundaries(tokens, boundary_indices, tok):
    out = []
    for i in range(len(boundary_indices) - 1):
        s = boundary_indices[i]
        e = boundary_indices[i + 1]
        out.append((e - s, tok.decode(tokens[s:e])))
    return out


_ENDS_WITH_DECIMAL_NUMBER = re.compile(r"\d[.,]\d+\W*$")


def ends_with_decimal_number(text):
    return bool(_ENDS_WITH_DECIMAL_NUMBER.search(text))


def split_into_best_sentences(
    tok,
    text_to_generate,
    max_tokens,
    pad_with_spaces_for_short_inputs=False,
    remove_semicolons=False,
    append_terminal_punctuation=True,
    capitalize_first_letter=True,
    replace_characters=None,
):
    text, _ = prepare_text_prompt(
        text_to_generate,
        pad_with_spaces_for_short_inputs,
        remove_semicolons,
        append_terminal_punctuation,
        capitalize_first_letter,
        replace_characters,
    )
    text = text.strip()
    tokens = tok.encode(text)
    end_of_sentence_tokens = tok.encode(".!...?")[1:]
    bounds = find_boundary_indices(tokens, end_of_sentence_tokens, tok, skip_inner_punctuation=True)
    nb_and_text = segments_from_boundaries(tokens, bounds, tok)

    fallback_tokens = tok.encode(",;:")[1:]
    refined = []
    for nb, seg in nb_and_text:
        if nb <= max_tokens:
            refined.append((nb, seg))
        else:
            sub = tok.encode(seg.strip())
            sub_bounds = find_boundary_indices(sub, fallback_tokens, tok, skip_inner_punctuation=True)
            sub_segs = segments_from_boundaries(sub, sub_bounds, tok)
            if len(sub_segs) > 1:
                refined.extend(sub_segs)
            else:
                refined.append((nb, seg))

    glued = []
    for nb, seg in refined:
        if glued and ends_with_decimal_number(glued[-1][1]):
            pnb, ptxt = glued[-1]
            glued[-1] = (pnb + nb, ptxt.rstrip() + " " + seg.strip())
        else:
            glued.append((nb, seg))
    refined = glued

    chunks = []
    cur = ""
    cur_n = 0
    for nb, sentence in refined:
        if cur == "":
            cur = sentence
            cur_n = nb
            continue
        if cur_n + nb > max_tokens:
            chunks.append(cur.strip())
            cur = sentence
            cur_n = nb
        else:
            cur += " " + sentence
            cur_n += nb
    if cur != "":
        chunks.append(cur.strip())
    return chunks


CORPUS = [
    "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. "
    "How vexingly quick daft zebras jump. Sphinx of black quartz, judge my vow.",
    "Hello world.",
    "hello world",
    "The quick brown fox jumps over the lazy dog.",
    "A line without any final punctuation",
    "Dr. Miller went to Washington. He arrived at 3.14 p.m. and paid $822.95, then left.",
    "This is a very long sentence that goes on and on and on, with many commas, several clauses, "
    "and enough words that it must be sub-split on punctuation because it exceeds the fifty token "
    "limit by a wide margin, which forces the fallback path in the reference chunker.",
    "\"Stop.\" she said. (quietly.) Then silence.",
    "Wait... what? Really!  Yes.",
    "He said \u201chi\u201d and left \u2014 without a word.",
]


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    bundle = sys.argv[1]
    meta = json.load(open(f"{bundle}/bundle.json"))
    tok = Tok(f"{bundle}/{meta.get('tokenizer_file', 'tokenizer.model')}")
    max_tokens = int(meta.get("max_token_per_chunk", 50))
    opts = dict(
        pad_with_spaces_for_short_inputs=meta.get("pad_with_spaces_for_short_inputs", False),
        remove_semicolons=meta.get("remove_semicolons", False),
        replace_characters=meta.get("replace_characters"),
    )

    if sys.argv[2] == "--json":
        out = []
        for text in CORPUS:
            chunks = split_into_best_sentences(tok, text, max_tokens, **opts)
            out.append(
                {
                    "text": text,
                    "chunks": [{"text": c, "tokens": len(tok.encode(c))} for c in chunks],
                    "prepared": prepare_text_prompt(text, **opts)[0],
                }
            )
        path = "pocket_golden/chunker.json"
        json.dump(out, open(path, "w"), indent=1)
        print(f"wrote {path} ({len(out)} cases)")
        for c in out:
            print(f"  {len(c['chunks'])} chunk(s) <- {c['text'][:50]!r}")
        return

    text = sys.argv[2]
    for i, c in enumerate(split_into_best_sentences(tok, text, max_tokens, **opts)):
        print(f"chunk {i}: {len(tok.encode(c))} tokens :: {c!r}")


if __name__ == "__main__":
    main()