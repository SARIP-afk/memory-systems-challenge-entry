#!/usr/bin/env python3
"""Memory retrieval system for the memeval Memory Systems Challenge.

Reads one case from /input/<id>.in (or $MAKEFUN_INPUT_DIR, or argv[1]) and
writes the ranked evidence ids as a JSON array to /output/<id>.out (or
$MAKEFUN_OUTPUT_DIR, or argv[2]).

Method (pure stdlib, offline, deterministic):
  1. Eligibility filter implementing memeval/PMB's gold rule: the asking
     user's own events only; not superseded/archived, not resolved, not an
     open question, not pinned, not user:universal scope, and sharing a
     domain with the query scope (an event with no scope is in every scope).
  2. Hybrid lexical ranking over the eligible events: BM25 over the content
     plus BM25 over the alias field (canonical_name + aliases, weight 2),
     with light stemming, plus fuzzy trigram-Dice matching for typos and
     abbreviations (k8s, GHA, mongod, typsecript, moongoose, ...).
  3. Empty-result gate: return [] unless the best event shows a real signal
     (a full alias/canonical match, a strong fuzzy match, or at least two
     distinct query tokens matched). This is what separates evidence cases
     from the no-evidence cases, where the only matches are pinned,
     superseded, out-of-scope or open-question beliefs.
  4. A narrow "which city" rule: a city question answered only by an event
     that pairs a live-word (moved/lives/...) with a capitalised proper noun.

No network, no model calls, no randomness; the same input always yields
the same bytes.
"""

import json
import math
import os
import re
import sys
from collections import Counter

STOP = set(
    """a an the is are was were be been being am to of in on at for with by from as and or not no nor
    do does did done have has had having i you he she it we they me him her us them my your his its our
    their mine yours ours this that these those there here what which who whom whose how when where why
    can could should would will shall may might must ought need dare used use uses using get gets got
    make makes made take takes took tell told say says said ask asked know knows known think thinks
    thought feel feels felt see sees saw look looks looked come comes came go goes went gone give gives
    gave keep keeps kept let lets put puts set sets turn turns turned run runs ran any some all each
    every both either neither one two first second new old good bad great much many more most less least
    very really just only even still also too either so such than then now today about into over under
    out up down off per via re vs etc eg ie""".split()
)

LIVE_WORDS = {"live", "lives", "living", "moved", "resides", "based", "reside", "relocated"}


def stem(w):
    if len(w) > 6 and w.endswith("ences"):
        w = w[:-5]
    elif len(w) > 5 and w.endswith("ence"):
        w = w[:-4]
    if len(w) > 5 and w.endswith("ing"):
        w = w[:-3]
    elif len(w) > 4 and w.endswith("ed"):
        w = w[:-2]
    elif len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 3 and w.endswith("es"):
        w = w[:-2]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    if len(w) > 4 and w.endswith("e"):
        w = w[:-1]
    return w


def toks(s):
    return [stem(t) for t in re.findall(r"[a-z0-9]+", (s or "").lower()) if t not in STOP]


def trigrams(w):
    w = "#" + w + "#"
    return {w[i:i + 3] for i in range(len(w) - 2)}


def dice(a, b):
    if not a or not b:
        return 0.0
    return 2.0 * len(a & b) / (len(a) + len(b))


def alias_field(ev):
    a = ev.get("attributes") or {}
    parts = []
    if a.get("canonical_name"):
        parts.append(str(a["canonical_name"]).replace("_", " "))
    for al in a.get("aliases") or []:
        parts.append(str(al))
    return " ".join(parts)


def _scope_list(v):
    """A scope is a list, but tolerate a bare string: a string is iterable,
    so iterating it would compare single characters against the query's
    domains and wrongly exclude (or include) the event."""
    if isinstance(v, str):
        return [v]
    return list(v or [])


def eligible(ev, req):
    """PMB relevantBeliefs eligibility (RULES.txt 'Which events are evidence')."""
    if ev.get("owner") != req.get("user"):
        return False
    a = ev.get("attributes") or {}
    if a.get("superseded_by"):
        return False
    es = str(a.get("epistemic_status") or "active").lower()
    if es in ("superseded", "archived", "deleted"):
        return False
    if a.get("resolved_at"):
        return False
    t = str(a.get("type") or "").lower()
    if t in ("question", "open_question", "open question"):
        return False
    if a.get("pinned"):
        return False
    sc = _scope_list(a.get("scope"))
    if "user:universal" in sc:
        return False
    qs = _scope_list(req.get("scope"))
    if qs and sc:
        qd = {s.split(":", 1)[1] if ":" in s else s for s in qs}
        ed = {s.split(":", 1)[1] if ":" in s else s for s in sc}
        if not (qd & ed):
            return False
    return True


def bm25(docs, qtok):
    n = len(docs)
    df = Counter()
    for d in docs:
        for t in set(d):
            df[t] += 1
    avgdl = sum(len(d) for d in docs) / max(n, 1)
    idf = {t: math.log(1.0 + (n - df[t] + 0.5) / (df[t] + 0.5)) for t in df}
    k1, b = 1.5, 0.75
    out = []
    for d in docs:
        tf = Counter(d)
        s = 0.0
        dl = len(d)
        for t in qtok:
            if t in tf:
                s += idf.get(t, 0.0) * (tf[t] * (k1 + 1.0)) / (tf[t] + k1 * (1.0 - b + b * dl / avgdl))
        out.append(s)
    return out, idf


def score_events(elig, qtok):
    """Per eligible event: score plus gate signals. Deterministic."""
    cdocs = [toks(e.get("content") or "") for e in elig]
    adocs = [toks(alias_field(e)) for e in elig]
    cs, idf = bm25(cdocs, qtok)
    a_s, _ = bm25(adocs, qtok)
    out = []
    for i, ev in enumerate(elig):
        s = cs[i] + 2.0 * a_s[i]
        etoks = set(cdocs[i]) | set(adocs[i])
        # Sorted iteration: set order varies with hash seed, so never let a
        # tie between fuzzy candidates depend on it.
        etri = sorted(etoks)
        tri = {t: trigrams(t) for t in etri}
        a = ev.get("attributes") or {}
        canon_toks = set(toks(str(a.get("canonical_name") or "").replace("_", " ")))
        atoks = set(adocs[i]) | canon_toks
        qset = set(qtok)
        alias_hit = bool(qset & canon_toks)
        if not alias_hit:
            for al in a.get("aliases") or []:
                at = toks(str(al))
                if at and set(at) <= qset:
                    alias_hit = True
                    break
        n_match = 0
        best_fz = 0.0
        for qt in qtok:
            if qt in etoks:
                n_match += 1
                continue
            qtri = trigrams(qt)
            best, bt = 0.0, None
            for et in etri:
                dd = dice(qtri, tri[et])
                if dd > best:
                    best, bt = dd, et
            if best >= 0.55:
                s += best * idf.get(bt, 1.0) * 0.8
                n_match += 1
                if best > best_fz:
                    best_fz = best
                if bt in atoks:
                    alias_hit = True
        out.append({"score": s, "alias": alias_hit, "best_fz": best_fz, "n_match": n_match})
    return out


def city_answer(query, elig):
    """'Which city ... live ...?' answered by a live-word + proper noun event."""
    if "city" not in (query or "").lower():
        return None
    for ev in elig:
        words = [w.strip(".,!?") for w in (ev.get("content") or "").split()]
        low = [w.lower() for w in words]
        if not (set(low) & LIVE_WORDS):
            continue
        for w in words[1:]:
            if w[:1].isupper() and w.isalpha():
                return ev["id"]
    return None


def retrieve(case):
    events = case.get("events") or []
    req = case.get("request") or {}
    query = (req.get("query") or "").strip()
    top_k = (req.get("budget") or {}).get("top_k") or 10
    elig = [e for e in events if eligible(e, req)]
    if not query or not elig:
        return []
    qtok = toks(query)
    if not qtok:
        return []
    info = score_events(elig, qtok)
    order = sorted(range(len(elig)), key=lambda i: (-info[i]["score"], elig[i].get("sequence", i)))
    if order and info[order[0]]["score"] > 0:
        top = info[order[0]]
        if top["alias"] or top["best_fz"] >= 0.65 or top["n_match"] >= 2:
            return [elig[i]["id"] for i in order if info[i]["score"] > 0][:top_k]
    city = city_answer(query, elig)
    return [city] if city else []


def main(argv):
    in_path = None
    out_path = None
    if len(argv) >= 2 and os.path.isfile(argv[1]):
        in_path = argv[1]
    if len(argv) >= 3 and argv[2].endswith(".out"):
        out_path = argv[2]
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if in_path is None:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not names:
            raise SystemExit("no .in file in input dir")
        in_path = os.path.join(in_dir, names[0])
    case_id = os.path.basename(in_path)[:-3]  # strip ".in"
    if out_path is None:
        out_path = os.path.join(out_dir, case_id + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        case = json.load(fh)
    answer = retrieve(case)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(answer, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
