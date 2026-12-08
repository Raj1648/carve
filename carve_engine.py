# CARVE - Contradiction-Aware Knowledge Verification Engine
# See README.md for setup and usage.

import os
import re
import json
import math
import hashlib
import datetime
import threading
import logging
from collections import Counter
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field, asdict

import numpy as np

# Windows: torch + faiss each ship an OpenMP runtime; without this the process can abort with
# "OMP: Error #15". Also silence the harmless Hugging Face symlink warning on Windows.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("carve")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
INDEX_DIR = DATA_DIR / "index"
CACHE_DIR = DATA_DIR / "cache"
for d in (DATA_DIR, UPLOADS_DIR, INDEX_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because been before being below between both but by can't cannot could couldn't did didn't does doesn't doing don't down during each few for from further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most mustn't my myself no nor not of off on once only or other ought our ours ourselves out over own same shan't she she'd she'll she's should shouldn't so some such than that that's the their theirs them themselves then there there's these they they'd they'll they're they've this those through to too under until up very was wasn't we we'd we'll we're we've weren't what what's when when's where where's which while who who's whom why why's with won't would wouldn't you you'd you'll you're you've your yours yourself yourselves
""".split())

# ---------- Device ----------
def get_device(preference: str = "auto") -> str:
    try:
        import torch
        if preference == "cpu":
            return "cpu"
        if preference == "cuda":
            if torch.cuda.is_available():
                return "cuda"
            return "cpu"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"

# ---------- Models (lazy, cached) ----------
_model_lock = threading.Lock()
_embed_model = None
_rerank_model = None
_nli_model = None
_nli_tokenizer = None
_nli_labels = None
_spacy_nlp = None

def get_embed_model(device="cpu"):
    global _embed_model
    with _model_lock:
        if _embed_model is None:
            from sentence_transformers import SentenceTransformer
            _embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)
        return _embed_model

def get_rerank_model(device="cpu"):
    global _rerank_model
    with _model_lock:
        if _rerank_model is None:
            from sentence_transformers import CrossEncoder
            _rerank_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device=device)
        return _rerank_model

def get_nli(device="cpu"):
    global _nli_model, _nli_tokenizer, _nli_labels
    with _model_lock:
        if _nli_model is None:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            name = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
            _nli_tokenizer = AutoTokenizer.from_pretrained(name)
            _nli_model = AutoModelForSequenceClassification.from_pretrained(name)
            _nli_model.to(device)
            _nli_model.eval()
            _nli_labels = _nli_model.config.id2label
        return _nli_model, _nli_tokenizer, _nli_labels

_NUM_WORDS = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
              "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
              "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
              "hundred", "thousand", "million", "billion"}
_MINI_TOKEN_RE = re.compile(r"\w+(?:[.,]\w+)*|[^\w\s]")


class _MiniTok:
    __slots__ = ("text", "i", "dep_", "pos_", "lemma_", "like_num", "ent_type_")

    def __init__(self, text, i):
        self.text, self.i = text, i
        self.dep_ = self.pos_ = self.ent_type_ = ""
        self.lemma_ = text.lower()
        core = text.replace(",", "").replace(".", "")
        self.like_num = (core.isdigit() and any(c.isdigit() for c in text)) or text.lower() in _NUM_WORDS


class _MiniDoc(list):
    """Token list with the tiny part of the spaCy Doc API that this module uses."""
    ents = ()

    def has_annotation(self, name):
        return False


class _MiniNLP:
    """Dependency-free stand-in used when spaCy is not installed (no tagger/parser/NER)."""
    pipe_names: List[str] = []

    def __call__(self, text):
        return _MiniDoc(_MiniTok(m.group(0), i) for i, m in enumerate(_MINI_TOKEN_RE.finditer(text or "")))


def get_spacy():
    """spaCy is optional: full model -> blank pipeline -> built-in minimal tokenizer."""
    global _spacy_nlp
    with _model_lock:
        if _spacy_nlp is None:
            try:
                import spacy
            except Exception as e:
                logger.warning(f"spaCy unavailable ({e}); using built-in heuristic pipeline.")
                _spacy_nlp = _MiniNLP()
                return _spacy_nlp
            try:
                _spacy_nlp = spacy.load("en_core_web_sm")
            except Exception:
                # fallback: blank pipeline with sentencizer
                _spacy_nlp = spacy.blank("en")
                _spacy_nlp.add_pipe("sentencizer")
        return _spacy_nlp

def release_models():
    global _embed_model, _rerank_model, _nli_model, _nli_tokenizer, _nli_labels
    _embed_model = None
    _rerank_model = None
    _nli_model = None
    _nli_tokenizer = None
    _nli_labels = None
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

# ---------- Data classes ----------
@dataclass
class Passage:
    id: str
    text: str
    doc_name: str
    page: Optional[int] = None
    section: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Claim:
    id: str
    text: str
    subject: str = ""
    predicate: str = ""
    obj: str = ""
    entities: List[str] = field(default_factory=list)
    numbers: List[str] = field(default_factory=list)
    dates: List[str] = field(default_factory=list)
    negated: bool = False
    modality: str = ""
    source_ref: str = ""
    doc_name: str = ""

@dataclass
class Evidence:
    id: str
    text: str
    source: str
    url: Optional[str] = None
    date: Optional[str] = None
    score: float = 0.0
    credibility: float = 0.5

# ---------- Ingestion ----------
def extract_text(file_path: str) -> Tuple[str, Dict[str, Any]]:
    p = Path(file_path)
    ext = p.suffix.lower()
    meta = {"name": p.name, "pages": []}
    text = ""
    if ext == ".pdf":
        pages = []
        try:
            import fitz  # PyMuPDF
        except ImportError:
            fitz = None
        if fitz is not None:
            with fitz.open(file_path) as doc:      # closed on exit: Windows keeps open files locked
                for i, page in enumerate(doc, start=1):
                    pages.append((i, page.get_text()))
        else:
            try:
                from pypdf import PdfReader
            except ImportError:
                raise RuntimeError("PDF support needs PyMuPDF (pip install pymupdf) or pypdf (pip install pypdf).")
            reader = PdfReader(file_path)
            for i, page in enumerate(reader.pages, start=1):
                pages.append((i, page.extract_text() or ""))
        for i, t in pages:
            text += f"\n[PAGE {i}]\n" + t
        meta["pages"] = [i for i, t in pages]
        meta["num_pages"] = len(pages)
        # detect scanned
        total = sum(len(t.strip()) for _, t in pages)
        if total < 50:
            meta["scanned"] = True
            meta["warning"] = "PDF appears scanned or has little text; OCR required."
    elif ext == ".docx":
        from docx import Document
        doc = Document(file_path)
        paras = [p.text for p in doc.paragraphs]
        text = "\n".join(paras)
        # tables
        for t in doc.tables:
            for row in t.rows:
                text += "\n" + " | ".join(c.text for c in row.cells)
    elif ext in (".txt", ".md"):
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    text = clean_text(text)
    return text, meta

def clean_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

# ---------- Sentence splitting / chunking ----------
_PAGE_RE = re.compile(r"\[PAGE (\d+)\]")
_ABBREV = {
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs", "inc", "ltd", "co", "corp",
    "mt", "gen", "col", "lt", "capt", "rev", "hon", "fig", "eq", "approx", "dept", "est",
    "cf", "al", "ph", "sen", "rep", "gov", "pres", "mx",
}
_TERMINAL_RE = re.compile(r"([.!?]+[\"'\u201d\u2019)\]]*)(\s+)")


def _norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "").lower()).strip()


def _is_abbrev(token: str) -> bool:
    core = token.rstrip(".!?\"'\u201d\u2019)]").lstrip("\"'\u201c\u2018([")
    if core.lower() in _ABBREV:
        return True
    if len(core) == 1 and core.isalpha() and core.isupper():  # initials: "J. Smith"
        return True
    return bool(re.fullmatch(r"(?:[a-z]\.)+[a-z]", core))  # e.g., i.e., a.m.


def _split_block(block: str) -> List[str]:
    out, start = [], 0
    for m in _TERMINAL_RE.finditer(block):
        nxt = block[m.end():m.end() + 1]
        if not nxt or not (nxt.isupper() or nxt.isdigit() or nxt in "\"'\u201c\u2018(["):
            continue
        term = m.group(1)
        single_dot = term[0] == "." and term.count(".") == 1 and not any(c in term for c in "!?")
        words = block[start:m.end(1)].split()
        if single_dot and words and _is_abbrev(words[-1]):
            continue
        out.append(block[start:m.end(1)].strip())
        start = m.end()
    out.append(block[start:].strip())
    return [s for s in out if s]


def _regex_sentences(text: str) -> List[str]:
    """Parser-free sentence splitter: abbreviation-aware (Dr., Mr., Inc., initials)
    and line-aware (headings / list lines don't glue onto the next sentence)."""
    lines = [l.strip() for l in text.replace("\r", "\n").split("\n")]
    blocks, cur, prev = [], "", ""
    for ln in lines:
        if not ln:
            if cur:
                blocks.append(cur)
            cur, prev = "", ""
            continue
        if cur:
            brk = prev[-1:] in ".!?:;" or (len(prev) <= 40 and not prev.endswith(",") and ln[:1].isupper())
            if brk:
                blocks.append(cur)
                cur = ln
            else:
                cur += " " + ln
        else:
            cur = ln
        prev = ln
    if cur:
        blocks.append(cur)
    out = []
    for b in blocks:
        out.extend(_split_block(b))
    return out


def _sentences(text: str) -> List[str]:
    """Sentence list that does not depend on spaCy's parser (works with spacy.blank)."""
    return _regex_sentences(_PAGE_RE.sub("\n\n", text or ""))


def chunk_text(text: str, chunk_size=120, overlap=60, doc_name="", meta=None) -> List[Passage]:
    """Sentence-aware chunking with sentence-level overlap.

    chunk_size / overlap are in characters. The last sentences of each chunk (up to
    `overlap` characters, same page only) are repeated at the start of the next chunk.
    Page numbers come from [PAGE n] markers; section comes from meta.
    """
    meta = meta or {}
    chunk_size = max(1, int(chunk_size))
    overlap = max(0, int(overlap))
    segs = _PAGE_RE.split(text or "")
    pieces = [(None, segs[0])]
    for k in range(1, len(segs), 2):
        pieces.append((int(segs[k]), segs[k + 1] if k + 1 < len(segs) else ""))
    sents = [(s, pg) for pg, seg in pieces for s in _sentences(seg)]

    passages: List[Passage] = []
    seen = set()
    state = {"idx": 0, "buf": []}  # buf items: (sentence, page, is_new)

    def jlen(buf):
        return len(" ".join(b[0] for b in buf))

    def flush():
        buf = state["buf"]
        if not any(b[2] for b in buf):          # only carried overlap -> never emit
            state["buf"] = []
            return
        txt = " ".join(b[0] for b in buf).strip()
        key = _norm_text(txt)
        if key not in seen:                      # skip duplicate-only chunks
            seen.add(key)
            passages.append(Passage(id=f"{doc_name}_{state['idx']}", text=txt, doc_name=doc_name,
                                    page=buf[0][1], section=meta.get("section"),
                                    metadata={"chunk_index": state["idx"]}))
            state["idx"] += 1
        carry, total = [], 0
        if overlap > 0:
            for b in reversed(buf):
                add = len(b[0]) + (1 if carry else 0)
                if total + add > overlap:
                    break
                carry.insert(0, (b[0], b[1], False))
                total += add
        state["buf"] = carry

    for s, pg in sents:
        buf = state["buf"]
        if buf and jlen(buf) + 1 + len(s) > chunk_size:
            flush()
            buf = [b for b in state["buf"] if b[1] == pg]    # overlap never crosses a page
            while buf and jlen(buf) + 1 + len(s) > chunk_size:
                buf.pop(0)
            state["buf"] = buf
        state["buf"].append((s, pg, True))
    flush()
    if not passages and (text or "").strip():
        clean = _PAGE_RE.sub("", text).strip()
        if clean:
            passages.append(Passage(id=f"{doc_name}_0", text=clean, doc_name=doc_name,
                                    section=meta.get("section"), metadata={"chunk_index": 0}))
    return passages


BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

def embed_texts(texts: List[str], device="cpu", batch_size=32, is_query=False) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    m = get_embed_model(device)
    if is_query:
        texts = [BGE_QUERY_PREFIX + t for t in texts]
    arr = m.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(arr, dtype=np.float32)

def extract_url(url: str) -> str:
    import requests
    from bs4 import BeautifulSoup
    try:
        r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        return clean_text(soup.get_text("\n"))
    except Exception as e:
        raise RuntimeError(f"URL fetch failed: {e}")

# ---------- Claim extraction ----------
# Everything here works with spacy.blank("en") (no parser / tagger / NER). When a full
# model is loaded, its dependency parse / POS / NER are used where available.
_MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
          r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")
_YEAR_UNITS = (r"(?!\s*(?:%|percent|crore|lakh|million|billion|thousand|people|employees|units|users|"
               r"workers|staff|engineers|hours|dollars|rupees|km|kg))")
_DATE_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MONTH + r"\b(?:,?\s+\d{4}\b)?"
    r"|\b" + _MONTH + r"\b(?:\s+\d{1,2}(?:st|nd|rd|th)?\b)?(?:,?\s+\d{4}\b)?"
    r"|\bQ[1-4]\s*(?:FY\s*)?\d{4}\b"
    r"|\bFY\s?\d{2,4}\b"
    r"|(?<![\d$\u20b9\u20ac\u00a3.,])\b(?:19|20)\d{2}s?\b(?![,.]?\d)" + _YEAR_UNITS +
    r"|\b(?:last|next|this|previous)\s+(?:year|month|week|quarter|decade)\b")
_AMBIGUOUS_BARE_MONTHS = {"may", "march", "mar"}


def _extract_dates(text: str) -> List[str]:
    out = []
    for m in _DATE_RE.finditer(text or ""):
        d = m.group(0).strip()
        if d and d.lower() not in _AMBIGUOUS_BARE_MONTHS:
            out.append(d)
    return list(dict.fromkeys(out))


_NEG_RE = re.compile(r"\b(?:not|never|none|nobody|nothing|nowhere|neither|nor|cannot)\b"
                     r"|\bno\b(?!\.\s*\d)|n[\u2019']t\b", re.I)


def _has_negation(text: str) -> bool:
    return bool(_NEG_RE.search(re.sub(r"\bnot only\b", "", text or "", flags=re.I)))


_AUX = {"is", "are", "was", "were", "be", "been", "being", "am", "has", "have", "had", "do", "does",
        "did", "will", "would", "can", "could", "may", "might", "must", "should", "shall", "cannot"}
_AUX_LEMMA = {"is": "be", "are": "be", "was": "be", "were": "be", "been": "be", "being": "be", "am": "be",
              "has": "have", "had": "have", "does": "do", "did": "do"}
_IRREGULAR = {
    "said": "say", "made": "make", "took": "take", "went": "go", "became": "become", "began": "begin",
    "left": "leave", "led": "lead", "held": "hold", "kept": "keep", "gave": "give", "got": "get",
    "found": "find", "knew": "know", "saw": "see", "came": "come", "ran": "run", "wrote": "write",
    "built": "build", "bought": "buy", "sold": "sell", "paid": "pay", "met": "meet", "grew": "grow",
    "rose": "rise", "fell": "fall", "told": "tell", "brought": "bring", "thought": "think", "won": "win",
    "lost": "lose", "spent": "spend", "chose": "choose", "drew": "draw", "sent": "send",
    "stood": "stand", "understood": "understand", "shut": "shut", "sank": "sink", "fled": "flee",
}
_VERB_BASES = (
    "announce resign join build say confirm deny acquire merge appoint elect win lose expand operate "
    "produce manufacture publish agree refuse decline approve reject require allow prevent make take "
    "give keep believe expect intend seek establish create develop introduce complete begin continue "
    "remain become appear occur happen exist contain include involve achieve reduce raise grow "
    "report state claim plan study support offer result use work cost need want say tell leave "
    "run write buy sell pay meet lead hold find know see come go get"
).split()
# bases whose bare / -s / -ing form is commonly also a noun: not trusted as verb evidence
_NOUNISH = {"report", "state", "claim", "plan", "study", "support", "offer", "result", "use", "work",
            "cost", "need", "lead", "leave", "run", "raise", "hold", "want"}
_NOT_VERB_ED = {"indeed", "hundred", "united", "limited", "unlimited", "infrared", "embedded",
                "advanced", "related", "supposed", "needed"}


def _build_verb_forms():
    forms = {}
    for b in _VERB_BASES:
        forms[b] = b
        if b.endswith(("s", "x", "z", "ch", "sh")):
            forms[b + "es"] = b
        elif b.endswith("y") and b[-2:-1] not in ("a", "e", "i", "o", "u", ""):
            forms[b[:-1] + "ies"] = b
            forms[b[:-1] + "ied"] = b
        else:
            forms[b + "s"] = b
        forms[b + "d" if b.endswith("e") else b + "ed"] = b
        forms[b[:-1] + "ing" if b.endswith("e") else b + "ing"] = b
    forms.update(_IRREGULAR)
    return forms


_VERB_FORMS = _build_verb_forms()
# surface forms trusted as finite-verb evidence (no -ing, no noun-ish base/3sg forms)
_FINITE_FORMS = {f for f, lem in _VERB_FORMS.items()
                 if not f.endswith("ing") and (lem not in _NOUNISH or f.endswith("ed") or f in _IRREGULAR)}
_ADVERBS = {"later", "soon", "subsequently", "eventually", "previously", "recently", "now", "still",
            "already", "never", "once", "afterwards", "also", "then", "just", "even", "only", "not",
            "thus", "hence", "therefore", "however", "moreover", "furthermore", "meanwhile", "ever"}
_WORD_RE = re.compile(r"[A-Za-z][A-Za-z\u2019']*")


def _is_verb_word(w: str, first: bool) -> bool:
    low = w.lower().replace("\u2019", "'")
    if low.endswith("n't"):
        return True
    if w[0].isupper():
        return first and low in _AUX          # capitalised words are names, not verbs
    if low in _AUX or low in _FINITE_FORMS:
        return True
    return len(low) >= 5 and low.endswith("ed") and low not in _NOT_VERB_ED


def _verb_positions(text: str):
    toks = [(m.group(0), m.start(), m.end()) for m in _WORD_RE.finditer(text)]
    return toks, [i for i, (w, _, _) in enumerate(toks) if _is_verb_word(w, i == 0)]


def _has_subject_tokens(words: List[str]) -> bool:
    for w in words:
        lw = w.lower()
        if lw in STOPWORDS or lw in _ADVERBS or (w.islower() and lw.endswith("ly") and len(lw) > 4):
            continue
        return True
    return False


def _clause_ok(clause: str, nlp=None) -> bool:
    """True if `clause` is an independent clause: it has its own subject AND a verb."""
    tagged, d = False, None
    try:
        if nlp is not None:
            d = nlp(clause)
            tagged = d.has_annotation("POS")
    except Exception:
        tagged = False
    if tagged:
        vi = next((t.i for t in d if t.pos_ in ("VERB", "AUX")), None)
        if vi is None or vi == 0:
            return False
        pre = [t.text for t in d[:vi]]
    else:
        toks, vpos = _verb_positions(clause)
        if not vpos or vpos[0] == 0:
            return False
        pre = [w for w, _, _ in toks[:vpos[0]]]
    return _has_subject_tokens(pre)


def extract_claims(text: str, doc_name="", source_ref="") -> List[Claim]:
    claims = []
    for s in _sentences(text):
        if len(s) < 10:
            continue
        for ss in split_compound(s, None):
            c = build_claim(ss, doc_name, source_ref)
            if c.text:
                claims.append(c)
    # dedupe near-identical
    out = []
    seen = set()
    for c in claims:
        key = re.sub(r"\s+", " ", c.text.lower())
        if key in seen:
            continue
        seen.add(key)
        c.id = f"{doc_name}_claim_{len(out)}"
        out.append(c)
    return out


def split_compound(sentence: str, sent_doc=None) -> List[str]:
    """Split a sentence into independent clauses.

    Splits on ';' and on and / but / while / whereas / yet, only when BOTH sides have
    their own subject and verb. Coordinated phrases sharing one predicate ("Alice and Bob
    resigned", "bought apples and oranges", "acquired X and hired Y") are NOT split.
    Works without a parser; uses POS tags only if the loaded model has them.
    """
    nlp = get_spacy()
    result = []
    for p in re.split(r";\s*", sentence):
        p = p.strip()
        if p:
            result.extend(_split_on_conjunctions(p, nlp))
    end = sentence.rstrip()[-1:]
    if end in ".!?":
        result = [r if r[-1:] in ".!?" else r + end for r in result]
    return [r for r in result if r]


_CONJ_RE = re.compile(r"\s+(and|but|while|whereas|yet)\s+", re.I)
_DISCOURSE_RE = re.compile(
    r"^(?:also|then|thus|hence|therefore|moreover|furthermore|nevertheless|however|still|indeed)\s+", re.I)


def _split_on_conjunctions(text: str, nlp=None) -> List[str]:
    """Recursively split `text` at conjunctions where both sides are independent clauses."""
    for m in _CONJ_RE.finditer(text):
        left = text[:m.start()].strip()
        right = _DISCOURSE_RE.sub("", text[m.end():].strip()).strip()
        if not left or not right:
            continue
        if m.group(1).lower() == "yet" and not left.endswith(","):
            continue
        left = left.rstrip(" ,;:")
        if not (_clause_ok(left, nlp) and _clause_ok(right, nlp)):
            continue
        first = right.split()[0].lower()
        if first in ("it", "he", "she", "they", "this", "that", "those", "these"):
            continue  # pronoun refers back to left subject; keep the claim intact
        return _split_on_conjunctions(left, nlp) + _split_on_conjunctions(right, nlp)
    return [text]


_HONORIFICS = {"dr", "mr", "mrs", "ms", "prof", "sir", "mx", "hon", "rev", "gen", "col", "lt", "capt",
               "sen", "rep", "gov", "pres"}
_DATE_WORDS = {"january", "february", "march", "april", "may", "june", "july", "august", "september",
               "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug",
               "sep", "sept", "oct", "nov", "dec", "monday", "tuesday", "wednesday", "thursday",
               "friday", "saturday", "sunday"}
_ENT_SKIP_LEAD = STOPWORDS | _ADVERBS | {
    "according", "several", "many", "some", "most", "both", "each", "every", "today", "yesterday",
    "tomorrow", "additionally", "finally", "earlier", "there", "because", "although", "while", "whereas"}
_CONNECTORS = {"of", "de", "van", "von", "bin", "la", "del"}


def _is_honorific(w: str) -> bool:
    return w.endswith(".") and w[:-1].lower() in _HONORIFICS


def _heuristic_entities(sentence: str) -> List[str]:
    """Capitalised-run named entities (no NER). Months/weekdays/honorific-only runs excluded."""
    ents: List[str] = []

    def flush(run):
        words = [w if _is_honorific(w) else w.rstrip(".") for w in run]
        low = lambda w: w.lower().rstrip(".")
        while words and (low(words[0]) in _ENT_SKIP_LEAD or low(words[0]) in _DATE_WORDS):
            words.pop(0)
        while words and low(words[-1]) in _DATE_WORDS:
            words.pop()
        if not words or all(low(w) in _HONORIFICS for w in words):
            return
        ent = " ".join(words).strip()
        if len(ent.rstrip(".")) > 1:
            ents.append(ent)

    ms = list(re.finditer(r"[A-Za-z0-9][\w&'\u2019\-]*\.?", sentence))
    run, prev_end = [], None
    for i, m in enumerate(ms):
        w = m.group(0)
        contiguous = prev_end is not None and sentence[prev_end:m.start()].strip() == ""
        is_cap = w[0].isalpha() and w[0].isupper()
        nxt_cap = i + 1 < len(ms) and ms[i + 1].group(0)[0].isalpha() and ms[i + 1].group(0)[0].isupper()
        if is_cap and (contiguous or not run):
            run.append(w)
        elif w.lower() in _CONNECTORS and run and contiguous and nxt_cap:
            run.append(w)
        else:
            flush(run)
            run = [w] if is_cap else []
        if w.endswith(".") and not _is_honorific(w) and not (len(w) == 2 and w[0].isupper()):
            flush(run)
            run = []
        prev_end = m.end()
    flush(run)
    return list(dict.fromkeys(ents))


def _lemma(word: str) -> str:
    low = word.lower().replace("\u2019", "'")
    if low in _AUX_LEMMA:
        return _AUX_LEMMA[low]
    if low in _AUX:
        return low
    if low in _VERB_FORMS:
        return _VERB_FORMS[low]
    if low.endswith("ied") and len(low) > 4:
        return low[:-3] + "y"
    if low.endswith("ed") and len(low) > 4:
        stem = low[:-2]
        if len(stem) > 2 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
            return stem[:-1]
        return stem + "e" if stem[-1] in "cvzu" else stem
    if low.endswith("ies") and len(low) > 4:
        return low[:-3] + "y"
    if low.endswith(("sses", "xes", "ches", "shes")):
        return low[:-2]
    if low.endswith("s") and not low.endswith("ss") and len(low) > 3:
        return low[:-1]
    return low


_LEADING_SUBORD = {"because", "although", "though", "since", "when", "if", "after", "before", "that",
                   "which", "who", "also", "however", "moreover", "meanwhile", "then", "thus",
                   "therefore", "but", "and", "while", "whereas"}
_SKIP_BETWEEN = {"not", "never", "also", "now", "still", "already", "just", "ever", "yet"}


def _heuristic_svo(sentence: str) -> Tuple[str, str, str]:
    toks, vpos = _verb_positions(sentence)
    if not vpos:
        return "", "", ""
    vi = vpos[0]
    w, s, _ = toks[vi]
    pred_i = vi
    if w.lower() in _AUX or w.lower().endswith("n't"):
        j = vi + 1
        while j < len(toks) and toks[j][0].lower() in _SKIP_BETWEEN:
            j += 1
        if j < len(toks) and j in vpos and toks[j][0].lower() not in _AUX:
            pred_i = j
    pw, _, pe = toks[pred_i]
    txt = sentence[:s].strip()
    if "," in txt:
        txt = txt.rsplit(",", 1)[1].strip()
    words = txt.split()
    while words and words[0].lower() in _LEADING_SUBORD:
        words.pop(0)
    return " ".join(words[-8:]), _lemma(pw), sentence[pe:].strip(" \t,;:.!?")


def _doc_has(doc, attr: str) -> bool:
    try:
        return bool(doc.has_annotation(attr))
    except Exception:
        return False


def build_claim(sentence: str, doc_name="", source_ref="") -> Claim:
    nlp = get_spacy()
    doc = nlp(sentence)
    subject = predicate = obj = ""
    if _doc_has(doc, "DEP"):
        root = next((t for t in doc if t.dep_ == "ROOT"), None)
        if root is not None:
            subject = " ".join(t.text for t in root.lefts if t.dep_ in ("nsubj", "nsubjpass"))
            predicate = root.lemma_
            objs = [t for t in root.rights if t.dep_ in ("dobj", "attr", "pobj", "xcomp")]
            if objs:
                obj = " ".join(t.text for t in objs[0].subtree)
    else:
        subject, predicate, obj = _heuristic_svo(sentence)
    # negation: dependency 'neg' OR lexical (not/n't/never/no/none/nobody/nothing/...)
    negated = any(t.dep_ == "neg" for t in doc) or _has_negation(sentence)
    modality = ""
    for t in doc:
        lw = t.text.lower()
        if lw in ("can", "could", "may", "might", "must", "should", "will", "would") and (t.text.islower() or t.i == 0):
            modality = t.text
    numbers = [t.text for t in doc if t.like_num]
    if "ner" in nlp.pipe_names:
        entities = [ent.text for ent in doc.ents]
        ent_dates = [ent.text for ent in doc.ents if ent.label_ in ("DATE", "TIME")]
    else:
        entities = _heuristic_entities(sentence)
        ent_dates = []
    dates = list(dict.fromkeys(ent_dates + _extract_dates(sentence)))
    return Claim(
        id="", text=sentence, subject=subject, predicate=predicate, obj=obj,
        entities=entities, numbers=numbers, dates=dates, negated=negated,
        modality=modality, source_ref=source_ref, doc_name=doc_name,
    )


# ---------- Embeddings ----------

def cosine(a, b):
    a = a / (np.linalg.norm(a) + 1e-9)
    b = b / (np.linalg.norm(b) + 1e-9)
    return float(np.dot(a, b))

# ---------- NLI ----------
def nli_classify(premise: str, hypothesis: str, device="cpu") -> Tuple[str, float, Dict[str, float]]:
    model, tok, labels = get_nli(device)
    import torch
    inputs = tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512)
    dev = getattr(model, "device", device)       # model may have been loaded on another device earlier
    inputs = {k: v.to(dev) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    # map labels
    label_map = {}
    for idx, lbl in labels.items():
        label_map[int(idx)] = str(lbl).lower()
    # find indices
    ent_idx = con_idx = neu_idx = None
    for idx, lbl in label_map.items():
        if "entail" in lbl or "support" in lbl:
            ent_idx = idx
        elif "contrad" in lbl or "refut" in lbl:
            con_idx = idx
        elif "neutral" in lbl:
            neu_idx = idx
    # fallback by order
    if ent_idx is None: ent_idx = 0
    if con_idx is None: con_idx = 1
    if neu_idx is None: neu_idx = 2
    scores = {
        "entailment": float(probs[ent_idx]),
        "contradiction": float(probs[con_idx]),
        "neutral": float(probs[neu_idx]),
    }
    # determine
    best = max(scores, key=scores.get)
    if best == "entailment":
        return "SUPPORTS", scores["entailment"], scores
    if best == "contradiction":
        return "REFUTES", scores["contradiction"], scores
    return "NEUTRAL", scores["neutral"], scores

# ---------- Retrieval ----------
# ---------- Retrieval ----------
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)*")


def _tokenize(text: str) -> List[str]:
    toks = _TOKEN_RE.findall((text or "").lower().replace("\u2019", "'"))
    return [t[:-2] if t.endswith("'s") else t for t in toks]


def _content_tokens(text: str) -> List[str]:
    """Query terms that count as lexical evidence (stopwords / 1-char tokens excluded)."""
    return [t for t in _tokenize(text) if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]


class _BM25:
    """Minimal BM25 (Okapi) with a Lucene-style IDF that is always > 0.

    rank_bm25's IDF can be zero/negative for terms that appear in >= half the documents
    (typical for small corpora), which flattens or even inverts the ranking. Relevance
    gating is done separately in EvidenceIndex.bm25_search via real term overlap.
    """

    def __init__(self, tokenized: List[List[str]], k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.N = len(tokenized)
        self.tf = [Counter(d) for d in tokenized]
        self.doc_len = np.array([len(d) for d in tokenized], dtype=np.float64)
        self.avgdl = float(self.doc_len.mean()) if self.N else 0.0
        df = Counter()
        for d in tokenized:
            df.update(set(d))
        self.idf = {t: math.log(1.0 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def get_scores(self, query: List[str]) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float64)
        if not self.N:
            return scores
        avgdl = self.avgdl or 1.0
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(t, 0)
                if f:
                    scores[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.doc_len[i] / avgdl))
        return scores


def build_bm25(corpus: List[str]):
    return _BM25([_tokenize(c) for c in corpus])

def rrf_fuse(rankings: List[List[int]], k=60) -> List[Tuple[int, float]]:
    scores = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])

class EvidenceIndex:
    def __init__(self):
        self.passages: List[Passage] = []
        self.embeddings: Optional[np.ndarray] = None
        self.bm25 = None
        self.faiss_index = None
        self.doc_meta: Dict[str, Any] = {}

    # ----- content management -----
    def add_passages(self, passages: List[Passage]) -> int:
        """Append passages, skipping ones already indexed (same document + same text).
        Returns the number actually added. Call build() afterwards."""
        existing = {(p.doc_name, _norm_text(p.text)) for p in self.passages}
        added = 0
        for p in passages:
            key = (p.doc_name, _norm_text(p.text))
            if not key[1] or key in existing:
                continue
            existing.add(key)
            self.passages.append(p)
            added += 1
        return added

    def document_hash(self, doc_name: str) -> Optional[str]:
        """Content hash recorded (passage.metadata['source_hash']) for an indexed document."""
        for p in self.passages:
            if p.doc_name == doc_name:
                return (p.metadata or {}).get("source_hash")
        return None

    def _embeddings_consistent(self) -> bool:
        return (self.embeddings is not None and self.embeddings.ndim == 2
                and len(self.embeddings) == len(self.passages))

    def _subset(self, keep: List[int]) -> "EvidenceIndex":
        """New index with only passages[keep]; embeddings are reused (no model needed)."""
        new = EvidenceIndex()
        new.passages = [self.passages[i] for i in keep]
        new.doc_meta = dict(self.doc_meta)
        if self._embeddings_consistent():
            new.embeddings = self.embeddings[keep] if keep else np.zeros((0, self.embeddings.shape[1]), dtype=np.float32)
        new._rebuild_sparse()
        new._rebuild_faiss()
        return new

    def without_documents(self, doc_names) -> "EvidenceIndex":
        names = set(doc_names)
        return self._subset([i for i, p in enumerate(self.passages) if p.doc_name not in names])

    def remove_document(self, doc_name: str) -> int:
        keep = [i for i, p in enumerate(self.passages) if p.doc_name != doc_name]
        removed = len(self.passages) - len(keep)
        if removed:
            sub = self._subset(keep)
            self.passages, self.embeddings = sub.passages, sub.embeddings
            self.bm25, self.faiss_index = sub.bm25, sub.faiss_index
        return removed

    # ----- derived structures -----
    def _rebuild_sparse(self):
        self.bm25 = build_bm25([p.text for p in self.passages]) if self.passages else None

    def _rebuild_faiss(self):
        self.faiss_index = None
        if self.embeddings is None or self.embeddings.ndim != 2 or len(self.embeddings) == 0:
            return
        try:
            import faiss
            emb = np.ascontiguousarray(self.embeddings, dtype=np.float32)
            ix = faiss.IndexFlatIP(emb.shape[1])
            ix.add(emb)
            self.faiss_index = ix
        except Exception as e:
            logger.warning(f"FAISS unavailable: {e}")
            self.faiss_index = None

    def build(self, device="cpu"):
        texts = [p.text for p in self.passages]
        if not texts:
            self.embeddings = np.zeros((0, 384), dtype=np.float32)
            self.bm25 = None
            self.faiss_index = None
            return
        self.embeddings = embed_texts(texts, device=device)
        self._rebuild_sparse()
        self._rebuild_faiss()

    # ----- persistence -----
    def save(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        tmp = path / "passages.json.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump([asdict(p) for p in self.passages], f)
        os.replace(tmp, path / "passages.json")
        ef = path / "embeddings.npy"
        if self.passages and self._embeddings_consistent():
            tmpe = path / "embeddings.tmp.npy"
            np.save(tmpe, self.embeddings)
            os.replace(tmpe, ef)
        elif ef.exists():
            ef.unlink()  # stale / partial embeddings would not match passages.json

    def load(self, path: Path):
        self.passages, self.embeddings = [], None
        pf = path / "passages.json"
        if pf.exists():
            try:
                with open(pf, encoding="utf-8") as f:
                    data = json.load(f)
                fields = set(Passage.__dataclass_fields__)
                self.passages = [Passage(**{k: v for k, v in d.items() if k in fields}) for d in data]
            except Exception as e:
                logger.warning(f"Could not read saved passages ({e}); starting with an empty index.")
                self.passages = []
        ef = path / "embeddings.npy"
        if ef.exists() and self.passages:
            try:
                emb = np.load(ef)
                if emb.ndim == 2 and len(emb) == len(self.passages):
                    self.embeddings = np.asarray(emb, dtype=np.float32)
                else:
                    logger.warning("Saved embeddings do not match passages; they will be rebuilt on first search.")
            except Exception as e:
                logger.warning(f"Could not read saved embeddings ({e}).")
        self._rebuild_sparse()
        self._rebuild_faiss()   # reconstruct FAISS from the saved embeddings (cosine fallback if unavailable)

    # ----- search -----
    def dense_search(self, query: str, k=20, device="cpu") -> List[int]:
        if not self.passages or not (query or "").strip() or k <= 0:
            return []
        if not self._embeddings_consistent():     # incomplete index (e.g. embeddings missing): rebuild
            try:
                self.build(device=device)
            except Exception as e:
                logger.warning(f"Dense search unavailable (embedding build failed): {e}")
                return []
        if not self._embeddings_consistent() or len(self.embeddings) == 0:
            return []
        k = min(k, len(self.passages))
        q = embed_texts([query], device=device, is_query=True)
        if self.faiss_index is not None:
            try:
                _, I = self.faiss_index.search(q, k)
                return [int(i) for i in I[0] if i >= 0]
            except Exception as e:
                logger.warning(f"FAISS search failed, using cosine fallback: {e}")
        E = self.embeddings
        sims = (E @ q[0]) / (np.linalg.norm(E, axis=1) * np.linalg.norm(q[0]) + 1e-9)
        return [int(i) for i in np.argsort(-sims, kind="stable")[:k]]

    def bm25_search(self, query: str, k=20) -> List[int]:
        """Lexical retrieval. A passage is returned only if it shares at least one content
        term with the query (real overlap gate, independent of the BM25 score's sign);
        matches are ranked by BM25 score, then by number of matched query terms."""
        if not self.passages or not (query or "").strip() or k <= 0:
            return []
        if self.bm25 is None or self.bm25.N != len(self.passages):
            self._rebuild_sparse()
        qtoks = list(dict.fromkeys(_content_tokens(query)))
        if not qtoks:
            return []
        scores = self.bm25.get_scores(qtoks)
        matched = []
        for i, tf in enumerate(self.bm25.tf):
            overlap = sum(1 for t in qtoks if t in tf)
            if overlap:
                matched.append((i, float(scores[i]), overlap))
        matched.sort(key=lambda x: (-x[1], -x[2], x[0]))
        return [i for i, _, _ in matched[:k]]

    def hybrid_search(self, query: str, k=20, device="cpu") -> List[Tuple[int, float]]:
        dense = self.dense_search(query, k=k, device=device)
        sparse = self.bm25_search(query, k=k)
        fused = rrf_fuse([dense, sparse])
        return fused[:k]

    def rerank(self, query: str, indices: List[int], top_k=10, device="cpu") -> List[Tuple[int, float]]:
        if not indices:
            return []
        model = get_rerank_model(device)
        pairs = [(query, self.passages[i].text) for i in indices]
        scores = model.predict(pairs)
        scored = sorted(zip(indices, scores), key=lambda x: -float(x[1]))
        return [(i, float(s)) for i, s in scored[:top_k]]


# ---------- Claim alignment / document comparison ----------
def align_claims(claims_a: List[Claim], claims_b: List[Claim], device="cpu", threshold=0.55) -> List[Dict[str, Any]]:
    if not claims_a or not claims_b:
        return []
    emb_a = embed_texts([c.text for c in claims_a], device=device)
    emb_b = embed_texts([c.text for c in claims_b], device=device)
    # greedy matching by cosine
    # global greedy by similarity
    candidates = []
    for i, ca in enumerate(claims_a):
        for j, cb in enumerate(claims_b):
            sim = cosine(emb_a[i], emb_b[j])
            if sim >= threshold:
                candidates.append((sim, i, j))
    candidates.sort(reverse=True)
    used_a=set(); used_b=set(); pairs=[]
    for sim,i,j in candidates:
        if i in used_a or j in used_b:
            continue
        used_a.add(i); used_b.add(j)
        pairs.append({"a": i, "b": j, "sim": float(sim)})
    return pairs

def compare_claim_pair(ca: Claim, cb: Claim, device="cpu") -> Dict[str, Any]:
    # exact text match
    if ca.text.strip().lower() == cb.text.strip().lower():
        return {"relation": "AGREEMENT", "confidence": 0.99, "reasoning": "Identical claims.", "nli_ab": "SUPPORTS", "nli_ba": "SUPPORTS", "temporal_diff": False, "numeric_contradiction": False}
    # temporal check
    def norm_dates(ds):
        return sorted(set(re.sub(r"\s+", " ", d.strip().lower()) for d in ds))
    temporal_diff = (not (set(norm_dates(ca.dates)) & set(norm_dates(cb.dates)))) and bool(ca.dates) and bool(cb.dates)
    # numeric check
    num_contra = numeric_contradiction(ca, cb)
    # NLI both directions
    s1, c1, _ = nli_classify(ca.text, cb.text, device=device)
    s2, c2, _ = nli_classify(cb.text, ca.text, device=device)
    partial = False
    la, lb = ca.text.lower(), cb.text.lower()
    if (la in lb or lb in la) and la != lb:
        partial = True

    # numeric agreement override
    common = set(ca.numbers) & set(cb.numbers)
    non_year_common = [n for n in common if not (len(n) == 4 and n.isdigit())]
    if non_year_common and not temporal_diff and not num_contra:
        return {"relation": "AGREEMENT", "confidence": max(c1, c2, 0.9), "reasoning": "Matching numeric values and no temporal difference.", "nli_ab": s1, "nli_ba": s2, "temporal_diff": temporal_diff, "numeric_contradiction": num_contra}
    conf = 0.5
    reasoning = ""
    if num_contra and not temporal_diff:
        rel = "CONTRADICTION"
        conf = max(c1, c2)
        reasoning = "Numeric values differ for the same time period."
    elif s1 == "REFUTES" or s2 == "REFUTES":
        if temporal_diff:
            rel = "PARTIAL AGREEMENT"
            conf = max(c1, c2)
            reasoning = "Difference appears tied to different time periods."
        else:
            rel = "CONTRADICTION"
            conf = max(c1, c2)
            reasoning = "NLI indicates contradiction."
    elif s1 == "SUPPORTS" and s2 == "SUPPORTS":
        if partial:
            rel = "PARTIAL AGREEMENT"
            conf = max(c1, c2)
            reasoning = "One claim extends the other."
        else:
            rel = "AGREEMENT"
            conf = max(c1, c2)
            reasoning = "Claims are semantically equivalent."
    elif s1 == "NEUTRAL" and s2 == "NEUTRAL":
        if partial:
            rel = "PARTIAL AGREEMENT"
            conf = 0.5
            reasoning = "Partial overlap detected."
        else:
            rel = "UNCERTAIN"
            conf = 0.4
            reasoning = "Insufficient semantic alignment."
    else:
        rel = "PARTIAL AGREEMENT"
        conf = max(c1, c2, 0.4)
        reasoning = "Mixed NLI signals."
    return {
        "relation": rel,
        "confidence": float(conf),
        "reasoning": reasoning,
        "nli_ab": s1,
        "nli_ba": s2,
        "temporal_diff": temporal_diff,
        "numeric_contradiction": num_contra,
    }

def numeric_contradiction(ca: Claim, cb: Claim) -> bool:
    na = [n for n in ca.numbers if any(ch.isdigit() for ch in n)]
    nb = [n for n in cb.numbers if any(ch.isdigit() for ch in n)]
    if not na or not nb:
        return False
    if not (ca.predicate and cb.predicate and ca.predicate == cb.predicate):
        return False
    if set(na) != set(nb):
        if ca.subject and cb.subject and ca.subject.lower() == cb.subject.lower():
            return True
    return False

def document_compare(text_a, text_b, name_a="DocA", name_b="DocB", device="cpu", chunk_size=400, overlap=80):
    claims_a = extract_claims(text_a, doc_name=name_a)
    claims_b = extract_claims(text_b, doc_name=name_b)
    pairs = align_claims(claims_a, claims_b, device=device, threshold=0.45)
    matched = []
    used_a = set(p["a"] for p in pairs)
    used_b = set(p["b"] for p in pairs)
    for p in pairs:
        ca = claims_a[p["a"]]
        cb = claims_b[p["b"]]
        res = compare_claim_pair(ca, cb, device=device)
        matched.append({
            "claim_a": asdict(ca),
            "claim_b": asdict(cb),
            "similarity": p["sim"],
            **res,
        })
    unique_a = [asdict(c) for i, c in enumerate(claims_a) if i not in used_a]
    unique_b = [asdict(c) for i, c in enumerate(claims_b) if i not in used_b]
    # summary
    from collections import Counter
    rels = Counter(m["relation"] for m in matched)
    summary = {
        "total_claims_a": len(claims_a),
        "total_claims_b": len(claims_b),
        "matched": len(matched),
        "unique_a": len(unique_a),
        "unique_b": len(unique_b),
        "relations": dict(rels),
    }
    return {
        "claims_a": [asdict(c) for c in claims_a],
        "claims_b": [asdict(c) for c in claims_b],
        "matched": matched,
        "unique_a": unique_a,
        "unique_b": unique_b,
        "summary": summary,
    }

# ---------- Verification ----------

def is_heading_like(s: str) -> bool:
    s = s.strip()
    if len(s) < 8:
        return True
    if s.endswith(":") and len(s) < 60:
        return True
    if s.startswith("#"):
        return True
    if s.isupper() and len(s) < 80:
        return True
    return False

def extract_atomic_claims(text: str, doc_name="", source_ref="") -> List[Claim]:
    """Extract atomic factual claims suitable for verification (no headings/questions)."""
    claims = []
    for s in _sentences(text):
        if len(s) < 8:
            continue
        if is_heading_like(s):
            continue
        if s.endswith("?"):
            continue
        subsents = split_compound(s, None)
        for ss in subsents:
            ss = ss.strip()
            if len(ss) < 8:
                continue
            c = build_claim(ss, doc_name, source_ref)
            if c.text:
                claims.append(c)
    out = []
    seen = set()
    for c in claims:
        key = re.sub(r"\s+", " ", c.text.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    for i, c in enumerate(out):
        c.id = f"{doc_name}_ac_{i}"
    return out

def dates_overlap(d1: List[str], d2: List[str]) -> bool:
    if not d1 or not d2:
        return True
    n1 = set(re.sub(r"\s+", " ", d.strip().lower()) for d in d1)
    n2 = set(re.sub(r"\s+", " ", d.strip().lower()) for d in d2)
    return bool(n1 & n2)

def dedupe_by_text(passages: List[Passage], sim_threshold: float = 0.96) -> List[Passage]:
    if not passages:
        return passages
    texts = [p.text for p in passages]
    emb = embed_texts(texts, device="cpu")
    keep = []
    used = set()
    for i in range(len(passages)):
        if i in used:
            continue
        keep.append(passages[i])
        used.add(i)
        for j in range(i + 1, len(passages)):
            if j in used:
                continue
            if cosine(emb[i], emb[j]) >= sim_threshold:
                used.add(j)
    return keep

def relevance_filter(claim_text: str, passages: List[Passage], device="cpu", min_sim: float = 0.30) -> List[Tuple[Passage, float]]:
    if not passages:
        return []
    q_emb = embed_texts([claim_text], device=device, is_query=True)[0]
    out = []
    p_embs = embed_texts([p.text for p in passages], device=device)
    for p, pe in zip(passages, p_embs):
        sim = cosine(q_emb, pe)
        if sim >= min_sim:
            out.append((p, float(sim)))
    out.sort(key=lambda x: -x[1])
    return out

def _entity_tokens(ent: str) -> List[str]:
    return [t for t in _tokenize(ent) if len(t) > 2 and t not in STOPWORDS and t not in _HONORIFICS]


def _guard_entities(claim: Claim) -> List[str]:
    """Entities usable for the entity-overlap guard. Without NER, a single capitalised
    sentence-initial word may just be a common word, so it is not trusted."""
    trust = "ner" in get_spacy().pipe_names
    m = re.match(r"\W*([A-Za-z][\w'\u2019-]*)", claim.text)
    first = m.group(1) if m else ""
    out = []
    for e in claim.entities:
        if any(ch.isdigit() for ch in e) or len(e) <= 2 or not _entity_tokens(e):
            continue
        if not trust and " " not in e and e == first and not e.isupper():
            continue
        out.append(e)
    return out


def evaluate_evidence_against_claim(claim: Claim, evidence_text: str, device="cpu") -> Dict[str, Any]:
    """NLI with topical-address and temporal override. evidence=premise, claim=hypothesis."""
    nli, conf, scores = nli_classify(evidence_text, claim.text, device=device)
    override = None

    ev_doc = get_spacy()(evidence_text)
    ev_dates = list(dict.fromkeys([ent.text for ent in ev_doc.ents if ent.label_ in ("DATE", "TIME")]
                                  + _extract_dates(evidence_text)))

    claim_nums = {n for n in claim.numbers if any(ch.isdigit() for ch in n) and not (len(n) == 4 and n.isdigit())}
    ev_nums = {t.text for t in ev_doc if t.like_num and any(ch.isdigit() for ch in t.text) and not (len(t.text) == 4 and t.text.isdigit())}

    # topical-address gate for numeric claims: evidence must share a non-year number
    # with the claim, or at least one substantive content keyword, otherwise it
    # addresses a different topic and must not manufacture a support/refute signal.
    # Unit/measurement words (crore, hours, people, etc.) alone are not enough.
    UNIT_WORDS = {
        "crore", "hours", "people", "engineers", "employees", "workers", "staff",
        "crore", "million", "billion", "thousand", "percent", "percent",
    }
    addressed = bool(claim_nums and ev_nums and (claim_nums & ev_nums))
    if not addressed and claim_nums:
        cwords = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", claim.text)
                  if w.lower() not in STOPWORDS
                  and w.lower() not in UNIT_WORDS
                  and w.lower() not in {e.lower() for e in claim.entities}}
        ewords = set(evidence_text.lower().split())
        if cwords and (cwords & ewords):
            addressed = True
    if not addressed and claim_nums and nli in ("SUPPORTS", "REFUTES"):
        nli = "NEUTRAL"
        conf = scores["neutral"]
        override = "not topically addressed"

    # temporal override: same subject but different reporting period -> not a direct contradiction
    claim_all_nums = [n for n in claim.numbers if any(ch.isdigit() for ch in n)]
    subj_overlap = claim.subject and claim.subject.lower() in evidence_text.lower()
    if claim_all_nums and subj_overlap and not dates_overlap(claim.dates, ev_dates):
        if nli == "REFUTES":
            nli = "NEUTRAL"
            conf = scores["neutral"]
            override = "different time period"

    # entity-overlap guard: if NLI says SUPPORTS/REFUTES but none of the claim's
    # key entities appear in the evidence, the signal is likely spurious.
    if nli in ("SUPPORTS", "REFUTES"):
        key_entities = _guard_entities(claim)
        if key_entities:
            ev_lower = evidence_text.lower()
            if not any(t in ev_lower for ent in key_entities for t in _entity_tokens(ent)):
                nli = "NEUTRAL"
                conf = scores["neutral"]
                override = "no entity overlap"

    return {"nli": nli, "conf": float(conf), "scores": scores, "override": override}

def indexed_doc_names(index: EvidenceIndex) -> List[str]:
    return sorted(set(p.doc_name for p in index.passages))

def aggregate_verdict(claim_text: str, evs: List[Dict[str, Any]]):
    if not evs:
        return "NOT ENOUGH INFORMATION", 0.0, "No relevant evidence retrieved.", [], []

    # group best support and refute per distinct source (avoid duplicate passages counting as corroboration)
    src_best = {}
    for e in evs:
        src = e["passage"].doc_name
        slot = src_best.setdefault(src, {"support": None, "refute": None})
        if e["nli"] == "SUPPORTS":
            if slot["support"] is None or e["conf"] > slot["support"]["conf"]:
                slot["support"] = e
        elif e["nli"] == "REFUTES":
            if slot["refute"] is None or e["conf"] > slot["refute"]["conf"]:
                slot["refute"] = e

    def strength(es):
        # each source's best passage is one independent piece of evidence; combine them
        # (noisy-OR) so several corroborating sources count for more than one
        p = 1.0
        for e in es:
            p *= 1.0 - min(1.0, max(0.0, e["conf"] * max(e["rerank"], 0.1)))
        return 1.0 - p

    support = [slot["support"] for slot in src_best.values() if slot["support"]]
    refute = [slot["refute"] for slot in src_best.values() if slot["refute"]]
    sup_strength = strength(support)
    ref_strength = strength(refute)

    MODERATE = 0.35

    lines = [f"Verdict reasoning for: {claim_text}", ""]

    if support and refute:
        verdict = "CONTESTED"
        conf = max(sup_strength, ref_strength)
        lines.append("Credible, relevant evidence both supports and contradicts the claim.")
    elif support and sup_strength >= MODERATE:
        verdict = "SUPPORTED"
        conf = sup_strength
        lines.append(f"Relevant evidence supports the claim ({len(support)} independent source(s)).")
    elif refute and ref_strength >= MODERATE:
        verdict = "REFUTED"
        conf = ref_strength
        lines.append(f"Relevant evidence contradicts the claim ({len(refute)} independent source(s)).")
    else:
        verdict = "NOT ENOUGH INFORMATION"
        conf = max(sup_strength, ref_strength)
        lines.append("Evidence is insufficient, irrelevant, or inconclusive.")

    if support:
        lines.append("Supporting evidence:")
        for e in support[:3]:
            p = e["passage"]
            lines.append(f"  - {p.doc_name}" + (f" p.{p.page}" if p.page else "") + f": {p.text[:180]}")
    if refute:
        lines.append("Refuting evidence:")
        for e in refute[:3]:
            p = e["passage"]
            lines.append(f"  - {p.doc_name}" + (f" p.{p.page}" if p.page else "") + f": {p.text[:180]}")
    lines.append("Scores are heuristic, not calibrated probabilities.")
    explanation = "\n".join(lines)
    return verdict, float(min(1.0, max(0.0, conf))), explanation, support, refute

def verify_claim(claim_text: str, index: EvidenceIndex, device="cpu", top_k=20, rerank_k=20, online=False) -> Dict[str, Any]:
    claims = extract_atomic_claims(claim_text)
    if not claims:
        claims = [Claim(id="c0", text=claim_text)]
    results = []
    for c in claims:
        qs = [c.text]
        if c.subject:
            qs.append((c.subject or "") + " " + (c.predicate or ""))
        for n in c.numbers[:2]:
            qs.append((c.subject or "") + " " + n)
        qs = [q for q in qs if q and len(q.strip()) > 3]
        qs = list(dict.fromkeys(qs))

        # --- Retrieval diagnostics ---
        diag = {
            "queries": qs,
            "dense_counts": [],
            "bm25_counts": [],
            "fused_count": 0,
            "after_dedup_count": 0,
            "after_semantic_dedup_count": 0,
            "after_relevance_filter_count": 0,
            "after_rerank_count": 0,
            "nli_results": [],
        }

        candidate_indices = set()
        for q in qs:
            dense = index.dense_search(q, k=top_k, device=device)
            sparse = index.bm25_search(q, k=top_k)
            diag["dense_counts"].append(len(dense))
            diag["bm25_counts"].append(len(sparse))
            fused = rrf_fuse([dense, sparse])
            for i, _ in fused:
                candidate_indices.add(i)
        diag["fused_count"] = len(candidate_indices)

        # dedupe near-identical passages among candidates
        cand_list = sorted(candidate_indices)
        seen_texts = set()
        cand_unique = []
        for i in cand_list:
            key = re.sub(r"\s+", " ", index.passages[i].text.lower())
            if key in seen_texts:
                continue
            seen_texts.add(key)
            cand_unique.append(i)
        diag["after_dedup_count"] = len(cand_unique)

        cand_passages = [index.passages[i] for i in cand_unique]
        cand_passages = dedupe_by_text(cand_passages)
        diag["after_semantic_dedup_count"] = len(cand_passages)

        # relevance filter by cosine similarity to the claim
        relevant = relevance_filter(c.text, cand_passages, device=device, min_sim=0.30)
        diag["after_relevance_filter_count"] = len(relevant)
        if not relevant:
            # do NOT fall back to unfiltered passages: irrelevant text must never reach NLI
            if not index.passages:
                diag["no_evidence_reason"] = "the evidence corpus is empty (nothing indexed, or every document was excluded)"
            elif not cand_passages:
                diag["no_evidence_reason"] = "retrieval returned no candidate passages"
            else:
                diag["no_evidence_reason"] = "no retrieved passage passed the relevance filter (min cosine similarity 0.30)"

        # cross-encoder reranking
        rel_texts = [p.text for p, _ in relevant]
        ranked = []
        if rel_texts:
            model = get_rerank_model(device)
            pairs = [(c.text, t) for t in rel_texts]
            rs = model.predict(pairs)
            ranked = sorted(zip([p for p, _ in relevant], rs), key=lambda x: -float(x[1]))[:rerank_k]
        diag["after_rerank_count"] = len(ranked)

        evs = []
        for p, rscore in ranked:
            ev = evaluate_evidence_against_claim(c, p.text, device=device)
            diag["nli_results"].append({
                "passage_text": p.text[:120],
                "doc_name": p.doc_name,
                "page": p.page,
                "nli": ev["nli"],
                "conf": ev["conf"],
                "override": ev.get("override"),
                "rerank_score": float(rscore),
            })
            evs.append({
                "passage": p,
                "rerank": float(1.0 / (1.0 + math.exp(-float(rscore)))),
                "nli": ev["nli"],
                "conf": ev["conf"],
                "scores": ev["scores"],
                "override": ev.get("override"),
            })

        # optional online retrieval
        if online:
            for op in web_search_passages(c.text, device=device):
                ev = evaluate_evidence_against_claim(c, op.text, device=device)
                evs.append({
                    "passage": op,
                    "rerank": 0.5,
                    "nli": ev["nli"],
                    "conf": ev["conf"],
                    "scores": ev["scores"],
                    "override": ev.get("override"),
                })

        verdict, agg_conf, explanation, support_evs, refute_evs = aggregate_verdict(c.text, evs)
        if not evs:
            reason = diag.get("no_evidence_reason") or "no evidence was retrieved"
            explanation += f"\nReason: {reason}."
        graph = build_conflict_graph(c.text, evs, [])
        results.append({
            "claim": asdict(c),
            "verdict": verdict,
            "confidence": agg_conf,
            "explanation": explanation,
            "supporting": support_evs,
            "refuting": refute_evs,
            "evidence": evs,
            "graph": graph,
            "diagnostics": diag,
        })
    return {"claims": results}

def build_conflict_graph(claim_text, evs, conflicts):
    import networkx as nx
    G = nx.DiGraph()
    claim_node = "CLAIM"
    G.add_node(claim_node, type="claim", label=claim_text[:60])
    for i, e in enumerate(evs):
        nid = f"E{i}"
        G.add_node(nid, type="evidence", label=e["passage"].text[:60], source=e["passage"].doc_name)
        rel = e["nli"]
        if rel == "SUPPORTS":
            G.add_edge(nid, claim_node, type="supports", weight=e["conf"])
        elif rel == "REFUTES":
            G.add_edge(nid, claim_node, type="refutes", weight=e["conf"])
        else:
            G.add_edge(nid, claim_node, type="neutral", weight=e["conf"])
    for c in conflicts:
        G.add_edge(f"E{c['i']}", f"E{c['j']}", type="contradiction", weight=c["conf"])
    return G

def web_search_passages(query, device="cpu", max_results=5):
    passages = []
    try:
        from ddgs import DDGS
    except Exception:
        try:
            from duckduckgo_search import DDGS
        except Exception:
            return passages
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        for r in results:
            url = r.get("href") or r.get("link")
            title = r.get("title", "")
            snippet = r.get("body", "")
            text = snippet
            # try fetch
            try:
                t = extract_url(url)
                if t:
                    text = t[:2000]
            except Exception:
                pass
            if text:
                passages.append(Passage(id=f"web_{hashlib.md5(url.encode()).hexdigest()[:8]}",
                                       text=text, doc_name=url or title, page=None,
                                       metadata={"title": title, "retrieved": str(datetime.date.today())}))
    except Exception as e:
        logger.warning(f"web search failed: {e}")
    return passages


# ---------- Index inspection / debugging ----------

def inspect_index(index: EvidenceIndex) -> Dict[str, Any]:
    """Return a detailed inspection report of the index contents."""
    from collections import Counter, defaultdict

    doc_names = sorted(set(p.doc_name for p in index.passages))
    docs = defaultdict(list)
    for p in index.passages:
        docs[p.doc_name].append(p)

    report = {
        "total_passages": len(index.passages),
        "documents": doc_names,
        "doc_count": len(doc_names),
        "chunks_per_doc": {d: len(ps) for d, ps in docs.items()},
        "embeddings_shape": index.embeddings.shape if index.embeddings is not None else None,
        "has_faiss": index.faiss_index is not None,
        "has_bm25": index.bm25 is not None,
        "passages": [],
    }
    for i, p in enumerate(index.passages):
        report["passages"].append({
            "idx": i,
            "id": p.id,
            "doc_name": p.doc_name,
            "page": p.page,
            "section": p.section,
            "text": p.text,
            "char_count": len(p.text),
        })
    return report


def search_index_direct(index: EvidenceIndex, query: str, k=10, device="cpu") -> List[Dict[str, Any]]:
    """Search the index directly and return raw results before reranking/NLI."""
    dense = index.dense_search(query, k=k, device=device)
    sparse = index.bm25_search(query, k=k)
    fused = rrf_fuse([dense, sparse])

    results = []
    seen = set()
    for rank, (idx_, score) in enumerate(fused):
        if idx_ in seen or not (0 <= idx_ < len(index.passages)):
            continue
        seen.add(idx_)
        p = index.passages[idx_]
        results.append({
            "rank": rank + 1,
            "index": idx_,
            "doc_name": p.doc_name,
            "page": p.page,
            "section": p.section,
            "text": p.text,
            "fused_score": float(score),
            "is_dense": idx_ in dense,
            "is_sparse": idx_ in sparse,
        })
    return results


# ---------- Persistence index helpers ----------
INDEX_FILE = INDEX_DIR / "index.json"

def save_index(index: EvidenceIndex):
    index.save(INDEX_DIR)

def load_index() -> EvidenceIndex:
    idx = EvidenceIndex()
    idx.load(INDEX_DIR)
    return idx

# ---------- Metrics helpers ----------
def recall_at_k(relevant, retrieved, k):
    if not relevant:
        return 0.0
    top = set(retrieved[:k])
    return len(top & set(relevant)) / len(relevant)

def mrr(relevant, retrieved):
    rel = set(relevant)
    for i, r in enumerate(retrieved, start=1):
        if r in rel:
            return 1.0 / i
    return 0.0

def ndcg_at_k(relevant, retrieved, k):
    rel = set(relevant)
    dcg = 0.0
    for i, r in enumerate(retrieved[:k], start=1):
        if r in rel:
            dcg += 1.0 / math.log2(i + 1)
    # ideal
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal if ideal > 0 else 0.0
