"""Модуль 3. Утверждения и их строение — версия студента Шабанова М. Д. (вариант 3).

Ступень задаётся MATHKG_M03=rules|model (по умолчанию rules):
* rules — заголовки в начале и внутри абзаца, отсев ссылок («implies», «показывает»,
  «следует», «сообщения»), продолжение через курсив, строчную букву и выключную формулу,
  гипотезы и открытые проблемы, части формулировки и явные связи между утверждениями;
* model — то же, плюс классификатор продолжения из m03_clf.joblib
  (курсив, строчная буква, расстояние; эмбеддинг e5, если файл обучен в режиме e5)
  и zero-shot поиск утверждений без заголовка моделью
  MoritzLaurer/mDeBERTa-v3-base-mnli-xnli из общего кэша mathkg.models.
  Если файла или весов нет, эта часть ступени совпадает с rules.

Разбор формулировки языковой моделью — отдельный инструмент split_statement, не этот прогон.
"""
from __future__ import annotations

import os
import re

from mathkg.model import Context, Doc, Facts, Fragment
from mathkg.modules._util import is_bold, italic_share, numbered, paragraph_at
from mathkg.registry import tool

LEVEL = os.environ.get("MATHKG_M03", "rules")
ZS_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
ZS_THRESHOLD = float(os.environ.get("MATHKG_M03_THR", "0.8"))
CONT_THRESHOLD = float(os.environ.get("MATHKG_M03_CONT", "0.55"))
CLF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "m03_clf.joblib")
E5_NAME = "intfloat/multilingual-e5-base"

CLASS = {
    "теорема": "moc:Theorem", "theorem": "moc:Theorem",
    "лемма": "moc:Lemma", "lemma": "moc:Lemma",
    "предложение": "moc:Proposition", "proposition": "moc:Proposition",
    "следствие": "moc:Corollary", "corollary": "moc:Corollary",
    "утверждение": "moc:Claim", "claim": "moc:Claim",
    "гипотеза": "moc:Hypothesis", "hypothesis": "moc:Hypothesis",
    "conjecture": "moc:Conjecture",
    "аксиома": "moc:Axiom", "axiom": "moc:Axiom",
    "проблема": "moc:OpenProblem", "вопрос": "moc:OpenProblem",
    "open problem": "moc:OpenProblem", "question": "moc:OpenProblem",
}
WORDS = sorted(CLASS, key=len, reverse=True)
NUM = r"(?:[A-Z]{2,6}(?=\s*[.\[])|[A-Z]\.\d+(?:\.\d+)*|[A-Z](?![A-Za-z])|\d+(?:\.\d+)*[a-z]?)"
HEAD = re.compile(
    rf"(?<![\w])(?P<word>{'|'.join(map(re.escape, WORDS))})\b\s*"
    rf"(?P<num>{NUM})?\s*\.?\s*(?:\((?P<name>[^)]{{1,200}})\))?",
    re.I,
)
TITLE = re.compile(
    r"(?P<word>Теорема|Theorem)\s+(?P<title>(?:о|on|of)\s+[^\[\]\n]{8,140}?)\s*"
    r"\[(?P<cite>[A-Za-z0-9]{2,20})\]\s*\.",
    re.I,
)
PREP = re.compile(
    r"(?:по|в|во|из|к|ко|согласно|см\.?|see|by|from|of|доказательство|proof\s+of)\s*$",
    re.I,
)
PROOF = re.compile(
    r"(?:\b(?:Доказательство|Proof)\b|"
    r"Д(?:\s+о)(?:\s+к)(?:\s+а)(?:\s+з)(?:\s+а)(?:\s+т)(?:\s+е)(?:\s+л)(?:\s+ь)(?:\s+с)(?:\s+т)(?:\s+в)(?:\s+о))",
    re.I,
)
COMMENT = re.compile(r"(?<=[.!?])\s+(?=(?:Далее|Заметим|Отметим|В этом разделе)\b)")
LET = re.compile(r"\b(?:пусть|предположим|допустим|assume|suppose|let)\b", re.I)
IF = re.compile(r"\b(?:если|if|при условии)\b", re.I)
THEN = re.compile(r"\b(?:то|тогда|then|therefore)\b", re.I)
CUE = re.compile(
    r"основн\w+\s+результат|справедливо следующее|we prove that|мы доказываем, что",
    re.I,
)
FROM = re.compile(
    r"(?:из|of)\s+(теоремы|леммы|предложения|theorem|lemma|proposition)\s+(\d+(?:\.\d+)*|[A-Z])",
    re.I,
)
LINK_TARGET = re.compile(
    r"(theorem|thm|lemma|lem|proposition|prop|corollary|cor)\.([A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*)",
    re.I,
)
LINK_CLASS = {
    "theorem": "moc:Theorem", "thm": "moc:Theorem",
    "lemma": "moc:Lemma", "lem": "moc:Lemma",
    "proposition": "moc:Proposition", "prop": "moc:Proposition",
    "corollary": "moc:Corollary", "cor": "moc:Corollary",
}
GENERAL = re.compile(r"обобщает\s+теорему\s+(\d+(?:\.\d+)*|[A-Z])|generalizes\s+theorem\s+(\d+(?:\.\d+)*|[A-Z])", re.I)
SPECIAL = re.compile(
    r"частн\w+\s+случа\w+\s+теоремы\s+(\d+(?:\.\d+)*|[A-Z])|special\s+case\s+of\s+theorem\s+(\d+(?:\.\d+)*|[A-Z])",
    re.I,
)
GENITIVE = {"теоремы": "moc:Theorem", "леммы": "moc:Lemma", "предложения": "moc:Proposition",
            "theorem": "moc:Theorem", "lemma": "moc:Lemma", "proposition": "moc:Proposition"}


def _boundary(text: str, pos: int) -> bool:
    if text[:pos].strip() == "":
        return True
    i = pos - 1
    while i >= 0 and text[i] in " \t":
        i -= 1
    return i >= 0 and text[i] in ".!?\n"


def _citation(text: str, num_end: int) -> bool:
    rest = text[num_end:]
    if re.match(r"\s*[\.:(]", rest):
        return False
    word = re.match(r"\s*([A-Za-zА-Яа-яЁё]+)", rest)
    return bool(word and word.group(1)[:1].islower())


class _At:
    """Совпадение в абзаце, переведённое в позиции Doc.text."""

    def __init__(self, match: re.Match, offset: int) -> None:
        self._match = match
        self._offset = offset

    def start(self, group: int | str = 0) -> int:
        return self._match.start(group) + self._offset

    def end(self, group: int | str = 0) -> int:
        return self._match.end(group) + self._offset

    def group(self, name: str):
        try:
            return self._match.group(name)
        except IndexError:
            return None


def _headers(doc: Doc) -> list[_At]:
    found = []
    for paragraph in doc.paragraphs:
        text = doc.text[paragraph.start:paragraph.end]
        for match in HEAD.finditer(text):
            if not _boundary(text, match.start()) or PREP.search(text[:match.start()]):
                continue
            if not (match.group("num") or match.group("name") or text[match.end():match.end() + 1] in ".:") \
                    and not text[:match.end()].rstrip().endswith((".", ":")):
                continue
            if match.group("num") and _citation(text, match.end("num")):
                continue
            found.append(_At(match, paragraph.start))
        stripped = text.lstrip()
        titled = TITLE.match(stripped)
        if titled and re.search(r"\b(?:пусть|let|если|if)\b", stripped[titled.end():titled.end() + 80], re.I):
            found.append(_At(titled, paragraph.start + (len(text) - len(stripped))))
    found.sort(key=lambda match: match.start())
    unique = []
    last = -1
    for match in found:
        if match.start() > last:
            unique.append(match)
            last = match.end()
    return unique


def _para_index(doc: Doc, pos: int) -> int:
    k = doc.paragraph_of(max(pos - 1, 0))
    return k if k is not None else 0


def _formula_para(doc: Doc, start: int, end: int) -> bool:
    return any(formula.start < end and start < formula.end for formula in doc.formulas)


_clf_pack = None


def _continuation_pack():
    """Классификатор продолжения: m03_clf.joblib. Нет файла — остаются правила."""
    global _clf_pack
    if _clf_pack is None and os.path.exists(CLF_PATH):
        import joblib
        _clf_pack = joblib.load(CLF_PATH)
    return _clf_pack


_e5 = None


def encode_e5(texts: list[str]):
    """Вектор e5 через transformers: sentence-transformers на этой машине падает при импорте."""
    global _e5
    import torch
    if _e5 is None:
        from transformers import AutoModel, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(E5_NAME)
        model = AutoModel.from_pretrained(E5_NAME)
        model.eval()
        _e5 = (tokenizer, model)
    tokenizer, model = _e5
    batch = tokenizer(["passage: " + text for text in texts], padding=True, truncation=True,
                      max_length=256, return_tensors="pt")
    with torch.no_grad():
        hidden = model(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1)
    summed = (hidden * mask).sum(1)
    counts = mask.sum(1).clamp(min=1)
    vectors = torch.nn.functional.normalize(summed / counts, p=2, dim=1)
    return vectors.numpy()


def _model_continues(doc: Doc, start: int, end: int, distance: int) -> bool | None:
    """Сомнительный абзац проверяет логистическая регрессия. None — модели нет, решает правило."""
    if LEVEL != "model":
        return None
    pack = _continuation_pack()
    if not pack:
        return None
    text = " ".join(doc.text[start:end].split())[:400]
    if not text:
        return None
    base = [
        italic_share(doc, start, end),
        1.0 if text[0].islower() else 0.0,
        float(distance),
    ]
    try:
        import numpy as np
        row = np.asarray(base, dtype=float)
        if pack.get("mode") == "e5":
            row = np.concatenate([row, encode_e5([text])[0]])
        prob = float(pack["clf"].predict_proba(row.reshape(1, -1))[0, 1])
    except Exception:
        return None
    return prob >= CONT_THRESHOLD


def _continues(doc: Doc, previous: str, start: int, end: int, distance: int = 1) -> bool:
    text = doc.text[start:end].strip()
    if not text or HEAD.match(text) or text.lower().startswith(("доказательство", "proof")) or PROOF.match(text):
        return False
    if re.match(r"(?:далее|заметим|отметим|в этом разделе)\b", text, re.I):
        return False
    if _formula_para(doc, start, end):
        return True
    if italic_share(doc, start, end) >= 0.6:
        return True
    if text[0].islower() or re.match(r"(?:то|тогда|then|therefore|где|при этом)\b", text, re.I):
        return True
    decided = _model_continues(doc, start, end, distance)
    if decided is not None:
        return decided
    return not previous.endswith((".", "!", "?"))


def _body_end(doc: Doc, header_end: int, next_start: int | None) -> int:
    limit = next_start if next_start is not None else len(doc.text)
    proof = PROOF.search(doc.text, header_end, limit)
    if proof:
        limit = proof.start()
    index = _para_index(doc, header_end)
    end = min(doc.paragraphs[index].end, limit)
    previous = doc.text[header_end:end].rstrip()
    extra = 0
    while extra < 4 and index + 1 < len(doc.paragraphs):
        nxt = doc.paragraphs[index + 1]
        if nxt.start >= limit or not _continues(doc, previous, nxt.start, min(nxt.end, limit), extra + 1):
            break
        end = min(nxt.end, limit)
        previous = doc.text[header_end:end].rstrip()
        index += 1
        extra += 1
    comment = COMMENT.search(doc.text, header_end, end)
    if comment:
        end = comment.start()
    while end > header_end and doc.text[end - 1] in " \n\t":
        end -= 1
    return end


def _outside_formula(doc: Doc, pos: int) -> bool:
    return not any(formula.start <= pos < formula.end for formula in doc.formulas)


def _first(pattern: re.Pattern, text: str, origin: int, doc: Doc, shift: int = 0) -> int | None:
    for match in pattern.finditer(text[shift:]):
        pos = origin + shift + match.start()
        if _outside_formula(doc, pos):
            return shift + match.start()
    return None


def _condition_end(doc: Doc, start: int, conclusion: int) -> int:
    end = conclusion
    while end > start:
        formula = next((item for item in doc.formulas if item.start < end <= item.end), None)
        if formula and formula.start >= start:
            end = formula.start
            continue
        if doc.text[end - 1] in " \n\t,":
            end -= 1
            continue
        break
    return end


def _parts(doc: Doc, start: int, end: int) -> list[tuple[str, str, str, int, int]]:
    body = doc.text[start:end]
    if not body.strip():
        return []
    let_at = _first(LET, body, start, doc)
    if_at = _first(IF, body, start, doc)
    then_at = _first(THEN, body, start, doc, (if_at + 1) if if_at is not None else 0)
    if then_at is not None and if_at is not None and then_at < if_at:
        then_at = None
    found = []
    if let_at is not None and (if_at is None or let_at < if_at):
        let_end = if_at if if_at is not None and if_at > let_at else (then_at if then_at is not None else len(body))
        piece = body[let_at:let_end]
        dot = re.search(r"[.!?]\s+", piece)
        if dot and (if_at is None or let_at + dot.end() <= if_at):
            let_end = let_at + dot.end()
        found.append(("asm", "moc:Assumption", "moc:hasAssumption", start + let_at, start + let_end))
    if if_at is not None and then_at is not None and if_at < then_at:
        found.append(("cnd", "moc:Condition", "moc:hasCondition", start + if_at,
                      _condition_end(doc, start + if_at, start + then_at)))
        found.append(("ccl", "moc:StatementConclusion", "moc:hasConclusion", start + then_at, end))
    elif then_at is not None:
        found.append(("ccl", "moc:StatementConclusion", "moc:hasConclusion", start + then_at, end))
    cleaned = []
    for kind, cls, pred, a, b in found:
        while a < b and doc.text[a] in " \n\t":
            a += 1
        while b > a and doc.text[b - 1] in " \n\t,":
            b -= 1
        if a < b and doc.text[a:b] in doc.text:
            cleaned.append((kind, cls, pred, a, b))
    return cleaned


def _headerless(doc: Doc, facts: Facts, covered: list[tuple[int, int]]) -> None:
    if LEVEL == "rules" or not doc.sentences:
        return
    try:
        from mathkg.models import get_pipeline
        classifier = get_pipeline("zero-shot-classification", ZS_MODEL)
    except Exception:
        return
    label = "Этот текст формулирует математическую теорему"
    added = 0
    for sentence in doc.sentences:
        if added >= 8 or any(a <= sentence.start < b for a, b in covered):
            continue
        text = doc.text[sentence.start:sentence.end]
        if not CUE.search(text):
            continue
        result = classifier(text[:500], candidate_labels=[label, "Это обычный текст"], hypothesis_template="{}")
        scores = dict(zip(result["labels"], result["scores"]))
        if scores.get(label, 0) >= ZS_THRESHOLD:
            facts.add_fragment(id="st", cls="moc:Theorem", start=sentence.start, end=sentence.end,
                               page=sentence.page, method="model", confidence=round(float(scores[label]), 3))
            added += 1


def _confirm_by_links(doc: Doc, statements: list[Fragment]) -> None:
    """Гиперссылка PDF theorem.2.1 на той же странице подтверждает найденный блок."""
    for link in doc.links:
        if not link.target_page:
            continue
        match = LINK_TARGET.search(link.target or "")
        if not match:
            continue
        cls = LINK_CLASS[match.group(1).lower()]
        number = match.group(2)
        for fragment in statements:
            if fragment.cls == cls and fragment.number == number and fragment.page == link.target_page:
                fragment.confidence = max(fragment.confidence, 0.95)


def _after_proof(doc: Doc, facts: Facts, statements: list[Fragment]) -> None:
    """Следствие сразу после доказательства предыдущей теоремы — её следствие."""
    linked = {(rel.subj, rel.obj) for rel in facts.relations if rel.pred == "moc:hasConsequence"}
    ordered = sorted(statements, key=lambda fragment: fragment.start)
    for previous, current in zip(ordered, ordered[1:]):
        if current.cls != "moc:Corollary":
            continue
        if previous.cls not in {"moc:Theorem", "moc:Lemma", "moc:Proposition"}:
            continue
        if (previous.id, current.id) in linked:
            continue
        gap = doc.text[previous.end:current.start].lstrip()
        proof = PROOF.search(gap)
        if proof and proof.start() < 120:
            facts.add(previous.id, "moc:hasConsequence", current.id, method="rule", confidence=0.75)


def _link_statements(doc: Doc, facts: Facts) -> None:
    by_key = {(fragment.cls, fragment.number): fragment for fragment in facts.fragments if fragment.number}
    for fragment in list(facts.fragments):
        if not fragment.id.startswith("st-"):
            continue
        text = doc.text[fragment.start:fragment.end]
        source = FROM.search(text)
        if source and fragment.cls in {"moc:Corollary", "moc:Claim", "moc:Proposition"}:
            origin = by_key.get((GENITIVE.get(source.group(1).lower(), "moc:Theorem"), source.group(2)))
            if origin and origin.id != fragment.id:
                facts.add(origin.id, "moc:hasConsequence", fragment.id, method="rule", confidence=0.9)
        general = GENERAL.search(text)
        if general and fragment.cls == "moc:Theorem":
            other = by_key.get(("moc:Theorem", general.group(1) or general.group(2)))
            if other and other.id != fragment.id:
                facts.add(fragment.id, "moc:generalizes", other.id, method="rule", confidence=0.9)
        special = SPECIAL.search(text)
        if special:
            other = by_key.get(("moc:Theorem", special.group(1) or special.group(2)))
            if other and other.id != fragment.id:
                facts.add(fragment.id, "moc:specializes", other.id, method="rule", confidence=0.9)


def split_formulation(text: str) -> dict:
    """Правила для частей формулировки. Языковая модель вызывается инструментом split_statement."""
    from types import SimpleNamespace
    doc = SimpleNamespace(text=text, formulas=[])
    out = {"assumptions": [], "conditions": [], "conclusion": ""}
    for _kind, _cls, pred, start, end in _parts(doc, 0, len(text)):  # type: ignore[arg-type]
        quote = text[start:end]
        if pred == "moc:hasAssumption":
            out["assumptions"].append(quote)
        elif pred == "moc:hasCondition":
            out["conditions"].append(quote)
        elif pred == "moc:hasConclusion":
            out["conclusion"] = quote
    return out


@tool(name="extract_statements", module="m03", requires=(),
      produces=("moc:Theorem", "moc:Lemma", "moc:Proposition", "moc:Corollary", "moc:Claim",
                "moc:Conjecture", "moc:Hypothesis", "moc:Axiom", "moc:OpenProblem",
                "moc:Assumption", "moc:Condition", "moc:StatementConclusion"),
      author="Шабанов М. Д.")
def extract_statements(doc: Doc, ctx: Context) -> Facts:
    """Находит в статье теоремы, леммы, предложения, следствия, утверждения, гипотезы, аксиомы
    и открытые проблемы: класс, номер, метку и границы формулировки. В формулировке выделяет
    предпосылку, условие и заключение и связывает следствие, обобщение и частный случай."""
    facts = Facts("extract_statements", doc.doc_id)
    matches = _headers(doc)
    statements: list[Fragment] = []
    for index, match in enumerate(matches):
        word = match.group("word").lower()
        nxt = matches[index + 1].start() if index + 1 < len(matches) else None
        end = _body_end(doc, match.end(), nxt)
        if end <= match.start():
            end = match.end()
        number = match.group("num")
        label = match.group("word")
        if number:
            label += " " + number
        if match.group("name"):
            label += f" ({match.group('name')})"
        if match.group("title"):
            label += " " + " ".join(match.group("title").split())
        bold = is_bold(doc, match.start(), match.end())
        statements.append(facts.add_fragment(
            id="st", cls=CLASS[word], start=match.start(), end=end, number=number, label=label,
            page=doc.page_of(match.start()), method="rule", confidence=0.9 if bold else 0.75,
        ))
    _confirm_by_links(doc, statements)
    covered = [(fragment.start, fragment.end) for fragment in statements]
    _headerless(doc, facts, covered)
    statements = [fragment for fragment in facts.fragments if fragment.cls in set(CLASS.values())]
    numbered(statements, "st")
    buckets: dict[str, list[Fragment]] = {"asm": [], "cnd": [], "ccl": []}
    pending = []
    for fragment in statements:
        header = HEAD.search(doc.text, fragment.start, min(fragment.start + 180, fragment.end))
        body = header.end() if header and header.start() == fragment.start else fragment.start
        for kind, cls, pred, start, end in _parts(doc, body, fragment.end):
            if start < fragment.start or end > fragment.end:
                continue
            part = facts.add_fragment(
                id=kind, cls=cls, start=start, end=end, page=fragment.page, method=fragment.method,
                confidence=0.8,
            )
            buckets[kind].append(part)
            pending.append((fragment.id, pred, part))
    numbered(buckets["asm"], "asm")
    numbered(buckets["cnd"], "cnd")
    numbered(buckets["ccl"], "ccl")
    for fragment in statements:
        facts.add(doc.iri, "scilibreco:containsStatement", fragment.id, method=fragment.method,
                  confidence=fragment.confidence)
        paragraph = paragraph_at(doc, fragment.start)
        if paragraph:
            facts.add(fragment.id, "moc:isPartOf", paragraph, method=fragment.method,
                      confidence=fragment.confidence)
    for subj, pred, part in pending:
        facts.add(subj, pred, part.id, method="rule", confidence=0.8)
    _link_statements(doc, facts)
    _after_proof(doc, facts, statements)
    return facts
