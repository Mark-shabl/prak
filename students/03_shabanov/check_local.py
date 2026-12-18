"""Локальная проверка модуля 3 без тестового набора группы.

Запуск из корня репозитория:

    py -3 students/03_shabanov/check_local.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mathkg.model import Context, Doc, Formula, Span  # noqa: E402


def article(paragraphs: list[str], formulas: tuple[int, ...] = ()) -> Doc:
    pieces, paras, pos = [], [], 0
    for index, text in enumerate(paragraphs):
        paras.append(Span(pos, pos + len(text), page=1))
        pieces.append(text)
        pos += len(text)
        if index + 1 < len(paragraphs):
            pieces.append("\n\n")
            pos += 2
    full = "".join(pieces)
    forms = []
    for number, index in enumerate(formulas):
        paragraph = paras[index]
        forms.append(Formula(i=number, start=paragraph.start, end=paragraph.end, page=1,
                             bbox=[0, 0, 10, 10], text=paragraphs[index]))
    return Doc(doc_id="LOCAL", lang="ru", text=full, paragraphs=paras,
               pages=[Span(0, len(full), page=1)], formulas=forms)


def load():
    path = ROOT / "modules" / "m03_statements.py"
    spec = importlib.util.spec_from_file_location("student_m03_statements", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["student_m03_statements"] = module
    spec.loader.exec_module(module)
    return module.extract_statements


def main() -> None:
    extract = load()
    doc = article([
        "Theorem 3.1 implies that the norm is differentiable.",
        "Теорема 2.1 (Банах). Пусть X — рефлексивное банахово пространство. Если норма непрерывна, то норма дифференцируема.",
        "В этом разделе сформулирован результат. Лемма 4. Пусть Y полно. Тогда Y банахово.",
        "Проблема 1. Описать все такие пространства.",
        "Гипотеза 1. Всякое рефлексивное пространство обладает свойством Радона — Никодима.",
        "Conjecture 2. The norm is smooth.",
        "Следствие 2.2. Это следствие из теоремы 2.1.",
        "Corollary 9. This statement is of Theorem 2.1.",
        "Теорема 6. Пусть A конечно.",
        "Доказательство. Очевидно из определения.",
        "Следствие 6.1. Множество A ограничено.",
        "Теорема 5. Она обобщает теорему 2.1.",
        "Лемма 2. Этот результат является частным случаем теоремы 5.",
        "Вопрос 3. Верно ли это для бесконечных графов?",
        "Question 2. Is the embedding compact?",
        "Theorem A. Every reflexive space has a separable dual.",
        "Утверждение 4 следует из леммы 1 и не является новым блоком.",
        "Теорема 3. Пусть система задана. Если матрица P положительно определена,",
        "V(x) = x^T P x",
        "то система стабилизируема.",
    ], formulas=(14,))
    facts = extract(doc, Context(doc))
    by_num = {(item.cls, item.number): item for item in facts.fragments if item.id.startswith("st-")}
    text = {item.id: doc.text[item.start:item.end] for item in facts.fragments}

    assert ("moc:Theorem", "3.1") not in by_num, "ссылка Theorem 3.1 implies принята за заголовок"
    assert ("moc:Claim", "4") not in by_num, "фраза «Утверждение 4 следует» принята за заголовок"
    theorem = by_num[("moc:Theorem", "2.1")]
    assert theorem.label == "Теорема 2.1 (Банах)"
    assert not str(theorem.number).endswith(".")
    assert theorem.id.startswith("st-")
    parts = {rel.pred: text[rel.obj] for rel in facts.relations if rel.subj == theorem.id and rel.pred.startswith("moc:has")}
    assert parts["moc:hasAssumption"].startswith("Пусть X")
    assert parts["moc:hasCondition"].startswith("Если норма")
    assert parts["moc:hasConclusion"].startswith("то норма")
    assert ("moc:Lemma", "4") in by_num
    assert by_num[("moc:OpenProblem", "1")].cls == "moc:OpenProblem"
    assert by_num[("moc:Hypothesis", "1")].cls == "moc:Hypothesis"
    assert by_num[("moc:Conjecture", "2")].cls == "moc:Conjecture"
    assert by_num[("moc:OpenProblem", "3")].cls == "moc:OpenProblem"
    assert by_num[("moc:OpenProblem", "2")].label.startswith("Question")
    assert by_num[("moc:Theorem", "A")].number == "A"
    links = {(rel.subj, rel.pred, rel.obj) for rel in facts.relations}
    assert (theorem.id, "moc:hasConsequence", by_num[("moc:Corollary", "2.2")].id) in links
    assert (theorem.id, "moc:hasConsequence", by_num[("moc:Corollary", "9")].id) in links
    theorem6 = by_num[("moc:Theorem", "6")]
    assert (theorem6.id, "moc:hasConsequence", by_num[("moc:Corollary", "6.1")].id) in links
    assert (by_num[("moc:Theorem", "5")].id, "moc:generalizes", theorem.id) in links
    assert (by_num[("moc:Lemma", "2")].id, "moc:specializes", by_num[("moc:Theorem", "5")].id) in links
    fuzzy = by_num[("moc:Theorem", "3")]
    assert "стабилизируема" in text[fuzzy.id]
    assert any(rel.pred == "moc:isPartOf" and rel.obj.startswith("p-") for rel in facts.relations)
    print("локальная проверка модуля 3 прошла")
    print(f"утверждений: {len(by_num)}")


if __name__ == "__main__":
    main()
