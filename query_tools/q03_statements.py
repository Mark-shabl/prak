"""Инструменты запросов варианта 3. Шабанов М. Д.

statements_about читает граф (нужна переменная KG_SPARQL_URL).
split_statement разбирает одну формулировку по запросу агента и не входит в прогон всех статей.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import urllib.parse
import urllib.request

from mathkg.registry import query_tool

STATEMENTS_ABOUT = """
PREFIX moc: <https://w3id.org/mocassinplus/ontology#>
PREFIX scilibreco: <https://scilib.ai/ontology/scilibreco#>
SELECT DISTINCT ?st ?label ?text ?doc ?title
WHERE {
  ?concept a moc:MathematicalConcept ;
           scilibreco:hasName ?cname .
  FILTER(CONTAINS(LCASE(STR(?cname)), "банахов"))
  ?par moc:mentionsConcept ?concept .
  ?st moc:isPartOf ?par ;
      a ?cls ;
      moc:hasText ?text ;
      moc:segmentOf ?doc .
  FILTER(?cls IN (moc:Theorem, moc:Lemma, moc:Proposition, moc:Corollary))
  OPTIONAL { ?st moc:hasLabel ?label }
  OPTIONAL { ?doc scilibreco:hasTitle ?title }
}
LIMIT 20
""".strip()


def sparql_select(query: str) -> list:
    url = os.environ.get("KG_SPARQL_URL")
    if not url:
        raise RuntimeError("не задана переменная окружения KG_SPARQL_URL (точка SPARQL GraphDB)")
    data = urllib.parse.urlencode({"query": query}).encode("utf-8")
    request = urllib.request.Request(
        url, data=data, headers={"Accept": "application/sparql-results+json",
                                 "Content-Type": "application/x-www-form-urlencoded"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    rows = []
    for binding in payload.get("results", {}).get("bindings", []):
        rows.append({key: value.get("value", "") for key, value in binding.items()})
    return rows


@query_tool(name="statements_about", author="Шабанов М. Д.")
def statements_about(concept: str, limit: int = 20) -> list:
    """Теоремы, леммы, предложения и следствия набора, в абзаце которых упоминается понятие."""
    safe = concept.lower().replace('"', "")
    query = STATEMENTS_ABOUT.replace('"банахов"', '"' + safe + '"')
    query = re.sub(r"LIMIT\s+\d+", f"LIMIT {int(limit)}", query)
    return sparql_select(query)


def _split_formulation():
    name = "student_m03_statements"
    if name not in sys.modules:
        path = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "modules", "m03_statements.py"))
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name].split_formulation


def _quotes(value, source: str) -> list[str]:
    """Цитата годится, только если это целая подстрока текста, а не набор букв."""
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    kept = []
    for item in value:
        if not isinstance(item, str):
            continue
        quote = " ".join(item.split())
        if len(quote) >= 12 and quote in " ".join(source.split()):
            kept.append(quote)
    return kept


def _verified(payload: dict, source: str) -> dict:
    conclusion = payload.get("conclusion") or ""
    conclusions = _quotes(conclusion, source)
    return {
        "assumptions": _quotes(payload.get("assumptions"), source),
        "conditions": _quotes(payload.get("conditions"), source),
        "conclusion": conclusions[0] if conclusions else "",
        "method": "llm",
    }


@query_tool(name="split_statement", author="Шабанов М. Д.")
def split_statement(doc_id: str, statement_id: str) -> dict:
    """Делит формулировку утверждения на предпосылки, условия и заключение.
    Каждая цитата обязана встречаться в тексте утверждения, иначе она отбрасывается."""
    from mathkg.base import read_doc
    from mathkg.pipeline import load_facts

    base_dir = os.environ.get("KG_BASE_DIR")
    facts_dir = os.environ.get("KG_FACTS_DIR")
    if not base_dir or not facts_dir:
        raise RuntimeError("нужны KG_BASE_DIR и KG_FACTS_DIR")
    doc = read_doc(base_dir, doc_id)
    facts = load_facts(facts_dir, "extract_statements", doc_id)
    fragment = next((item for item in (facts.fragments if facts else []) if item.id == statement_id), None)
    if fragment is None:
        raise KeyError(f"в статье {doc_id} нет утверждения {statement_id}")
    source = doc.text[fragment.start:fragment.end]
    rules = _split_formulation()(source)
    if rules["assumptions"] or rules["conditions"] or rules["conclusion"]:
        rules["method"] = "rule"
        rules["doc_id"] = doc_id
        rules["statement_id"] = statement_id
        return rules
    try:
        from mathkg.models import generate
        raw = generate([[
            {"role": "system", "content": "Верни только JSON с ключами assumptions, conditions, conclusion. Значения — дословные цитаты из текста."},
            {"role": "user", "content": source[:1500]},
        ]], max_new_tokens=256)[0]
        raw = raw[raw.find("{"):raw.rfind("}") + 1]
        result = _verified(json.loads(raw), source)
    except Exception:
        result = {"assumptions": [], "conditions": [], "conclusion": "", "method": "rule"}
    result["doc_id"] = doc_id
    result["statement_id"] = statement_id
    return result
