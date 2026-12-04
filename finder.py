"""Navig8 doc-link finder: retrieve (hybrid VS) -> resolve vessel -> render dynamic URL deterministically -> compose."""
import os, re, time, difflib, json
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import ChatMessage, ChatMessageRole

SCHEMA = os.environ.get("DOCFINDER_SCHEMA", "dante_classic_stable_catalog.navig8_docfinder")
INDEX = os.environ.get("DOCFINDER_INDEX", f"{SCHEMA}.doc_links_idx")
LLM = os.environ.get("DOCFINDER_LLM", "databricks-claude-haiku-5-5")
QTYPE = os.environ.get("DOCFINDER_QUERY_TYPE", "HYBRID")
WH = os.environ.get("DATABRICKS_WAREHOUSE_ID", "114b2f7bfa1273b1")
TTL = 300
W = WorkspaceClient()
_cache: dict = {}


def _ttl(key, fn):
    v = _cache.get(key)
    if v and time.time() - v[0] < TTL: return v[1]
    r = fn(); _cache[key] = (time.time(), r); return r


def sql(stmt):
    r = W.statement_execution.execute_statement(statement=stmt, warehouse_id=WH, wait_timeout="50s")
    while r.status.state.value in ("PENDING", "RUNNING"):
        time.sleep(1); r = W.statement_execution.get_statement(r.statement_id)
    if r.status.state.value != "SUCCEEDED": raise RuntimeError(str(r.status.error))
    return r.result.data_array if r.result and r.result.data_array else []


# ---------- catalog / vessels / param registry (cached; refreshed every 5 min) ----------
def vessels():
    return _ttl("vessels", lambda: [dict(zip(("vessel_id", "imo", "name", "type", "fleet"), r)) for r in
            sql(f"SELECT vessel_id, imo, vessel_name, vessel_type, fleet FROM {SCHEMA}.vessels")])

def link_meta():
    return _ttl("links", lambda: {r[0]: dict(link_id=r[0], url_template=r[1], scope=r[2], required_params=json.loads(r[3] or "[]"))
            for r in sql(f"SELECT link_id, url_template, scope, to_json(required_params) FROM {SCHEMA}.doc_links WHERE is_active")})

def param_registry():
    return _ttl("params", lambda: {r[0]: dict(table=r[1], key=r[2], col=r[3]) for r in
            sql(f"SELECT param_name, source_table, key_column, value_column FROM {SCHEMA}.link_param_sources")})


def vessel_params(vessel_id):
    """One SQL round-trip per vessel (UNION over registered sources); cached."""
    def load():
        reg = param_registry()
        if not re.fullmatch(r"V\d+", vessel_id): raise ValueError("bad vessel id")
        u = " UNION ALL ".join(f"SELECT '{p}' AS p, CAST({s['col']} AS STRING) AS v FROM {s['table']} WHERE {s['key']} = '{vessel_id}'"
                               for p, s in reg.items())
        return {p: v for p, v in sql(u)}
    return _ttl(("vp", vessel_id), load)


# ---------- vessel resolution (deterministic: IMO regex, then name containment, then fuzzy) ----------
def _norm(s): return re.sub(r"[^a-z0-9 ]", "", s.lower().replace("navig8", "")).strip()

def resolve_vessel(text):
    vs = vessels()
    m = re.search(r"\b(9\d{6})\b", text)
    if m:
        for v in vs:
            if v["imo"] == m.group(1): return v, text.replace(m.group(1), " "), []
    t = _norm(text)
    hits = [v for v in vs if _norm(v["name"]) and _norm(v["name"]) in t]
    if len(hits) == 1:
        v = hits[0]; rest = re.sub(re.escape(_norm(v["name"])), " ", t); rest = re.sub(r"\bnavig8\b", " ", rest, flags=re.I)
        return v, rest, []
    if len(hits) > 1: return None, text, hits[:5]
    toks = t.split(); cands = {}
    for i in range(len(toks) - 1):
        bg = f"{toks[i]} {toks[i+1]}"
        for v in vs:
            r = difflib.SequenceMatcher(None, bg, _norm(v["name"])).ratio()
            if r >= 0.85: cands[v["vessel_id"]] = (r, v)
    best = sorted(cands.values(), key=lambda x: -x[0])
    if len(best) == 1 or (best and best[0][0] - best[1][0] > .05): return best[0][1], text, []
    return None, text, [b[1] for b in best[:5]]


# ---------- retrieval ----------
def search(query, k=6):
    r = W.vector_search_indexes.query_index(index_name=INDEX, query_text=query, query_type=QTYPE, num_results=k,
        columns=["link_id", "title", "description", "category", "scope", "keywords_text"])
    cols = [c.name for c in r.manifest.columns]
    rows = [dict(zip(cols, x)) for x in (r.result.data_array or [])]
    if not rows: return []
    top = float(rows[0]["score"])
    return rows[:5]   # hybrid scores are rank-normalised (RRF) so no absolute cut-off; the LLM step picks the relevant ones


def render(template, params):
    return re.sub(r"\{(\w+)\}", lambda m: params.get(m.group(1), m.group(0)), template)


def find(message, vessel_id=None, history=None):
    vs = {v["vessel_id"]: v for v in vessels()}
    vessel, rest, ambiguous = resolve_vessel(message)
    if vessel is None and vessel_id in vs: vessel = vs[vessel_id]          # sticky vessel from conversation
    query = (rest or message).strip() or message
    hits = search(query)
    meta = link_meta()
    params = vessel_params(vessel["vessel_id"]) if vessel else {}
    out = []
    for h in hits:
        m = meta[h["link_id"]]
        missing = [p for p in m["required_params"] if p not in params]
        out.append(dict(link_id=h["link_id"], title=h["title"], description=h["description"], category=h["category"],
                        scope=m["scope"], needs_vessel=bool(m["required_params"]) and vessel is None,
                        url=None if missing else render(m["url_template"], params),
                        score=round(float(h["score"]), 3)))
    return dict(vessel=vessel, ambiguous=ambiguous, results=out, query=query)


SYSTEM = ("You are Navig8's internal document-finder. You get ranked search results (URLs already resolved by the system). "
          "Pick ONLY the results that genuinely answer the request (usually 1-3; best first). Respond with JSON only: "
          '{"answer": "1-2 short sentences naming the best link by its title (never mention link ids) and why", "link_ids": ["L001", ...]}. '
          "Never invent URLs. If a chosen result has needs_vessel=true and no vessel is known, the answer must ask which vessel (name or IMO). "
          "If ambiguous_vessels is non-empty, ask the user to pick one. If nothing fits, return an empty link_ids and say so.")

def compose(message, found):
    """Returns (answer, results). One small-LLM call acts as relevance filter + answer writer; falls back to top-2."""
    res = found["results"]
    try:
        payload = json.dumps({"request": message, "vessel": found["vessel"] and found["vessel"]["name"],
                              "ambiguous_vessels": [v["name"] for v in found["ambiguous"]],
                              "results": [{k: r[k] for k in ("link_id", "title", "description", "needs_vessel")} for r in res]})
        r = W.serving_endpoints.query(name=LLM, max_tokens=300, messages=[
            ChatMessage(role=ChatMessageRole.SYSTEM, content=SYSTEM), ChatMessage(role=ChatMessageRole.USER, content=payload)])
        txt = r.choices[0].message.content
        if isinstance(txt, list): txt = " ".join(b.get("text", "") for b in txt if isinstance(b, dict) and b.get("type") == "text")
        d = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
        keep = [x for x in res if x["link_id"] in d.get("link_ids", [])]
        keep.sort(key=lambda x: d["link_ids"].index(x["link_id"]))
        return d["answer"], keep
    except Exception:
        return "Here are the most relevant links.", res[:2]
