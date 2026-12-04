"""Navig8 document finder v2.
Flow: hybrid retrieval over navigation_links -> ONE small-LLM call selects links + extracts parameter values/hints from the conversation
-> deterministic resolver (literal > lookup SQL > Genie fallback > ask user) -> deterministic URL build (url + ?key=value&...)."""
import os, re, time, json
from urllib.parse import urlencode
from datetime import timedelta
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import ChatMessage, ChatMessageRole
from databricks.sdk.service.sql import StatementParameterListItem

SCHEMA = os.environ.get("DOCFINDER_SCHEMA", "dante_classic_stable_catalog.navig8_docfinder")
INDEX = os.environ.get("DOCFINDER_INDEX", f"{SCHEMA}.navigation_links_idx")
LLM = os.environ.get("DOCFINDER_LLM", "databricks-claude-haiku-5-5")
QTYPE = os.environ.get("DOCFINDER_QUERY_TYPE", "HYBRID")
WH = os.environ.get("DATABRICKS_WAREHOUSE_ID", "114b2f7bfa1273b1")
GENIE_TIMEOUT = int(os.environ.get("DOCFINDER_GENIE_TIMEOUT_S", "90"))
TTL = 300
W = WorkspaceClient()
_cache: dict = {}


def _ttl(key, fn):
    v = _cache.get(key)
    if v and time.time() - v[0] < TTL: return v[1]
    r = fn(); _cache[key] = (time.time(), r); return r


def sql(stmt, params=None):
    plist = [StatementParameterListItem(name=k, value=None if v is None else str(v)) for k, v in (params or {}).items() if re.search(rf":{k}\b", stmt)]
    r = W.statement_execution.execute_statement(statement=stmt, warehouse_id=WH, wait_timeout="50s", parameters=plist or None)
    while r.status.state.value in ("PENDING", "RUNNING"):
        time.sleep(1); r = W.statement_execution.get_statement(r.statement_id)
    if r.status.state.value != "SUCCEEDED": raise RuntimeError(str(r.status.error))
    return r.result.data_array if r.result and r.result.data_array else []


def as_list(v):
    """parameters/keywords may be ARRAY<STRING> (JSON list) or a comma-separated string."""
    if v is None: return []
    v = json.loads(v) if isinstance(v, str) and v[:1] in "[\"" else v
    if isinstance(v, str): return [x.strip() for x in v.split(",") if x.strip()]
    return list(v)


# ---------------- catalog + parameter definitions ----------------
def links():
    def load():
        rows = sql(f"SELECT link_id, url, description, to_json(parameters), url_template, to_json(keywords), category FROM {SCHEMA}.navigation_links")
        return {r[0]: dict(link_id=r[0], url=r[1], description=r[2], parameters=as_list(r[3]), url_template=r[4], keywords=as_list(r[5]), category=r[6]) for r in rows}
    return _ttl("links", load)

def param_defs():
    def load():
        rows = sql(f"SELECT param_name, description, value_pattern, to_json(depends_on), resolver_sql, sql_hint_pattern, validate_sql, genie_space_id, genie_question FROM {SCHEMA}.parameter_definitions")
        keys = ("name", "description", "pattern", "depends_on", "resolver_sql", "sql_hint_pattern", "validate_sql", "genie_space_id", "genie_question")
        out = {}
        for r in rows:
            d = dict(zip(keys, r)); d["depends_on"] = as_list(d["depends_on"]); out[d["name"]] = d
        return out
    return _ttl("pdefs", load)

def title_of(desc):
    head = desc.split(":")[0]
    return head if len(head) <= 70 else desc[:67] + "..."


# ---------------- retrieval ----------------
def search(query, k=5):
    r = W.vector_search_indexes.query_index(index_name=INDEX, query_text=query, query_type=QTYPE, num_results=k,
                                            columns=["link_id", "description", "category"])
    return [x[0] for x in (r.result.data_array or [])]


# ---------------- LLM: select links + extract parameter values/hints ----------------
PLAN_SYSTEM = """You help users find internal portal links. You receive: the conversation so far, the current user message, known parameter values, candidate links (each with the parameters its URL needs) and parameter definitions.
Return JSON only:
{"link_ids": ["..."], "params": {"<paramName>": {"value": <string|null>, "hint": <string|null>}}}
Rules:
- link_ids: only links that genuinely answer the request, best first (usually 1-3). Links marked pending were waiting for a missing value from the previous turn: if the user is just supplying that value, choose them. If nothing fits, return [].
- For each parameter needed by the chosen links:
  * value = an identifier the user literally typed for that parameter (e.g. "the id is 123" -> "123"). Copy it exactly. Never invent or transform values.
  * hint = how to look the value up when no literal identifier is given: a name or IMO number for a vessel ("Nordic Dawn"), or a description for others ("latest", "the one that loaded at Fujairah in November").
  * keep hints SHORT. If no specific one is described (or the user says current/latest/most recent/last), use exactly the single word "latest" for parameters that identify an event/record (e.g. a voyage); for a vessel with no name given use null.
  * both null (JSON null, never a sentence explaining that it is missing) if the user said nothing about it in this message (known values from earlier turns are kept automatically).
- Also extract parameters listed in parameter_definitions that a chosen link does not itself need (they are used to look up the ones it does).
- If the user picks one of choices_offered_last_turn ("the first one", "the Gulf Star"), set value to that choice's exact value.
- If the user names a different vessel or id than the known one, extract the new one."""

def plan(message, history, context, candidates, pending, choices):
    defs = param_defs()
    need = topo(sorted({p for c in candidates for p in c["parameters"]}))   # includes parents (e.g. vesselId for a voyageId lookup)
    payload = {"conversation_so_far": history[-4:], "current_message": message, "known_parameter_values": context, "choices_offered_last_turn": choices,
               "candidate_links": [dict(link_id=c["link_id"], description=c["description"], parameters=c["parameters"], pending=c["link_id"] in pending) for c in candidates],
               "parameter_definitions": {p: (defs[p]["description"] if p in defs else "") for p in need}}
    r = W.serving_endpoints.query(name=LLM, max_tokens=500, messages=[ChatMessage(role=ChatMessageRole.SYSTEM, content=PLAN_SYSTEM),
                                                                       ChatMessage(role=ChatMessageRole.USER, content=json.dumps(payload))])
    txt = r.choices[0].message.content
    if isinstance(txt, list): txt = " ".join(b.get("text", "") for b in txt if isinstance(b, dict) and b.get("type") == "text")
    d = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
    return d.get("link_ids", []), d.get("params", {})


# ---------------- deterministic parameter resolution ----------------
def genie_lookup(pd, question):
    sid = pd["genie_space_id"]
    m = W.genie.start_conversation_and_wait(sid, question, timeout=timedelta(seconds=GENIE_TIMEOUT))
    vals = []
    for a in m.attachments or []:
        if a.query:
            res = W.genie.get_message_attachment_query_result(sid, m.conversation_id, m.message_id, a.attachment_id)
            rows = (res.statement_response.result.data_array if res.statement_response and res.statement_response.result else None) or []
            for row in rows:
                for cell in row:
                    if cell and re.fullmatch(pd["pattern"], str(cell)) and str(cell) not in [v[0] for v in vals]:
                        vals.append((str(cell), "Genie result"))
    return vals


def resolve_param(name, ext, context, resolved, text_blob):
    """-> dict(value,label,source,verified) | dict(candidates=[...]) | dict(missing=reason)"""
    pd = param_defs().get(name)
    if not pd: return dict(missing=f"No definition for parameter '{name}'")
    value, hint = (ext or {}).get("value"), (ext or {}).get("hint")
    # 1) literal value typed by the user (must be grounded in the conversation + match the pattern)
    if value and str(value).lower() in text_blob.lower() and re.fullmatch(pd["pattern"], str(value)):
        verified = None
        if pd["validate_sql"]:
            verified = bool(sql(pd["validate_sql"], {"value": value}))
        if not (verified is False and hint):         # a literal that does not exist but came with a name hint -> try the name
            return dict(value=str(value), label=None, source="user", verified=verified)
    # 2) known from earlier turns (unless the user is now giving something new)
    if not hint and name in context: return dict(value=context[name], label=None, source="context", verified=None)
    # 3) deterministic lookup SQL when the hint is simple enough
    h = (hint or "").strip()
    if h and (h.lower() in pd["description"].lower() or len(h) > 120 or re.search(r"user (did not|didn't|has not)|not (named|specified|mentioned)", h, re.I)): h = ""
    sql_ok = pd["resolver_sql"] and (re.fullmatch(pd["sql_hint_pattern"] or ".*", h, re.I) is not None)
    if sql_ok and any(d not in resolved and d not in context for d in pd["depends_on"]):
        return dict(missing=f"{pd['description']} (I also need the {', '.join(d for d in pd['depends_on'] if d not in resolved and d not in context)} first)")
    if pd["resolver_sql"] and sql_ok:
        try:
            rows = sql(pd["resolver_sql"], {"hint": h, **{k: (resolved[k]["value"] if k in resolved else context[k]) for k in pd["depends_on"]}})
        except Exception as e:
            print('resolver_sql failed', name, repr(e)[:200]); rows = []
        if len(rows) == 1: return dict(value=rows[0][0], label=rows[0][1], source="lookup", verified=True)
        if len(rows) > 1: return dict(candidates=[dict(value=r[0], label=r[1]) for r in rows[:6]])
    # 4) Genie fallback for qualified / descriptive hints
    if pd["genie_space_id"] and h and pd["genie_question"]:
        vals = {**{k: v["value"] for k, v in resolved.items()}, "hint": h}
        q = re.sub(r"\{(\w+)\}", lambda m: str(vals.get(m.group(1), m.group(0))), pd["genie_question"])
        try:
            found = genie_lookup(pd, q)
        except Exception as e:
            return dict(missing=f"Genie lookup failed ({type(e).__name__})")
        if len(found) == 1: return dict(value=found[0][0], label=None, source="genie", verified=True)
        if len(found) > 1: return dict(candidates=[dict(value=v, label=l) for v, l in found[:6]])
        return dict(missing=f"No {name} matched \"{h}\"")
    return dict(missing=f"which one? Give me the id, or a name/IMO/description to look it up")


def build_url(link, values):
    if any(p not in values for p in link["parameters"]): return None
    if not link["parameters"]: return link["url"]
    return link["url"] + ("&" if "?" in link["url"] else "?") + urlencode([(p, values[p]) for p in link["parameters"]])


def topo(names):
    defs, out, seen = param_defs(), [], set()
    def visit(n):
        if n in seen: return
        seen.add(n)
        for d in (defs[n]["depends_on"] if n in defs else []): visit(d)
        out.append(n)
    for n in names: visit(n)
    return out


# ---------------- main entry ----------------
def find(message, history=None, context=None, pending=None, choices=None):
    history, context, pending, choices = history or [], dict(context or {}), pending or [], choices or {}
    L = links()
    ids = list(dict.fromkeys([i for i in pending if i in L] + search(message)))
    cands = [L[i] for i in ids if i in L]
    try:
        chosen, ext = plan(message, history, context, cands, pending, choices)
    except Exception:
        chosen, ext = [i for i in ids[:2]], {}
    chosen = [i for i in chosen if i in L]
    blob = " ".join(history[-4:] + [message] + [c["value"] for cs in choices.values() for c in cs])
    need = topo([p for i in chosen for p in L[i]["parameters"]])
    resolved, issues = {}, {}
    for p in need:
        deps = param_defs().get(p, {}).get("depends_on", [])
        r = resolve_param(p, ext.get(p), context, resolved, blob)
        if "value" in r:
            prev = context.get(p)
            resolved[p] = r
            if prev and prev != r["value"]:                      # parent changed -> drop stale dependents
                for q, qd in param_defs().items():
                    if p in qd["depends_on"]: context.pop(q, None)
        else: issues[p] = r
    new_ctx = {**{k: v for k, v in context.items() if k not in issues}, **{k: v["value"] for k, v in resolved.items()}}
    results, wait = [], []
    for i in chosen:
        l = L[i]; vals = {p: new_ctx[p] for p in l["parameters"] if p in new_ctx}
        blocked = {p: issues[p] for p in l["parameters"] if p in issues}
        status = "ready" if not blocked and (url := build_url(l, vals)) else ("ambiguous" if any("candidates" in b for b in blocked.values()) else "needs_input")
        if status != "ready": wait.append(i); url = None
        results.append(dict(link_id=i, title=title_of(l["description"]), description=l["description"], category=l["category"], url=url, status=status,
                            parameters=[dict(name=p, **({k: resolved[p][k] for k in ("value", "label", "source", "verified")} if p in resolved else
                                          ({"value": new_ctx[p], "source": "context"} if p in new_ctx else {})),
                                          **({"candidates": issues[p]["candidates"]} if p in issues and "candidates" in issues[p] else {}),
                                          **({"missing": issues[p]["missing"]} if p in issues and "missing" in issues[p] else {})) for p in l["parameters"]]))
    offered = {p: i["candidates"] for p, i in issues.items() if "candidates" in i}
    return dict(answer=answer_text(results), results=results, context=new_ctx, pending=wait, choices=offered)


def answer_text(results):
    if not results: return "I couldn't find a matching link. Try rephrasing, or name the system/document you need."
    ready = [r for r in results if r["status"] == "ready"]
    parts = []
    if ready: parts.append(f"Best match: {ready[0]['title']}." + (" Other related links below." if len(ready) > 1 else ""))
    for r in results:
        for p in r["parameters"]:
            if p.get("candidates"): parts.append(f"Which {p['name']} did you mean? Pick one below, or tell me the id."); break
            if p.get("missing"): parts.append(f"I need the {p['name']} for \"{r['title']}\" — {p['missing']}."); break
    used = {(p["name"], p.get("value"), p.get("source"), p.get("label"), p.get("verified")) for r in ready for p in r["parameters"] if p.get("value")}
    for n, v, s, lab, ver in sorted(used, key=str):
        txt = f"{n}={v}" + (f" ({lab})" if lab else "") + {"user": " — as you gave it", "context": " — from earlier in the chat", "lookup": " — looked up", "genie": " — found via Genie"}.get(s, "")
        if ver is False: txt += " — ⚠ not found in the master data, please double-check"
        parts.append(txt)
    return "\n".join(parts) if parts else "Here are the closest links."
