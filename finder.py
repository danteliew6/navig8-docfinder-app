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
    t = re.split(r":|\. |, | with | including | for a | for the | per ", desc, maxsplit=1)[0].strip()
    t = t if 6 <= len(t) <= 60 else desc[:60].rsplit(" ", 1)[0]
    return t[0].upper() + t[1:]


# ---------------- retrieval ----------------
def search(query, k=5):
    r = W.vector_search_indexes.query_index(index_name=INDEX, query_text=query, query_type=QTYPE, num_results=k,
                                            columns=["link_id", "description", "category"])
    return [x[0] for x in (r.result.data_array or [])]


# ---------------- LLM: select links + extract parameter values/hints ----------------
PLAN_SYSTEM = """You are the brain of Navig8's internal portal assistant. You receive: recent conversation, the current user message, known parameter values, candidate portal links (each with the URL parameters it needs; some flagged previous/pending) and parameter definitions.
Return JSON only:
{"intent": "find_link" | "data_question" | "other",
 "link_ids": ["..."],
 "params": {"<paramName>": {"value": <string|null>, "hint": <string|null>}},
 "data_question": <string|null>, "reply": <string|null>}
INTENT
- find_link: the user wants a portal page/document/link.
- data_question: the user asks a factual question about vessel or voyage DATA (e.g. "what other vessel ids are there", "which vessels loaded at Fujairah", "how many voyages does V0006 have"). Set data_question to a self-contained rewrite (use known values from context; say "show at most 10 rows" unless they asked for all).
- other: greetings, thanks, or out-of-scope. Set reply to a short helpful answer that mentions what you can do (find portal links for vessels/voyages; look up vessel and voyage ids).
FOLLOW-UPS: short messages like "what about vessel 200", "and for Gulf Star", "same for the next one" mean: keep the links flagged previous and change only the parameter the user mentions. Do NOT switch to a different link just because the new message is short.
LINKS
- link_ids: only links that genuinely answer the request, best first (usually 1-3). Links flagged pending were waiting for a missing value: if the user is just supplying it, choose them. Otherwise [].
PARAMETERS (for every parameter needed by the chosen links, plus parent parameters listed in parameter_definitions that are used to look them up)
- value = an identifier the user literally typed AS THAT PARAMETER'S ID (e.g. "the id is 123", "vessel id V0006", "voyage VOY-2026-0017"). Copy it exactly. Never invent or transform values.
- An IMO number is NOT a vesselId: "imo 111" or "IMO 9402818" goes in hint as "IMO 111" (value null). Likewise a vessel name goes in hint.
- hint = short description to look the value up: a vessel name / "IMO 9402818", or for records "latest" (use exactly this word for current/latest/most recent/last or when no specific one is described) or a short description ("loading at Fujairah in November"). Vessel with nothing said: null.
- both null (JSON null, never a sentence explaining it is missing) if the user said nothing about it in this message (known values from earlier turns are kept automatically).
- If the user picks one of choices_offered_last_turn ("the first one", "the Gulf Star"), set value to that choice's exact value.
- If the user names a different vessel or id than the known one, extract the new one."""

def plan(message, history, context, candidates, pending, choices, previous):
    defs = param_defs()
    need = topo(sorted({p for c in candidates for p in c["parameters"]}))   # includes parents (e.g. vesselId for a voyageId lookup)
    payload = {"conversation_so_far": history[-4:], "current_message": message, "known_parameter_values": context, "choices_offered_last_turn": choices,
               "candidate_links": [dict(link_id=c["link_id"], description=c["description"], parameters=c["parameters"],
                                        flag=("pending" if c["link_id"] in pending else "previous" if c["link_id"] in previous else None)) for c in candidates],
               "parameter_definitions": {p: (defs[p]["description"] if p in defs else "") for p in need}}
    r = W.serving_endpoints.query(name=LLM, max_tokens=600, messages=[ChatMessage(role=ChatMessageRole.SYSTEM, content=PLAN_SYSTEM),
                                                                       ChatMessage(role=ChatMessageRole.USER, content=json.dumps(payload))])
    txt = r.choices[0].message.content
    if isinstance(txt, list): txt = " ".join(b.get("text", "") for b in txt if isinstance(b, dict) and b.get("type") == "text")
    return json.loads(re.search(r"\{.*\}", txt, re.S).group(0))


def genie_ask(question):
    """Free-form data question over the vessel/voyage Genie space -> dict(text, columns, rows)."""
    sid = next((d["genie_space_id"] for d in param_defs().values() if d["genie_space_id"]), None)
    if not sid: return dict(text="I can't answer data questions yet (no Genie space configured).", columns=[], rows=[])
    m = W.genie.start_conversation_and_wait(sid, question, timeout=timedelta(seconds=GENIE_TIMEOUT))
    out = dict(text="", columns=[], rows=[], sql=None)
    for a in m.attachments or []:
        if a.text and a.text.content: out["text"] = a.text.content
        if a.query:
            out["sql"] = a.query.query
            res = W.genie.get_message_attachment_query_result(sid, m.conversation_id, m.message_id, a.attachment_id)
            sr = res.statement_response
            if sr and sr.manifest and sr.manifest.schema:
                out["columns"] = [c.name for c in sr.manifest.schema.columns]
                out["rows"] = (sr.result.data_array if sr.result and sr.result.data_array else [])[:15]
    return out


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
    if h and re.fullmatch(r"(?i)(imo\s*[:#]?\s*)?[A-Za-z0-9_-]*\d[A-Za-z0-9_-]*", h):
        return dict(missing=f"no {name} found for \"{h}\" in the master data — please check the number")   # identifiers must match exactly; never fuzzy-match via Genie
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


HELP = "I can find portal links for a vessel or voyage (e.g. \"crew list for Gulf Star\", \"voyage details for V0006\") and look up vessel/voyage ids (e.g. \"which vessels loaded at Fujairah?\")."

# ---------------- main entry ----------------
def find(message, history=None, context=None, pending=None, choices=None, last_links=None):
    history, context, pending, choices, last_links = history or [], dict(context or {}), pending or [], choices or {}, last_links or []
    L = links()
    ids = list(dict.fromkeys([i for i in pending + last_links if i in L] + search(message)))
    cands = [L[i] for i in ids if i in L]
    try:
        d = plan(message, history, context, cands, pending, choices, last_links)
    except Exception as e:
        print("plan failed", repr(e)[:200]); d = {"intent": "find_link", "link_ids": ids[:2], "params": {}}
    keep = dict(context=context, pending=pending, choices={}, last_links=last_links)
    if d.get("intent") == "other" or d.get("intent") == "data_question" and not d.get("data_question"):
        return dict(answer=d.get("reply") or HELP, results=[], **keep)
    if d.get("intent") == "data_question":
        try: data = genie_ask(d["data_question"])
        except Exception as e: data = dict(text=f"Genie couldn't answer that ({type(e).__name__}).", columns=[], rows=[])
        return dict(answer=(f"Here are the results ({len(data['rows'])} row{'s' if len(data['rows']) != 1 else ''} shown)." if data["rows"] else data["text"] or "No matching data."), results=[], data=data, **keep)
    chosen, ext = [i for i in d.get("link_ids", []) if i in L], d.get("params", {})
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
    return dict(answer=answer_text(results), results=results, context=new_ctx, pending=wait, choices=offered, last_links=chosen)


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


# =====================================================================================
# Genie-native mode: ONE Genie conversation does intent, vessel/voyage lookup, search (find_links UC function) and data questions.
# Conversation history lives in Genie (conversation_id). The app only renders results; URLs are accepted only from find_links output.
# =====================================================================================
MODE = os.environ.get("DOCFINDER_MODE", "fast")
GENIE_TURN_TIMEOUT = int(os.environ.get("DOCFINDER_GENIE_TURN_TIMEOUT_S", "120"))
REL_WINDOW, MAX_LINKS = 0.06, 3


def genie_space_id():
    return os.environ.get("DOCFINDER_GENIE_SPACE") or next((d["genie_space_id"] for d in param_defs().values() if d["genie_space_id"]), None)


def genie_turn(message, conversation_id=None):
    sid = genie_space_id()
    w = (W.genie.create_message(sid, conversation_id, message).response if conversation_id else W.genie.start_conversation(sid, message).response)
    cid, mid = w.conversation_id, w.message_id
    deadline = time.time() + GENIE_TURN_TIMEOUT
    while True:
        m = W.genie.get_message(sid, cid, mid)
        if m.status.value in ("COMPLETED", "FAILED", "CANCELLED"): break
        if time.time() > deadline: raise TimeoutError("genie turn timed out")
        time.sleep(2)
    if m.status.value != "COMPLETED": raise RuntimeError(f"genie {m.status.value}: {(m.error.error if m.error else '')[:400]}")
    out = dict(conversation_id=cid, text=None, sql=None, columns=[], rows=[])
    for a in m.attachments or []:
        if a.text and a.text.content: out["text"] = a.text.content
        if a.query:
            out["sql"] = a.query.query or ""
            sr = W.genie.get_message_attachment_query_result(sid, cid, mid, a.attachment_id).statement_response
            if sr and sr.manifest and sr.manifest.schema:
                out["columns"] = [c.name for c in sr.manifest.schema.columns]
                out["rows"] = (sr.result.data_array if sr.result and sr.result.data_array else [])[:50]
    return out


REFUSAL = re.compile(r"can.?t answer|cannot answer|not available|unavailable|don.?t have|do not have|isn.?t available|no function", re.I)

def genie_find(message, conversation_id=None):
    g = genie_turn(message, conversation_id)
    if not g["sql"] and not g["rows"] and REFUSAL.search(g["text"] or ""):      # long threads occasionally make Genie "forget" its function: nudge once
        g = genie_turn(f"{message}\n\n(This is a request for a portal link or process: call the find_links function and return its rows.)", g["conversation_id"])
        if not g["sql"] and REFUSAL.search(g["text"] or ""): raise RuntimeError("genie refused twice")   # -> pipeline fallback in handle()
    base = dict(conversation_id=g["conversation_id"], mode="genie", context={}, pending=[], choices={}, last_links=[])
    cols, rows = g["columns"], [dict(zip(g["columns"], r)) for r in g["rows"]]
    trusted = bool(g["sql"]) and "find_links" in g["sql"].lower() and {"link_id", "url", "status"} <= set(cols)   # URLs only from the registered function
    if not trusted:
        if rows:
            return dict(answer=f"Here are the results ({min(len(rows), 15)} row{'s' if len(rows) != 1 else ''} shown).", results=[],
                        data=dict(columns=cols, rows=g["rows"][:15], text=None), **base)
        return dict(answer=g["text"] or "I couldn't find anything for that.", results=[], **base)
    by_link, order = {}, []
    for r in rows:
        if r["link_id"] not in by_link: by_link[r["link_id"]] = []; order.append(r["link_id"])
        by_link[r["link_id"]].append(r)
    rel = lambda lid: float(by_link[lid][0].get("relevance") or 0)
    top = max((rel(l) for l in order), default=0)
    keep = [l for l in order if rel(l) >= top - REL_WINDOW][:MAX_LINKS]
    results, ctx = [], {}
    for lid in keep:
        rs = by_link[lid]; first = rs[0]; vessels = {r["vessel_id"]: r["vessel_name"] for r in rs if r.get("vessel_id")}
        params = []
        if len(vessels) > 1:
            status, url = "ambiguous", None
            params.append(dict(name="vesselId", candidates=[dict(value=v, label=n or v) for v, n in list(vessels.items())[:6]]))
        else:
            status = "ready" if first["status"] == "ready" else "needs_input"; url = first["url"] if status == "ready" else None
            if first.get("vessel_id"):
                params.append(dict(name="vesselId", value=first["vessel_id"], label=first.get("vessel_name"), source="genie", verified=False if "not found" in (first.get("note") or "") else True))
                ctx["vesselId"] = first["vessel_id"]
            if first.get("voyage_id_used"):
                params.append(dict(name="voyageId", value=first["voyage_id_used"], source="genie", verified=True)); ctx["voyageId"] = first["voyage_id_used"]
            if status == "needs_input": params.append(dict(name="vesselId", missing=first["status"].replace("needs_input: ", "")))
        results.append(dict(link_id=lid, title=title_of(first["description"]), description=first["description"], category=first["category"],
                            url=url, status=status, parameters=params, note=first.get("note") or None))
    base.update(context=ctx, last_links=keep, pending=[r["link_id"] for r in results if r["status"] != "ready"])
    ready = [r for r in results if r["status"] == "ready"]
    parts = []
    if ready: parts.append(f"Best match: {ready[0]['title']}." + (" Related links below." if len(ready) > 1 else ""))
    for r in results:
        if r["status"] == "ambiguous": parts.append("Several vessels match — which one did you mean? Pick one below."); break
        if r["status"] == "needs_input": parts.append(f"For \"{r['title']}\": {r['parameters'][-1].get('missing', 'more input needed')}."); break
    for r in ready[:1]:
        for n in [r["note"]] if r.get("note") else []: parts.append(f"Note: {n}")
    return dict(answer="\n".join(parts) or "Here are the closest links.", results=results, **base)


def handle(message, history=None, context=None, pending=None, choices=None, last_links=None, conversation_id=None, mode=None):
    m = mode or MODE
    if m == "fast":
        return handle_v3(message, conversation_id, context, last_links)
    if m == "genie":
        try: return genie_find(message, conversation_id)
        except Exception as e:
            print("genie mode failed, falling back:", repr(e)[:300])
            r = find(message, history, context, pending, choices, last_links); r["mode"] = "pipeline-fallback"; r["conversation_id"] = None; return r
    r = find(message, history, context, pending, choices, last_links); r["mode"] = "pipeline"; r["conversation_id"] = conversation_id; return r


# =====================================================================================
# v3 — INVERTED ARCHITECTURE: the app routes, Genie escalates.
# Fast path = one deterministic SQL call (pattern index + entity dictionary), ~1.2s.
# Genie is reserved for data questions and phrasings the index does not recognise.
# =====================================================================================
FN = os.environ.get("DOCFINDER_FN", f"{SCHEMA}.find_links_v2")
CONF_MIN = float(os.environ.get("DOCFINDER_CONF_MIN", "10"))

# Aggregate/analytical phrasing -> always a data question, whatever the link score says.
AGG = re.compile(r"\b(how many|how much|count|number of|list all|all the|which \w+s|what other|other \w+s\b|"
                 r"average|avg|total|sum of|highest|lowest|largest|smallest|most|least|top \d|bottom \d|"
                 r"compare|breakdown|trend over|per (month|year|vessel|fleet)|group(ed)? by|sorted by|"
                 r"are there|do we have|how long)\b", re.I)


COLS = ("link_id", "title", "description", "category", "url", "status", "confidence", "vessel_id",
        "vessel_name", "voyage_id_used", "note")
SEL = "SELECT link_id, title, description, category, url, status, confidence, vessel_id, vessel_name, voyage_id_used, note FROM"


def match_links(message, ctx_vessel=None):
    """Deterministic retrieval + parameter resolution + URL build. No LLM, no embeddings."""
    cv = "NULL" if not ctx_vessel else json.dumps(ctx_vessel)
    rows = sql(f"{SEL} {FN}({json.dumps(message)}, {cv})")
    return [dict(zip(COLS, r), **{"confidence": float(r[6] or 0)}) for r in rows]


def carry_links(link_ids, message, ctx_vessel=None):
    """Follow-up path: re-point the previous turn's links at a newly named vessel/voyage."""
    arr = "array(" + ",".join(json.dumps(i) for i in link_ids) + ")"
    cv = "NULL" if not ctx_vessel else json.dumps(ctx_vessel)
    rows = sql(f"{SEL} {SCHEMA}.build_links({arr}, {json.dumps(message)}, {cv})")
    return [dict(zip(COLS, r), **{"confidence": float(r[6] or 0)}) for r in rows]


def route(message, hits):
    """-> 'links' | 'data'. Deterministic and offline-testable."""
    if AGG.search(message or ""): return "data"
    return "links" if hits and hits[0]["confidence"] >= CONF_MIN else "data"


def handle_v3(message, conversation_id=None, context=None, last_links=None):
    """Fast path first; escalate to Genie only when the index is unsure or the question is analytical."""
    context, last_links = dict(context or {}), last_links or []
    t0 = time.time()
    agg = bool(AGG.search(message or ""))
    hits = [] if agg else match_links(message, context.get("vesselId"))   # skip SQL entirely for obvious aggregates
    carried = False
    if not agg and not (hits and hits[0]["confidence"] >= CONF_MIN) and last_links:
        # topic unchanged, only the vessel/voyage moved ("what about vessel V0010")
        alt = carry_links(last_links, message, context.get("vesselId"))
        if alt and alt[0]["vessel_id"] and alt[0]["vessel_id"] != context.get("vesselId"):
            hits, carried = alt, True
    if carried or route(message, hits) == "links":
        results, ctx = [], {}
        for h in hits:
            params = []
            if h["vessel_id"]:
                params.append(dict(name="vesselId", value=h["vessel_id"], label=h["vessel_name"], source="index",
                                   verified="not in master data" not in (h["note"] or "")))
                ctx["vesselId"] = h["vessel_id"]
            if h["voyage_id_used"]:
                params.append(dict(name="voyageId", value=h["voyage_id_used"], source="index", verified=True))
                ctx["voyageId"] = h["voyage_id_used"]
            if h["status"].startswith("needs_input"):
                params.append(dict(name="vesselId", missing=h["status"].replace("needs_input: ", "")))
            results.append(dict(link_id=h["link_id"], title=h["title"], description=h["description"],
                                category=h["category"], url=h["url"], note=h["note"] or None,
                                status="ready" if h["status"] == "ready" else "needs_input",
                                confidence=round(h["confidence"], 1), parameters=params))
        ready = [r for r in results if r["status"] == "ready"]
        parts = []
        if ready: parts.append(f"Best match: {ready[0]['title']}." + (" Related links below." if len(ready) > 1 else ""))
        for r in results:
            if r["status"] == "needs_input":
                parts.append(f"For \"{r['title']}\": {r['parameters'][-1].get('missing','more input needed')}."); break
        if ready and ready[0].get("note"): parts.append(f"Note: {ready[0]['note']}")
        return dict(answer="\n".join(parts) or "Here are the closest links.", results=results, mode="fast",
                    context={**context, **ctx}, conversation_id=conversation_id, latency_s=round(time.time() - t0, 2),
                    routed="links", last_links=[r["link_id"] for r in results])
    # ---- escalate: data question, or wording the index did not recognise ----
    try:
        r = genie_find(message, conversation_id)
        r["mode"] = "genie"; r["routed"] = "data"; r["latency_s"] = round(time.time() - t0, 2)
        r["context"] = {**context, **(r.get("context") or {})}
        return r
    except Exception as e:
        print("genie escalation failed:", repr(e)[:200])
        best = hits[0]["title"] if hits else None
        return dict(answer=("I couldn't answer that one." + (f" Closest link: {best}." if best else "")),
                    results=[], mode="escalation-failed", context=context, conversation_id=conversation_id,
                    latency_s=round(time.time() - t0, 2), routed="data")
