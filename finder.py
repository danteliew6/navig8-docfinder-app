"""Navig8 Document Finder — single path.

Every turn:
  1.  route()       deterministic: aggregate-phrase veto, else the index's own confidence score
  2a. fast path     find_links_v2 / build_links — pure SQL over a curated term index + entity dictionary
  2b. escalation    Genie — data questions, and phrasings the index does not recognise

No LLM and no embeddings on the fast path. URLs are built in SQL from navigation_links.url plus
its `parameters` column, never written by a model.

Nothing here knows what a vessel or a port is. Parameters are whatever param_config declares;
this layer just carries a name->value map in and out.
"""
import os, re, time, json
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementParameterListItem

SCHEMA = os.environ.get("DOCFINDER_SCHEMA", "dante_classic_stable_catalog.navig8_docfinder")
FN = os.environ.get("DOCFINDER_FN", f"{SCHEMA}.find_links_v2")
FN_CARRY = os.environ.get("DOCFINDER_FN_CARRY", f"{SCHEMA}.build_links")
GENIE_SPACE = os.environ.get("DOCFINDER_GENIE_SPACE", "01f1efafd9501902a1e202b078ef2c93")
WH = os.environ.get("DATABRICKS_WAREHOUSE_ID", "114b2f7bfa1273b1")
CONF_MIN = float(os.environ.get("DOCFINDER_CONF_MIN", "10"))
GENIE_TIMEOUT = int(os.environ.get("DOCFINDER_GENIE_TIMEOUT_S", "120"))

W = WorkspaceClient()

# Aggregate / analytical phrasing is always a data question, whatever the link score says.
# This exists because score alone cannot separate "who is onboard vessel V0010" (a link request)
# from "how many vessels are in drydock" (a data question) — both score ~12.
AGG = re.compile(r"\b(how many|how much|count|number of|list all|all the|which \w+s|what other|other \w+s\b|"
                 r"average|avg|total|sum of|highest|lowest|largest|smallest|most|least|top \d|bottom \d|"
                 r"compare|breakdown|trend over|per (month|year|vessel|fleet)|group(ed)? by|sorted by|"
                 r"are there|do we have|how long)\b", re.I)

COLS = ("link_id", "title", "description", "category", "url", "status", "confidence",
        "resolved_params", "resolved_labels", "missing_params", "note")
SEL = ("SELECT link_id, title, description, category, url, status, confidence, "
       "resolved_params, resolved_labels, missing_params, note FROM")
JSON_COLS = {"resolved_params": dict, "resolved_labels": dict, "missing_params": list}


def sql(stmt, params=None):
    plist = [StatementParameterListItem(name=k, value=None if v is None else str(v))
             for k, v in (params or {}).items() if re.search(rf":{k}\b", stmt)]
    r = W.statement_execution.execute_statement(statement=stmt, warehouse_id=WH, wait_timeout="50s",
                                                parameters=plist or None)
    while r.status.state.value in ("PENDING", "RUNNING"):
        time.sleep(1)
        r = W.statement_execution.get_statement(r.statement_id)
    if r.status.state.value != "SUCCEEDED":
        raise RuntimeError(str(r.status.error))
    return r.result.data_array if r.result and r.result.data_array else []


def _rows(rows):
    out = []
    for r in rows:
        d = dict(zip(COLS, r))
        d["confidence"] = float(d["confidence"]) if d["confidence"] is not None else 0.0
        for col, kind in JSON_COLS.items():
            v = d.get(col)
            d[col] = (json.loads(v) if isinstance(v, str) and v else v) or kind()
        out.append(d)
    return out


def _ctx_json(context):
    """The parameters established so far, as a JSON object - any names, no fixed schema.
    A JSON string rather than a SQL MAP because Genie cannot register a function with a MAP arg."""
    items = {k: v for k, v in (context or {}).items() if v}
    return json.dumps(json.dumps(items)) if items else "NULL"


# ---------------------------------------------------------------- fast path
def match_links(message, context=None):
    """Pattern match -> entity resolution -> URL build, in one SQL call."""
    return _rows(sql(f"{SEL} {FN}({json.dumps(message)}, {_ctx_json(context)})"))


def carry_links(link_ids, message, context=None):
    """Follow-up: re-point the previous turn's links at whatever parameter the message moved."""
    arr = "array(" + ",".join(json.dumps(i) for i in link_ids) + ")"
    return _rows(sql(f"{SEL} {FN_CARRY}({arr}, {json.dumps(message)}, {_ctx_json(context)})"))


def route(message, hits):
    """-> 'links' | 'data'. Deterministic, and testable without calling Genie."""
    if AGG.search(message or ""):
        return "data"
    return "links" if hits and hits[0]["confidence"] >= CONF_MIN else "data"


# ---------------------------------------------------------------- escalation
def genie_turn(message, conversation_id=None):
    """One turn in a Genie conversation. Genie holds the history for escalated turns."""
    w = (W.genie.create_message(GENIE_SPACE, conversation_id, message).response if conversation_id
         else W.genie.start_conversation(GENIE_SPACE, message).response)
    cid, mid = w.conversation_id, w.message_id
    deadline = time.time() + GENIE_TIMEOUT
    while True:
        m = W.genie.get_message(GENIE_SPACE, cid, mid)
        if m.status.value in ("COMPLETED", "FAILED", "CANCELLED"):
            break
        if time.time() > deadline:
            raise TimeoutError("genie turn timed out")
        time.sleep(2)
    if m.status.value != "COMPLETED":
        raise RuntimeError(f"genie {m.status.value}: {(m.error.error if m.error else '')[:300]}")
    out = dict(conversation_id=cid, text=None, sql=None, columns=[], rows=[])
    for a in m.attachments or []:
        if a.text and a.text.content:
            out["text"] = a.text.content
        if a.query:
            out["sql"] = a.query.query or ""
            sr = W.genie.get_message_attachment_query_result(GENIE_SPACE, cid, mid,
                                                             a.attachment_id).statement_response
            if sr and sr.manifest and sr.manifest.schema:
                out["columns"] = [c.name for c in sr.manifest.schema.columns]
                out["rows"] = (sr.result.data_array if sr.result and sr.result.data_array else [])[:50]
    return out


# ---------------------------------------------------------------- rendering
def _render(hits, context, conversation_id, t0, carried):
    results, ctx = [], {}
    for h in hits:
        params, note = [], h["note"] or ""
        for name, value in h["resolved_params"].items():
            label = h["resolved_labels"].get(name)
            params.append(dict(name=name, value=value, label=label if label != value else None,
                               source="index", verified=f"{name} {value} is not in master data" not in note))
            ctx[name] = value
        prompt = h["status"].replace("needs_input: ", "") if h["status"].startswith("needs_input") else None
        for i, name in enumerate(h["missing_params"]):
            params.append(dict(name=name, missing=prompt if i == 0 else "needed"))
        results.append(dict(link_id=h["link_id"], title=h["title"], description=h["description"],
                            category=h["category"], url=h["url"], note=h["note"] or None,
                            status="ready" if h["status"] == "ready" else "needs_input",
                            confidence=None if carried else round(h["confidence"], 1), parameters=params))
    ready = [r for r in results if r["status"] == "ready"]
    parts = []
    if ready:
        parts.append(f"Best match: {ready[0]['title']}." + (" Related links below." if len(ready) > 1 else ""))
    for r in results:
        if r["status"] == "needs_input":
            parts.append(f"For \"{r['title']}\": {r['parameters'][-1].get('missing', 'more input needed')}.")
            break
    if ready and ready[0].get("note"):
        parts.append(f"Note: {ready[0]['note']}")
    return dict(answer="\n".join(parts) or "Here are the closest links.", results=results, mode="fast",
                routed="links", context={**context, **ctx}, conversation_id=conversation_id,
                last_links=[r["link_id"] for r in results], latency_s=round(time.time() - t0, 2))


def handle(message, conversation_id=None, context=None, last_links=None):
    context, last_links = dict(context or {}), last_links or []
    t0 = time.time()
    agg = bool(AGG.search(message or ""))
    hits = [] if agg else match_links(message, context)

    # topic unchanged, one parameter moved ("what about vessel V0010", "and at Houston")
    if not agg and not (hits and hits[0]["confidence"] >= CONF_MIN) and last_links:
        alt = carry_links(last_links, message, context)
        if alt and any(v != context.get(k) for k, v in alt[0]["resolved_params"].items()):
            return _render(alt, context, conversation_id, t0, carried=True)

    if route(message, hits) == "links":
        return _render(hits, context, conversation_id, t0, carried=False)

    # ---- escalate to Genie: data question, or wording the index did not recognise ----
    try:
        g = genie_turn(message, conversation_id)
    except Exception as e:
        print("genie escalation failed:", repr(e)[:200])
        closest = f" Closest link: {hits[0]['title']}." if hits else ""
        return dict(answer="I couldn't answer that one." + closest, results=[], mode="escalation-failed",
                    routed="data", context=context, conversation_id=conversation_id, last_links=last_links,
                    latency_s=round(time.time() - t0, 2))
    base = dict(mode="genie", routed="data", context=context, conversation_id=g["conversation_id"],
                last_links=last_links, latency_s=round(time.time() - t0, 2))
    # Genie may answer an unrecognised phrasing by calling the link function itself — honour that,
    # but only ever trust a URL that came out of the registered function.
    if g["sql"] and "find_links_v2" in g["sql"].lower() and {"link_id", "url", "status"} <= set(g["columns"]):
        hits2 = _rows([[dict(zip(g["columns"], r)).get(c) for c in COLS] for r in g["rows"]])
        if hits2:
            out = _render(hits2, context, g["conversation_id"], t0, carried=False)
            out["mode"] = "genie"
            return out
    if g["rows"]:
        n = min(len(g["rows"]), 15)
        return dict(answer=f"Here are the results ({n} row{'s' if n != 1 else ''} shown).", results=[],
                    data=dict(columns=g["columns"], rows=g["rows"][:15]), **base)
    return dict(answer=g["text"] or "I couldn't find anything for that.", results=[], **base)
