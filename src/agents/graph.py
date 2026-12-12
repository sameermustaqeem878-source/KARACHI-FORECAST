"""The agent layer: Forecast -> Alert -> Weather Report -> Drift as nodes of ONE LangGraph graph.

State handed between nodes = the shared `state` dict (loaded from the Forecast Ledger at the start of
every run and appended back at the end, so it survives between runs).

Run:  python -m src.agents.graph      (or python -m src.run_hourly for pipeline + agents together)
A node that crashes is logged (agent_activity + failure_log) and the graph carries on with the next node.
"""
import traceback
import uuid
from typing import Any, TypedDict

import pandas as pd

from src.agents import alert, drift, forecast, report
from src.agents.common import Ctx, load_state, save_state
from src.agents.logs import RunLog

NODES = [("forecast", forecast.run), ("alert", alert.run), ("report", report.run), ("drift", drift.run)]


class GraphState(TypedDict):
    ctx: Any
    results: dict


def _guard(name, fn):
    def node(state: GraphState):
        ctx = state["ctx"]
        try:
            res = fn(ctx)
        except Exception as e:
            res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            ctx.log.decision(name, "crashed", res["error"])
            ctx.log.add("failure_log", agent=name, model="", error=res["error"],
                        prompt=traceback.format_exc()[-1500:], latency_ms=0)
        return {"results": {**state["results"], name: res}}
    return node


def build_graph():
    from langgraph.graph import END, START, StateGraph
    g = StateGraph(GraphState)
    for name, fn in NODES:
        g.add_node(name, _guard(name, fn))
    g.add_edge(START, NODES[0][0])
    for (a, _), (b, _) in zip(NODES, NODES[1:]):
        g.add_edge(a, b)
    g.add_edge(NODES[-1][0], END)
    return g.compile()


def run_agents(fresh=None):
    """fresh: feature rows the feature pipeline just computed (see Ctx.all_df)."""
    run_id = uuid.uuid4().hex[:8]
    log = RunLog(run_id)
    state = load_state()
    ctx = Ctx(log=log, run_id=run_id, now=pd.Timestamp.now("UTC").tz_localize(None).floor("h"), state=state)
    if fresh is not None:
        ctx.cache["fresh_feats"] = fresh
    init = {"ctx": ctx, "results": {}}
    try:
        final = build_graph().invoke(init)
        engine = "langgraph"
    except ImportError:
        log.decision("graph", "no_langgraph", "langgraph not installed - running nodes in order")
        final, engine = init, "sequential"
        for name, fn in NODES:
            final = {"ctx": ctx, "results": _guard(name, fn)(final)["results"]}
    state["run_count"] = int(state.get("run_count", 0)) + 1
    state["last_run"] = ctx.now.isoformat()
    state["last_results"] = {k: bool(v.get("ok")) for k, v in final["results"].items()}
    save_state(log, state)
    log.decision("graph", "run_finished", f"{engine} run #{state['run_count']}: {state['last_results']}")
    log.flush()
    return final["results"]


if __name__ == "__main__":
    run_agents()