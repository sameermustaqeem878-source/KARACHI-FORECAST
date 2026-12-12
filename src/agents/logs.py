"""Run log. Collects every log row of one agent run in memory and writes them to the feature store
at the end (one insert per table; this matters on Hopsworks where each insert starts a job).

Tables:
  forecast_ledger  every forecast (time, metric, forecast, ...) + the shared agent state
  agent_call_log   every LLM call: prompt, response, latency, status
  failure_log      failed LLM calls (and agent crashes)
  drift_log        every drift event: time, metric, drift type, score, threshold, action taken
  alerts           alert events (new / cleared / drift) with the wording for each audience
  weather_reports  the news-style reports
  agent_activity   one line for every agent decision (shown in the dashboard's Agent Activity panel)
"""
import json

import pandas as pd

from src import store

TABLES = ["forecast_ledger", "agent_call_log", "failure_log", "drift_log", "alerts",
          "weather_reports", "agent_activity"]


class RunLog:
    def __init__(self, run_id):
        self.run_id = run_id
        self.buf = {t: [] for t in TABLES}

    def add(self, table, **row):
        row.setdefault("time", pd.Timestamp.now("UTC"))
        row["run_id"] = self.run_id
        self.buf[table].append(row)

    def decision(self, agent, decision, detail=""):
        """One line per agent decision: printed (GitHub Actions log) and saved to agent_activity."""
        self.add("agent_activity", agent=agent, decision=decision, detail=str(detail)[:500])
        print(json.dumps({"run_id": self.run_id, "agent": agent, "decision": decision,
                          "detail": str(detail)[:300]}, default=str))

    def flush(self):
        for table, rows in self.buf.items():
            if not rows:
                continue
            try:
                store.append_rows(table, rows)
            except Exception as e:   # never let logging kill the run
                print(f"WARNING: could not write {table}: {type(e).__name__}: {e}")
            self.buf[table] = []