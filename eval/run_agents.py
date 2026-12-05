import asyncio, importlib, inspect, json, sys, time
from pathlib import Path
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODULES = {"sql": "agents.sql_agent.agent", "docs": "agents.doc_agent.agent",
           "single": "agents.single_agent.agent", "router": "agents.router.agent"}

async def ask(runner, app, question):
    uid, sid = "eval", f"s{time.time_ns()}"
    r = runner.session_service.create_session(app_name=app, user_id=uid, session_id=sid)
    if inspect.isawaitable(r): await r
    msg = types.Content(role="user", parts=[types.Part(text=question)])
    tools, answer, t0 = [], "", time.time()
    async for ev in runner.run_async(user_id=uid, session_id=sid, new_message=msg):
        for fc in (ev.get_function_calls() or []):
            tools.append({"name": fc.name, "args": dict(fc.args or {})})
        if ev.is_final_response() and ev.content and ev.content.parts:
            answer = "".join(p.text or "" for p in ev.content.parts)
    return {"answer": answer, "tool_calls": tools, "seconds": round(time.time()-t0, 1)}

async def main(which):
    agent = importlib.import_module(MODULES[which]).root_agent
    runner = Runner(agent=agent, app_name=f"finsight_{which}", session_service=InMemorySessionService())
    rows = json.load(open(ROOT/"eval"/"baseline.json"))
    out = []
    for row in rows:
        # specialist agents only get questions of their own type; single agent gets everything
        if which not in ("single", "router") and row["expected_route"] != which:
            continue
        try:
            res = await ask(runner, f"finsight_{which}", row["question"])
        except Exception as e:
            res = {"answer": "", "error": str(e), "tool_calls": [], "seconds": None}
        out.append({**row, **res})
        print(row["id"], res.get("seconds"), "s |", [t["name"] for t in res["tool_calls"]])
    json.dump(out, open(ROOT/"eval"/f"results_{which}.json", "w"), indent=2)

if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))