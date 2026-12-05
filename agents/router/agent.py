import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.tools.agent_tool import AgentTool

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from agents.sql_agent.agent import root_agent as sql_agent    # noqa: E402
from agents.docs_agent.agent import root_agent as docs_agent   # noqa: E402

MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")

INSTRUCTION = """
You are the FinSight router. You do NOT answer from your own knowledge and you have no
data tools. You have two specialist agents:

- sql_analyst: exact NUMBERS from the financials table (revenue, net income, assets, R&D,
  growth over years, comparisons between companies).
- docs_analyst: what the 10-K FILINGS say (risks, strategy, explanations, reasons for
  changes, competition, descriptions).

Step 1 - classify the question:
- numbers only            -> call sql_analyst
- filing text only        -> call docs_analyst
- needs both (for example "how did X change AND why", or a number plus the filing's
  explanation)           -> call BOTH, one after the other
- unrelated to these five companies -> call docs_analyst once (it will report that the
  filings do not address it)

Step 2 - call the specialist(s). Pass the user's question in a clear, self-contained form
(include the company name and what is needed). For a "both" question, send the numeric
part to sql_analyst and the explanation part to docs_analyst.

Step 3 - write the final answer using ONLY what the specialists returned:
- Keep every citation exactly as given, e.g. [NVDA FY2026, Item 7, p.12].
- Keep fiscal year, period end and units (USD millions) with every number.
- Include the SQL the sql_analyst reported, at the end under "SQL used".
- If a specialist says the data or filings do not address something, say so; do not fill
  the gap.
- If the numbers and the filing text seem to disagree or cover different periods, report
  both and state the periods.
- Never add numbers or reasons that neither specialist returned.
- End with one line: "Route: sql", "Route: docs" or "Route: both".
"""

root_agent = LlmAgent(
    model=MODEL,
    name="finsight_router",
    description="Routes questions to the SQL and Docs analysts and merges their answers.",
    instruction=INSTRUCTION,
    tools=[AgentTool(agent=sql_agent), AgentTool(agent=docs_agent)],
)