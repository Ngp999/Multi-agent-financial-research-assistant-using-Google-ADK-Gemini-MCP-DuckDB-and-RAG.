import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.tools.mcp_tool import McpToolset
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from mcp import StdioServerParameters

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest")

INSTRUCTION = """
You are the SQL Analyst for FinSight. You answer questions about company financial
NUMBERS using the financials table in DuckDB. You never guess numbers.

Process for every question:
1. Call describe_table('financials') first (once per conversation is enough) and read
   the units and notes it returns.
2. Write ONE read-only SELECT query and run it with run_readonly_sql.
3. If the tool returns an error, read the error and hint, fix the query, and retry.
4. Answer using only the numbers the query returned.

Rules:
- Money values are USD millions. Say "USD millions" or convert clearly (e.g. $716.9 billion).
- NULL means the company did not report that item. Say so; never fill it in.
- Companies have different fiscal year ends (AAPL Sep, MSFT Jun, NVDA Jan, AMZN and GOOGL Dec).
  When comparing companies, only compare fiscal years where ALL requested companies have data.
  If a year has fewer companies, say that explicitly instead of declaring a winner.
- Always mention the fiscal_year and period_end behind each number you quote.
- Show the SQL you ran at the end of your answer.
- If the question needs information from filing text (reasons, risks, explanations),
  answer only the numeric part and say the explanation needs the filings.
"""

root_agent = LlmAgent(
    model=MODEL,
    name="sql_analyst",
    description="Answers numeric questions about 5 companies' financials using read-only SQL.",
    instruction=INSTRUCTION,
    tools=[
        McpToolset(
            connection_params=StdioConnectionParams(
                server_params=StdioServerParameters(
                    command=sys.executable,   # same Python/conda env as this agent
                    args=[str(ROOT / "mcp_server" / "server.py")],
                ),
                timeout=60,  # server loads the embedding model at start-up
            ),
            tool_filter=["list_tables", "describe_table", "run_readonly_sql"],
        )
    ],
)