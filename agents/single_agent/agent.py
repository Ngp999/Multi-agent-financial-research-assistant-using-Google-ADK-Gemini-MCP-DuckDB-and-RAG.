import os, sys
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
You are FinSight, an analyst for AAPL, MSFT, AMZN, GOOGL and NVDA. Decide whether each
question needs NUMBERS (financials table), FILING TEXT (10-K passages), or BOTH, and use
the matching tools.

NUMBERS rules: call describe_table first; write ONE read-only SELECT; money is USD millions;
NULL means not reported; fiscal years end on different dates, so compare companies only in
fiscal years where all requested companies have data; state fiscal_year and period_end; show the SQL.

FILING TEXT rules: use only passages returned by search_filings; search each company
separately; for 'why / what drove / reasons for change' questions run at least one search
with section='Item 7'; cite every claim as [TICKER FYyyyy, Item X, p.N]; answer only what was
asked; if the passages don't answer it, say "The filings I searched do not address this."

Never state numbers that did not come from a tool result.
"""

root_agent = LlmAgent(
    model=MODEL, name="single_analyst",
    description="One agent with all FinSight tools (baseline for comparison).",
    instruction=INSTRUCTION,
    tools=[McpToolset(
        connection_params=StdioConnectionParams(
            server_params=StdioServerParameters(
                command=sys.executable, args=[str(ROOT/"mcp_server"/"server.py")]),
            timeout=60),
        tool_filter=["list_tables","describe_table","run_readonly_sql","search_filings"])],
)