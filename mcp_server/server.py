import json
import logging
import sys
import threading
from pathlib import Path

import chromadb
import duckdb
import sqlglot
from sqlglot import exp
from fastmcp import FastMCP
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ingest"))
from config import EMBED_MODEL, QUERY_PREFIX, COLLECTION  # noqa: E402

DB_PATH = str(ROOT / "data" / "finsight.duckdb")
CHROMA_PATH = str(ROOT / "data" / "chroma")
MAX_ROWS = 100
TIMEOUT_SECONDS = 10

# IMPORTANT: stdout is the MCP channel, so log to stderr only. Never print().
logging.basicConfig(stream=sys.stderr, level=logging.INFO)
log = logging.getLogger("finsight")

mcp = FastMCP("finsight")

# loaded once at startup, not per call
_model = SentenceTransformer(EMBED_MODEL)
_col = chromadb.PersistentClient(path=CHROMA_PATH).get_collection(COLLECTION)

TABLE_NOTES = {
    "financials": {
        "description": "Annual figures for AAPL, MSFT, AMZN, GOOGL, NVDA from SEC XBRL filings (10-K).",
        "units": "All money columns are in USD millions.",
        "notes": [
            "NULL means the company did not report that item (e.g. AMZN has no R&D line; GOOGL/AMZN have no gross_profit).",
            "AMZN rnd_expense, if present, is 'Technology and infrastructure', a related but different item.",
            "Fiscal year ends differ: AAPL late Sep, MSFT Jun, NVDA late Jan, AMZN and GOOGL Dec. Use period_end for exact dates.",
            "fiscal_year is the calendar year of period_end.",
        ],
    }
}


def _connect():
    # read_only plus no external file access blocks writes and read_csv('/etc/passwd') tricks
    return duckdb.connect(DB_PATH, read_only=True, config={"enable_external_access": False})


def list_tables() -> dict:
    """List the tables available in the financial database."""
    con = _connect()
    try:
        names = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        return {"tables": names}
    finally:
        con.close()


def describe_table(table_name: str) -> dict:
    """Describe a table: column names and types, units, and notes about missing data.
    Call this before writing any SQL."""
    con = _connect()
    try:
        names = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        if table_name not in names:
            return {"error": f"Unknown table '{table_name}'.", "available_tables": names}
        cols = con.execute(f'DESCRIBE "{table_name}"').fetchall()
        out = {"table": table_name, "columns": [{"name": c[0], "type": c[1]} for c in cols]}
        out.update(TABLE_NOTES.get(table_name, {}))
        return out
    finally:
        con.close()


_BLOCKED = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
            exp.Command, exp.Copy, exp.Pragma, exp.Attach, exp.Detach)


def _validate_sql(sql: str):
    try:
        statements = sqlglot.parse(sql, read="duckdb")
    except sqlglot.errors.ParseError as e:
        return None, f"SQL could not be parsed: {e}"
    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        return None, "Send exactly one SQL statement."
    stmt = statements[0]
    if not isinstance(stmt, (exp.Select, exp.Union)):
        return None, "Only SELECT queries are allowed."
    for node in stmt.walk():
        if isinstance(node, _BLOCKED):
            return None, f"Forbidden operation: {type(node).__name__}."
    return stmt, None


def run_readonly_sql(sql: str) -> dict:
    """Run one read-only SELECT query on the financial database (max 100 rows, 10s timeout).
    Money values are USD millions. NULL means not reported."""
    stmt, err = _validate_sql(sql)
    if err:
        return {"error": err, "hint": "Fix the query and retry. Call describe_table to check column names."}

    # always wrap in an outer LIMIT, whatever the inner query does
    safe_sql = f"SELECT * FROM ({stmt.sql(dialect='duckdb')}) AS q LIMIT {MAX_ROWS + 1}"

    con = _connect()
    timer = threading.Timer(TIMEOUT_SECONDS, con.interrupt)
    timer.start()
    try:
        cur = con.execute(safe_sql)
        columns = [d[0] for d in cur.description]
        rows = cur.fetchall()
        truncated = len(rows) > MAX_ROWS
        rows = rows[:MAX_ROWS]
        return {
            "columns": columns,
            "rows": json.loads(json.dumps(rows, default=str)),
            "row_count": len(rows),
            "truncated": truncated,
        }
    except duckdb.InterruptException:
        return {"error": f"Query exceeded {TIMEOUT_SECONDS}s timeout."}
    except Exception as e:
        log.warning("SQL error: %s", e)
        return {"error": str(e), "hint": "Check column names with describe_table."}
    finally:
        timer.cancel()
        con.close()


def search_filings(query: str, ticker: str = "", fiscal_year: int = 0,
                   section: str = "", k: int = 5) -> dict:
    """Search 10-K text (Items 1, 1A, 7, 7A) for passages relevant to a question.
    Optional filters: ticker (AAPL, MSFT, AMZN, GOOGL, NVDA), fiscal_year, section ('Item 1A', 'Item 7'...).
    Returns passages with ticker, fiscal year, section and page for citation."""
    k = max(1, min(int(k), 10))
    filters = []
    if ticker:
        filters.append({"ticker": ticker.upper()})
    if fiscal_year:
        filters.append({"fiscal_year": int(fiscal_year)})
    if section:
        filters.append({"section": section})
    where = None if not filters else (filters[0] if len(filters) == 1 else {"$and": filters})

    q = _model.encode([QUERY_PREFIX + query], normalize_embeddings=True).tolist()
    r = _col.query(query_embeddings=q, n_results=k, where=where)
    results = []
    for doc, m, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0]):
        results.append({
            "ticker": m["ticker"], "fiscal_year": m["fiscal_year"],
            "section": m["section"], "page": m["page"],
            "score": round(1 - dist, 3), "text": doc,
        })
    if not results:
        return {"results": [], "note": "No matching passages. Try fewer filters or different wording."}
    return {"results": results}


# register without replacing the plain functions, so tests can call them directly
for _fn in (list_tables, describe_table, run_readonly_sql, search_filings):
    mcp.tool(_fn)

if __name__ == "__main__":
    mcp.run()  # stdio transport