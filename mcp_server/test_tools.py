from server import list_tables, describe_table, run_readonly_sql, search_filings

print(list_tables())
print(describe_table("financials"))
print(describe_table("nope"))

print("\n--- should WORK ---")
print(run_readonly_sql("SELECT ticker, fiscal_year, revenue FROM financials ORDER BY fiscal_year DESC, revenue DESC"))

print("\n--- should be REJECTED ---")
for bad in [
    "DROP TABLE financials",
    "DELETE FROM financials",
    "SELECT 1; DROP TABLE financials",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM financials -- ; DROP TABLE financials",
    "COPY financials TO '/tmp/x.csv'",
    "SELEC broken",
]:
    print(bad, "->", run_readonly_sql(bad))

print("\n--- search ---")
for res in search_filings("export controls risk", ticker="NVDA", k=3)["results"]:
    print(res["ticker"], res["fiscal_year"], res["section"], res["page"], res["text"][:120])