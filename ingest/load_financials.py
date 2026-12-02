import duckdb

con = duckdb.connect("data/finsight.duckdb")

con.execute("DROP TABLE IF EXISTS financials")
con.execute("""
    CREATE TABLE financials AS
    SELECT
        ticker,
        CAST(period_end AS DATE)        AS period_end,
        CAST(fiscal_year AS INTEGER)    AS fiscal_year,
        revenue,
        gross_profit,
        operating_income,
        net_income,
        rnd_expense,
        operating_cash_flow,
        total_assets,
        total_liabilities,
        source
    FROM read_csv_auto('data/financials.csv')
""")

# quick checks
print(con.execute("DESCRIBE financials").fetchdf())
print(con.execute("SELECT COUNT(*) AS rows FROM financials").fetchone())
print(con.execute("""
    SELECT ticker, fiscal_year, revenue, net_income
    FROM financials
    ORDER BY ticker, fiscal_year DESC
""").fetchdf())

con.close()