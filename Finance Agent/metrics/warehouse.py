"""Load the synthetic Xero-style extracts into an in-memory DuckDB warehouse.

Mirrors the real-world shape: AP and AR share one `invoices` table and are
distinguished by Xero's invoice type (ACCPAY = payable, ACCREC = receivable).
"""
from __future__ import annotations

from pathlib import Path

import duckdb


def connect(data_dir: str | Path = "data") -> duckdb.DuckDBPyConnection:
    s = Path(data_dir, "structured")

    def csv(name: str, **types: str) -> str:
        t = ", ".join(f"'{k}': '{v}'" for k, v in types.items())
        return f"read_csv('{s / name}', header=true{', types={' + t + '}' if t else ''})"

    con = duckdb.connect()
    con.execute(f"CREATE TABLE suppliers AS SELECT * FROM {csv('suppliers.csv')}")
    con.execute(f"CREATE TABLE customers AS SELECT * FROM {csv('customers.csv')}")
    # In production these terms come from LLM clause extraction + human review.
    con.execute(f"CREATE TABLE contract_terms AS SELECT * FROM {csv('contract_terms_gold.csv')}")
    con.execute(f"CREATE TABLE ap_raw AS SELECT * FROM {csv('ap_invoices.csv', paid_date='DATE')}")
    con.execute(f"CREATE TABLE ar_raw AS SELECT * FROM {csv('ar_invoices.csv', paid_date='DATE')}")
    con.execute(f"CREATE TABLE accounts AS SELECT * FROM {csv('accounts.csv', account_code='VARCHAR')}")
    con.execute(f"CREATE TABLE gl_raw AS SELECT * FROM {csv('gl_lines.csv', account_code='VARCHAR')}")

    con.execute("""
        CREATE VIEW invoices AS
        SELECT 'ACCPAY' AS type, a.invoice_id, a.supplier_id AS contact_id, s.supplier_name AS contact_name,
               'active' AS contact_status, s.department, a.gl_account,
               a.invoice_date, a.due_date, a.paid_date, a.amount_aud, a.status,
               a.discount_taken, ct.early_discount_pct, ct.payment_terms_days AS terms_days
        FROM ap_raw a JOIN suppliers s USING (supplier_id)
        LEFT JOIN contract_terms ct USING (contract_id)
        UNION ALL BY NAME
        SELECT 'ACCREC' AS type, r.invoice_id, r.customer_id AS contact_id, c.customer_name AS contact_name,
               c.status AS contact_status, c.segment AS department, '4000 - Sales Revenue' AS gl_account,
               r.invoice_date, r.due_date, r.paid_date, r.amount_aud, r.status,
               NULL AS discount_taken, NULL AS early_discount_pct, c.credit_terms_days AS terms_days
        FROM ar_raw r JOIN customers c USING (customer_id)
    """)
    con.execute("""
        CREATE VIEW gl_lines AS
        SELECT g.*, a.account_name, a.account_type FROM gl_raw g JOIN accounts a USING (account_code)
    """)
    return con
