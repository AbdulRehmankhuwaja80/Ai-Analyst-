"""
SQL Agent — natural language → SQL → execution → DataFrame
"""
import logging
import re
import sqlite3
from typing import Any, Dict, Optional

import pandas as pd
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from sqlalchemy.orm import Session

from backend.services.llm_service import get_llm
from backend.utils.json import clean_json

logger = logging.getLogger(__name__)

SQL_PROMPT = PromptTemplate(
    input_variables=["schema", "question"],
    template="""You are an expert SQL analyst. Given the database schema below and the user's question,
generate a single valid MySQL SELECT query.

Schema:
{schema}

Rules:
- Write only a SELECT statement, no INSERT/UPDATE/DELETE/DROP
- Always use LIMIT 1000 unless the question asks for a specific count
- Use column aliases for readability
- Return ONLY the SQL query, nothing else
- The table name is data

Question: {question}

SQL:""",
)

EXPLAIN_PROMPT = PromptTemplate(
    input_variables=["sql", "question"],
    template="""Explain in plain English what the following SQL query does in relation to the question asked.
Be concise — 1-2 sentences.

Question: {question}
SQL: {sql}

Explanation:""",
)


class SQLAgent:
    def __init__(self) -> None:
        self._sql_chain     = SQL_PROMPT | get_llm() | StrOutputParser()
        self._explain_chain = EXPLAIN_PROMPT | get_llm() | StrOutputParser()

    def _build_schema(self, df: pd.DataFrame, table_name: str = "data") -> str:
        lines = [f"Table: {table_name}"]
        for col, dtype in df.dtypes.items():
            sample = df[col].dropna().head(3).tolist()
            lines.append(f"  {col} ({dtype}) — sample: {sample}")
        return "\n".join(lines)

    def _extract_sql(self, raw: str) -> str:
        raw   = re.sub(r"```(?:sql)?", "", raw, flags=re.IGNORECASE).strip()
        match = re.search(r"(SELECT\b.+)", raw, re.IGNORECASE | re.DOTALL)
        return match.group(1).strip() if match else raw

    def _sanitise(self, sql: str) -> str:
        sql = sql.strip().rstrip(";")
        forbidden = re.compile(
            r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE)\b",
            re.IGNORECASE,
        )
        if not re.match(r"^\s*SELECT\b", sql, re.IGNORECASE):
            raise ValueError("Generated SQL must be a SELECT statement.")
        if ";" in sql:
            raise ValueError("Generated SQL must contain only one statement.")
        if forbidden.search(sql):
            raise ValueError("Generated SQL contains forbidden write operations.")
        if not re.search(r"\bLIMIT\b", sql, re.IGNORECASE):
            sql = f"{sql} LIMIT 1000"
        return sql

    @staticmethod
    def _execute_sql(sql: str, df: pd.DataFrame, table_name: str) -> pd.DataFrame:
        conn = sqlite3.connect(":memory:")
        try:
            df.to_sql(table_name, conn, index=False, if_exists="replace")
            return pd.read_sql_query(sql, conn)
        finally:
            conn.close()

    def run(
        self,
        question: str,
        df: pd.DataFrame,
        db: Optional[Session] = None,
        table_name: str = "data",
    ) -> Dict[str, Any]:
        schema = self._build_schema(df, table_name)

        try:
            raw_sql = self._sql_chain.invoke({"schema": schema, "question": question})
            sql     = self._sanitise(self._extract_sql(raw_sql))
        except Exception as exc:
            logger.error("SQL generation failed: %s", exc)
            sql = self._fallback_sql(question, df, table_name)

        try:
            result_df = self._execute_sql(sql, df, table_name)
            records   = clean_json(result_df.to_dict(orient="records"))
        except Exception as exc:
            logger.warning("SQL execution failed (%s)", exc)
            records = []

        try:
            explanation = self._explain_chain.invoke({"sql": sql, "question": question})
        except Exception as exc:
            logger.warning("SQL explanation failed: %s", exc)
            explanation = f"Ran a read-only query and returned {len(records)} rows."

        return {
            "sql":         sql,
            "result_data": records,
            "answer":      explanation.strip(),
        }

    @staticmethod
    def _fallback_sql(question: str, df: pd.DataFrame, table_name: str) -> str:
        q = question.lower()
        if "count" in q or "how many" in q:
            return f"SELECT COUNT(*) AS row_count FROM {table_name}"

        numeric_cols = list(df.select_dtypes("number").columns)
        top_match = re.search(r"\btop\s+(\d+)", q)
        limit = min(int(top_match.group(1)), 1000) if top_match else 10
        if top_match and numeric_cols:
            col = numeric_cols[0]
            return f'SELECT * FROM {table_name} ORDER BY "{col}" DESC LIMIT {limit}'

        return f"SELECT * FROM {table_name} LIMIT {limit}"


sql_agent = SQLAgent()
