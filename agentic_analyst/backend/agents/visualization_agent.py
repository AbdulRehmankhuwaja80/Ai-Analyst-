"""
Visualization Agent — determines best chart type and produces Plotly figure JSON.
"""
import logging
from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from backend.services.llm_service import get_llm

logger = logging.getLogger(__name__)

CHART_SELECT_PROMPT = PromptTemplate(
    input_variables=["columns", "question"],
    template="""You are a data visualization expert.
Given the columns, their data types, and the user's question, choose the best chart type.

Columns and types:
{columns}

Question: {question}

Available chart types: line, bar, pie, scatter, histogram, heatmap, box

Respond with a JSON object ONLY (no markdown, no extra text):
{{
  "chart_type": "<chosen type>",
  "x_column": "<column name or null>",
  "y_column": "<column name or null>",
  "color_column": "<column name or null>",
  "title": "<short chart title>"
}}""",
)


class VisualizationAgent:

    COLOUR_PALETTE = px.colors.qualitative.Pastel

    def __init__(self) -> None:
        self._chain = CHART_SELECT_PROMPT | get_llm() | StrOutputParser()

    def _parse_chart_config(self, raw: str) -> Dict[str, Any]:
        import json, re
        raw = re.sub(r"```(?:json)?", "", raw).strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Could not parse chart config JSON: %s", raw[:200])
            return {}

    def _build_figure(self, df: pd.DataFrame, cfg: Dict[str, Any]) -> Optional[go.Figure]:
        if df.empty or len(df.columns) == 0:
            return None

        ct     = cfg.get("chart_type", "bar")
        x_col  = cfg.get("x_column")
        y_col  = cfg.get("y_column")
        color  = cfg.get("color_column")
        title  = cfg.get("title", "Chart")

        valid_x     = x_col if x_col and x_col in df.columns else None
        valid_y     = y_col if y_col and y_col in df.columns else None
        valid_color = color if color and color in df.columns else None
        numeric_cols = list(df.select_dtypes("number").columns)
        categorical_cols = [c for c in df.columns if c not in numeric_cols]

        if ct in {"scatter", "line"} and not valid_y and numeric_cols:
            valid_y = numeric_cols[0]
        if not valid_x:
            valid_x = categorical_cols[0] if categorical_cols else df.columns[0]

        try:
            if ct == "line":
                fig = px.line(df, x=valid_x, y=valid_y, color=valid_color, title=title,
                              color_discrete_sequence=self.COLOUR_PALETTE)
            elif ct == "bar":
                fig = px.bar(df, x=valid_x, y=valid_y, color=valid_color, title=title,
                             color_discrete_sequence=self.COLOUR_PALETTE)
            elif ct == "pie":
                names_col  = valid_x or df.columns[0]
                if not numeric_cols:
                    value_counts = df[names_col].value_counts().reset_index()
                    value_counts.columns = [names_col, "count"]
                    fig = px.pie(
                        value_counts,
                        names=names_col,
                        values="count",
                        title=title,
                        color_discrete_sequence=self.COLOUR_PALETTE,
                    )
                    fig.update_layout(
                        template="plotly_white",
                        font_family="sans-serif",
                        margin=dict(l=40, r=40, t=60, b=40),
                    )
                    return fig
                values_col = valid_y or numeric_cols[0]
                fig = px.pie(df, names=names_col, values=values_col, title=title,
                             color_discrete_sequence=self.COLOUR_PALETTE)
            elif ct == "scatter":
                fig = px.scatter(df, x=valid_x, y=valid_y, color=valid_color, title=title,
                                 color_discrete_sequence=self.COLOUR_PALETTE)
            elif ct == "histogram":
                col = valid_x or (numeric_cols[0] if numeric_cols else df.columns[0])
                fig = px.histogram(df, x=col, color=valid_color, title=title,
                                   color_discrete_sequence=self.COLOUR_PALETTE)
            elif ct == "heatmap":
                num_df = df.select_dtypes("number")
                if len(num_df.columns) < 2:
                    return self._build_figure(df, {"chart_type": "bar", "title": title})
                fig = px.imshow(num_df.corr(), title=title, color_continuous_scale="RdBu_r")
            elif ct == "box":
                fig = px.box(df, x=valid_x, y=valid_y, color=valid_color, title=title,
                             color_discrete_sequence=self.COLOUR_PALETTE)
            else:
                fig = px.bar(df, x=valid_x, y=valid_y, title=title,
                             color_discrete_sequence=self.COLOUR_PALETTE)

            fig.update_layout(
                template="plotly_white",
                font_family="sans-serif",
                margin=dict(l=40, r=40, t=60, b=40),
            )
            return fig
        except Exception as exc:
            logger.error("Figure build failed: %s", exc)
            return None

    def run(self, question: str, df: pd.DataFrame) -> Dict[str, Any]:
        cols_info = "\n".join(f"  {c}: {dt}" for c, dt in df.dtypes.items())
        try:
            raw_cfg = self._chain.invoke({"columns": cols_info, "question": question})
            cfg = self._parse_chart_config(raw_cfg)
        except Exception as exc:
            logger.warning("Chart config LLM failed: %s", exc)
            cfg = self._fallback_config(question, df)

        fig = self._build_figure(df, cfg)
        if fig is None:
            return {"chart_json": None, "answer": "Could not build a visualization for this query."}

        return {
            "chart_json": fig.to_json(),
            "answer":     f"Generated a {cfg.get('chart_type', 'chart')}: {cfg.get('title', '')}",
        }

    @staticmethod
    def _fallback_config(question: str, df: pd.DataFrame) -> Dict[str, Any]:
        numeric_cols = list(df.select_dtypes("number").columns)
        categorical_cols = [c for c in df.columns if c not in numeric_cols]
        q = question.lower()
        chart_type = "bar"
        if "scatter" in q and len(numeric_cols) >= 2:
            chart_type = "scatter"
        elif "line" in q or "trend" in q:
            chart_type = "line"
        elif "pie" in q:
            chart_type = "pie"
        elif "hist" in q or "distribution" in q:
            chart_type = "histogram"
        elif "heat" in q or "correlation" in q:
            chart_type = "heatmap"

        return {
            "chart_type": chart_type,
            "x_column": categorical_cols[0] if categorical_cols else (df.columns[0] if len(df.columns) else None),
            "y_column": numeric_cols[0] if numeric_cols else None,
            "color_column": None,
            "title": "Dataset visualization",
        }


visualization_agent = VisualizationAgent()
