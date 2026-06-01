"""
Router Agent — classifies user intent and delegates to specialist agents.
"""
import logging
import re
from enum import Enum
from typing import Any, Dict

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from backend.services.llm_service import get_llm

logger = logging.getLogger(__name__)


class AgentType(str, Enum):
    SQL           = "sql"
    VISUALIZATION = "visualization"
    INSIGHT       = "insight"
    CLEANING      = "cleaning"
    PROFILING     = "profiling"
    REPORT        = "report"
    GENERAL       = "general"


ROUTER_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""You are a query router for a data analyst system.
Classify the following user question into exactly one category:

Categories:
- sql: the user wants raw data, table results, aggregations, or asks "show me data", "list", "top N", "how many"
- visualization: the user wants a chart, graph, plot, trend line, comparison visual
- insight: the user wants analysis, recommendations, anomalies, patterns, business insights
- cleaning: the user wants to fix data quality, handle missing values, remove duplicates
- profiling: the user wants a summary, statistics, data overview, column types, null counts
- report: the user wants to generate or download a PDF report
- general: anything else or unclear

User question: {question}

Respond with ONLY the category name (one word, lowercase). Do not explain.""",
)


class RouterAgent:

    def __init__(self) -> None:
        self._chain = ROUTER_PROMPT | get_llm() | StrOutputParser()

    def classify(self, question: str) -> AgentType:
        try:
            raw  = self._chain.invoke({"question": question}).strip().lower()
            word = re.sub(r"[^a-z]", "", raw.split()[0]) if raw else "general"
            return AgentType(word)
        except Exception as exc:
            fallback = self._keyword_classify(question)
            logger.warning(
                "Router LLM could not classify '%s' (%s), using %s",
                question,
                exc,
                fallback.value,
            )
            return fallback

    @staticmethod
    def _keyword_classify(question: str) -> AgentType:
        q = question.lower()
        if any(word in q for word in ("chart", "graph", "plot", "visual", "dashboard")):
            return AgentType.VISUALIZATION
        if any(word in q for word in ("insight", "anomal", "pattern", "recommend", "risk", "trend")):
            return AgentType.INSIGHT
        if any(word in q for word in ("clean", "missing", "duplicate", "outlier", "quality")):
            return AgentType.CLEANING
        if any(word in q for word in ("profile", "summary", "statistics", "stats", "overview")):
            return AgentType.PROFILING
        if any(word in q for word in ("report", "pdf", "download")):
            return AgentType.REPORT
        if any(word in q for word in ("show", "list", "top", "count", "average", "sum", "min", "max")):
            return AgentType.SQL
        return AgentType.GENERAL

    def route(self, question: str, agents: Dict[AgentType, Any]) -> Dict[str, Any]:
        agent_type = self.classify(question)
        logger.info("Router -> %s for: %s", agent_type.value, question[:80])

        handler = agents.get(agent_type) or agents.get(AgentType.GENERAL)
        if handler is None:
            return {"agent_used": agent_type.value, "answer": "No handler registered for this query type."}

        result = handler(question)
        result["agent_used"] = agent_type.value
        return result


router_agent = RouterAgent()
