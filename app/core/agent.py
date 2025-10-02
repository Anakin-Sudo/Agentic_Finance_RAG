"""Agent orchestration for the RAG pipeline.

The :class:`FinanceAgent` ties together query embedding, vector
retrieval, optional tool invocation and answer generation. When
LangChain and OpenAI are available it uses a ReAct style agent to
decide which tools to call. Otherwise it falls back to a simple
summarisation strategy on the retrieved context. Tools for common
financial calculations are exposed via the LangChain interface.
"""

from __future__ import annotations

from typing import Any, List, Tuple
import logging

import numpy as np

from utils.openai_manager import get_embedding
from .retriever import FinanceRetriever
from .summarizer import FinanceSummarizer
from .tools import compute_cagr, compute_ratio, compare_kpis
from utils.config_loader import get_value

logger = logging.getLogger(__name__)

try:
    # LangChain is optional. If unavailable the agent will fall back
    # to summarisation only.
    from langchain.agents import initialize_agent, Tool
    from langchain.chat_models import ChatOpenAI
    from langchain.schema import SystemMessage, HumanMessage
except ImportError:  # pragma: no cover
    initialize_agent = None  # type: ignore
    Tool = None  # type: ignore
    ChatOpenAI = None  # type: ignore
    SystemMessage = None  # type: ignore
    HumanMessage = None  # type: ignore


class FinanceAgent:
    """High level agent orchestrating retrieval and generation."""

    def __init__(self) -> None:
        # Create retriever and summariser
        self.retriever = FinanceRetriever()
        self.summariser = FinanceSummarizer()
        # Initialise LangChain agent if available
        self.agent = None
        if initialize_agent and ChatOpenAI is not None:
            api_key = get_value("openai_api_key")
            if api_key:
                llm = ChatOpenAI(
                    model_name="gpt-3.5-turbo-0125",
                    temperature=0.0,
                    openai_api_key=api_key,
                )
                tools = [
                    Tool(
                        name="compute_cagr",
                        func=lambda values: str(compute_cagr([float(v) for v in values])),
                        description="Compute the compound annual growth rate of a list of numbers.",
                    ),
                    Tool(
                        name="compute_ratio",
                        func=lambda a, b: str(compute_ratio(float(a), float(b))),
                        description="Compute the ratio of two numeric metrics.",
                    ),
                    Tool(
                        name="compare_kpis",
                        func=lambda companies, metric: str(compare_kpis(companies, metric)),
                        description="Compare a metric across multiple companies.",
                    ),
                ]
                self.agent = initialize_agent(
                    tools,
                    llm,
                    agent="chat-zero-shot-react-description",
                    verbose=False,
                )

    def answer_query(self, query: str, top_k: int = 5) -> Tuple[str, List[Any]]:
        """Answer a natural language query.

        The agent first embeds the query, retrieves the top_k most
        relevant document chunks from the vector store and then either
        calls the LangChain agent to reason over the context or, if
        LangChain is unavailable, falls back to a simple summarisation
        strategy. Returns the generated answer and the metadata for
        the source documents.

        Parameters
        ----------
        query : str
            The user question.
        top_k : int
            Number of context chunks to retrieve.

        Returns
        -------
        tuple of (answer, sources)
            The answer string and a list of document metadata used to
            generate the answer.
        """
        # Step 1: embed the query and retrieve context
        embedding = get_embedding(query)
        hits = self.retriever.search(embedding, top_k=top_k)
        context = "\n\n".join([hit.get("text", "") for hit in hits])
        # Step 2: either use LangChain agent or fallback summarisation
        if self.agent is not None:
            prompt = (
                "You are a financial analysis assistant. Use the provided "
                "context from corporate filings to answer the question. "
                "If the answer requires calculation, use the available tools. "
                "Always cite sources by indicating the section and year."
            )
            system_message = SystemMessage(content=prompt)
            human_message = HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}")
            try:
                response = self.agent([system_message, human_message])
                answer_text = response["output"] if isinstance(response, dict) else str(response)
            except Exception as exc:
                logger.exception("LangChain agent failed: %s", exc)
                answer_text = self.summariser.summarise(context + "\n\nQuestion: " + query)
        else:
            answer_text = self.summariser.summarise(context + "\n\nQuestion: " + query)
        return answer_text, hits