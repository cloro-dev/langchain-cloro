"""Tools for the cloro API monitoring endpoints."""

from __future__ import annotations

import json
from typing import Any, Union

import httpx
from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import Field, SecretStr, model_validator

from langchain_cloro._utilities import (
    build_google_search_params,
    build_monitor_params,
    initialize_client,
)


class _CloroBaseTool(BaseTool):
    """Base class for cloro monitoring tools with common functionality."""

    client: Union[httpx.Client, Any] = Field(default=None)  # type: ignore[assignment]
    cloro_api_key: SecretStr = Field(default=SecretStr(""))
    timeout: float | None = Field(default=None, description="Request timeout in seconds")

    @model_validator(mode="before")
    @classmethod
    def validate_environment(cls, values: dict) -> Any:
        """Validate the environment and initialize the client."""
        return initialize_client(values, timeout=values.get("timeout"))

    def _make_request(
        self, endpoint: str, params: dict[str, Any]
    ) -> str:
        """Make a request to the cloro API.

        Args:
            endpoint: The API endpoint path (e.g., "/v1/monitor/chatgpt").
            params: The request parameters.

        Returns:
            JSON string of the response or error message.
        """
        try:
            response = self.client.post(endpoint, json=params)
            response.raise_for_status()
            results = response.json()
            return json.dumps(results)
        except httpx.HTTPError as e:
            return json.dumps({"error": f"Error with cloro API: {e!s}"})
        except Exception as e:
            return json.dumps({"error": f"Unexpected error: {e!s}"})


class CloroGoogleSearch(_CloroBaseTool):
    r"""cloro Google Search tool.

    Extracts structured data from Google Search results, including organic results,
    People Also Ask questions, related searches, and optional AI Overview data.

    Setup:
        Install ``langchain-cloro`` and set environment variable ``CLORO_API_KEY``.

        .. code-block:: bash

            pip install -U langchain-cloro
            export CLORO_API_KEY="your-api-key"

    Instantiation:
        .. code-block:: python

            from langchain_cloro import CloroGoogleSearch

            tool = CloroGoogleSearch()

    Invocation:
        .. code-block:: python

            tool.invoke({"query": "best laptops for programming"})

    Include AI Overview:
        .. code-block:: python

            tool.invoke({
                "query": "best laptops for programming",
                "include_aioverview": True,
                "aioverview_markdown": True
            })

    Results past page 3 (phones only):
        .. code-block:: python

            tool.invoke({
                "query": "best laptops for programming",
                "device": "mobile",
                "pages": 6,
                "infinite_scroll": True
            })
    """

    name: str = "cloro_google_search"
    description: str = (
        "A wrapper around cloro Google Search API. "
        "Extracts structured data from Google Search including organic results, "
        "People Also Ask, related searches, and optional AI Overview. "
        "Input should be a search query. "
        "Output is a JSON object with search results."
    )

    def _run(
        self,
        query: str,
        country: str = "US",
        device: str = "desktop",
        pages: int = 1,
        infinite_scroll: bool = False,
        include_aioverview: bool = False,
        aioverview_markdown: bool = False,
        include_html: bool = False,
        run_manager: CallbackManagerForToolRun | None = None,
        **kwargs: Any,
    ) -> str:
        """Use the cloro Google Search tool.

        Args:
            query: The search query string.
            country: ISO 3166-1 alpha-2 country code. Default: "US"
            device: Device type (desktop, mobile, ios or android). Default: "desktop"
            pages: Number of pages to scrape. 1-3, or up to 10 with
                infinite_scroll on a phone device. Google asks for sign-in on
                page 4 and later, so more than 3 pages without infinite_scroll
                returns a 400. Default: 1
            infinite_scroll: Phones only (device mobile, ios or android; desktop
                returns a 400). Loads pages 2 to `pages` below page 1, as
                Google's phone page does when you press "More search results",
                and returns them as one page. Every result has page 1 and
                position counts on from 1. Default: False
            include_aioverview: Include Google AI Overview. Default: False
            aioverview_markdown: Format AI Overview as markdown. Default: False
            include_html: Include raw HTML response. Default: False
            run_manager: The run manager for callbacks.
            **kwargs: Additional parameters.

        Returns:
            JSON string of search results or error message.
        """
        include = {}
        if include_aioverview:
            include["aioverview"] = {"markdown": aioverview_markdown}
        if include_html:
            include["html"] = True
        if infinite_scroll:
            kwargs["infiniteScroll"] = True

        params = build_google_search_params(
            query=query,
            country=country,
            device=device,
            pages=pages,
            include=include if include else None,
            **kwargs,
        )

        return self._make_request("/v1/monitor/google", params)


class CloroChatGPT(_CloroBaseTool):
    r"""cloro ChatGPT monitoring tool.

    Extracts structured data from ChatGPT with shopping cards, entity extraction,
    and advanced features for monitoring products, prices, and brand mentions.

    Setup:
        Install ``langchain-cloro`` and set environment variable ``CLORO_API_KEY``.

        .. code-block:: bash

            pip install -U langchain-cloro
            export CLORO_API_KEY="your-api-key"

    Instantiation:
        .. code-block:: python

            from langchain_cloro import CloroChatGPT

            tool = CloroChatGPT()

    Invocation:
        .. code-block:: python

            tool.invoke({"prompt": "What are the best sneakers under $100?"})
    """

    name: str = "cloro_chatgpt"
    description: str = (
        "A wrapper around cloro ChatGPT API. "
        "Extracts structured data from ChatGPT with shopping cards, entities, "
        "and sources. Useful for product monitoring, brand tracking, and "
        "e-commerce intelligence. "
        "Input should be a prompt. "
        "Output is a JSON object with the response and structured data."
    )

    def _run(
        self,
        prompt: str,
        country: str = "US",
        include_raw_response: bool = False,
        include_search_queries: bool = False,
        include_html: bool = False,
        include_markdown: bool = False,
        run_manager: CallbackManagerForToolRun | None = None,
        **kwargs: Any,
    ) -> str:
        """Use the cloro ChatGPT tool.

        Args:
            prompt: The prompt string.
            country: ISO 3166-1 alpha-2 country code. Default: "US"
            include_raw_response: Include raw streaming response events. Default: False
            include_search_queries: Include search fan-out queries. Default: False
            include_html: Include HTML response. Default: False
            include_markdown: Include markdown response. Default: False
            run_manager: The run manager for callbacks.
            **kwargs: Additional parameters.

        Returns:
            JSON string of the response or error message.
        """
        include = {}
        if include_raw_response:
            include["rawResponse"] = True
        if include_search_queries:
            include["searchQueries"] = True
        if include_html:
            include["html"] = True
        if include_markdown:
            include["markdown"] = True

        params = build_monitor_params(
            prompt=prompt,
            country=country,
            include=include if include else None,
            **kwargs,
        )

        return self._make_request("/v1/monitor/chatgpt", params)


class CloroGemini(_CloroBaseTool):
    r"""cloro Google Gemini monitoring tool.

    Extracts structured data from Google's Gemini AI with source citations
    and multiple output formats.

    Setup:
        Install ``langchain-cloro`` and set environment variable ``CLORO_API_KEY``.

        .. code-block:: bash

            pip install -U langchain-cloro
            export CLORO_API_KEY="your-api-key"

    Instantiation:
        .. code-block:: python

            from langchain_cloro import CloroGemini

            tool = CloroGemini()

    Invocation:
        .. code-block:: python

            tool.invoke({"prompt": "Explain quantum entanglement"})
    """

    name: str = "cloro_gemini"
    description: str = (
        "A wrapper around cloro Google Gemini API. "
        "Extracts structured data from Gemini with source citations. "
        "Input should be a prompt. "
        "Output is a JSON object with the response and sources."
    )

    def _run(
        self,
        prompt: str,
        country: str = "US",
        include_html: bool = False,
        include_markdown: bool = False,
        run_manager: CallbackManagerForToolRun | None = None,
        **kwargs: Any,
    ) -> str:
        """Use the cloro Gemini tool.

        Args:
            prompt: The prompt string.
            country: ISO 3166-1 alpha-2 country code. Default: "US"
            include_html: Include HTML response. Default: False
            include_markdown: Include markdown response. Default: False
            run_manager: The run manager for callbacks.
            **kwargs: Additional parameters.

        Returns:
            JSON string of the response or error message.
        """
        include = {}
        if include_html:
            include["html"] = True
        if include_markdown:
            include["markdown"] = True

        params = build_monitor_params(
            prompt=prompt,
            country=country,
            include=include if include else None,
            **kwargs,
        )

        return self._make_request("/v1/monitor/gemini", params)


class CloroBingAIMode(_CloroBaseTool):
    r"""cloro Bing AI Mode monitoring tool.

    Gets the answer that Bing AI Mode gives to a prompt, with its sources
    and inline citation pills.

    Setup:
        Install ``langchain-cloro`` and set environment variable ``CLORO_API_KEY``.

        .. code-block:: bash

            pip install -U langchain-cloro
            export CLORO_API_KEY="your-api-key"

    Instantiation:
        .. code-block:: python

            from langchain_cloro import CloroBingAIMode

            tool = CloroBingAIMode()

    Invocation:
        .. code-block:: python

            tool.invoke({"prompt": "What are the best project management tools?"})
    """

    name: str = "cloro_bing_aimode"
    description: str = (
        "A wrapper around cloro Bing AI Mode API. "
        "Gets the answer that Bing AI Mode gives to a prompt, with its sources "
        "and citation pills. "
        "Input should be a prompt. "
        "Output is a JSON object with the response and sources."
    )

    def _run(
        self,
        prompt: str,
        country: str = "US",
        state: str | None = None,
        include_html: bool = False,
        include_markdown: bool = False,
        run_manager: CallbackManagerForToolRun | None = None,
        **kwargs: Any,
    ) -> str:
        """Use the cloro Bing AI Mode tool.

        Args:
            prompt: The prompt string. Max 3,500 characters after URL encoding,
                fewer for non-Latin scripts.
            country: ISO 3166-1 alpha-2 country code. Default: "US"
            state: Two-letter US state code, for example "CA". Use it only with
                country "US". It adds 2 credits. Default: None
            include_html: Include HTML response. Default: False
            include_markdown: Include markdown response. Default: False
            run_manager: The run manager for callbacks.
            **kwargs: Additional parameters.

        Returns:
            JSON string of the response or error message.
        """
        include = {}
        if include_html:
            include["html"] = True
        if include_markdown:
            include["markdown"] = True
        if state:
            kwargs["state"] = state

        params = build_monitor_params(
            prompt=prompt,
            country=country,
            include=include if include else None,
            **kwargs,
        )

        return self._make_request("/v1/monitor/bing/aimode", params)


class CloroMetaAI(_CloroBaseTool):
    r"""cloro Meta AI monitoring tool.

    Gets the answer that Meta AI gives to a prompt, with its sources
    and inline citation pills.

    Setup:
        Install ``langchain-cloro`` and set environment variable ``CLORO_API_KEY``.

        .. code-block:: bash

            pip install -U langchain-cloro
            export CLORO_API_KEY="your-api-key"

    Instantiation:
        .. code-block:: python

            from langchain_cloro import CloroMetaAI

            tool = CloroMetaAI()

    Invocation:
        .. code-block:: python

            tool.invoke({"prompt": "What are the best project management tools?"})
    """

    name: str = "cloro_meta_ai"
    description: str = (
        "A wrapper around cloro Meta AI API. "
        "Gets the answer that Meta AI gives to a prompt, with its sources "
        "and citation pills. "
        "Input should be a prompt. "
        "Output is a JSON object with the response and sources."
    )

    def _run(
        self,
        prompt: str,
        country: str = "US",
        state: str | None = None,
        include_html: bool = False,
        include_markdown: bool = False,
        run_manager: CallbackManagerForToolRun | None = None,
        **kwargs: Any,
    ) -> str:
        """Use the cloro Meta AI tool.

        Args:
            prompt: The prompt string. Max 10,000 characters.
            country: ISO 3166-1 alpha-2 country code. All countries except CN
                and RU. Default: "US"
            state: Two-letter US state code, for example "CA". Use it only with
                country "US". It adds 2 credits. Default: None
            include_html: Include HTML response. Default: False
            include_markdown: Include markdown response. Default: False
            run_manager: The run manager for callbacks.
            **kwargs: Additional parameters.

        Returns:
            JSON string of the response or error message.
        """
        include = {}
        if include_html:
            include["html"] = True
        if include_markdown:
            include["markdown"] = True
        if state:
            kwargs["state"] = state

        params = build_monitor_params(
            prompt=prompt,
            country=country,
            include=include if include else None,
            **kwargs,
        )

        return self._make_request("/v1/monitor/meta-ai", params)


class CloroBingSearch(_CloroBaseTool):
    r"""cloro Bing Search tool.

    Extracts structured data from Bing Search results: the organic results and
    the optional AI Overview (the Bing AI summary), in the same shapes as
    Google Search.

    Setup:
        Install ``langchain-cloro`` and set environment variable ``CLORO_API_KEY``.

        .. code-block:: bash

            pip install -U langchain-cloro
            export CLORO_API_KEY="your-api-key"

    Instantiation:
        .. code-block:: python

            from langchain_cloro import CloroBingSearch

            tool = CloroBingSearch()

    Invocation:
        .. code-block:: python

            tool.invoke({"query": "best laptops for programming"})

    Include AI Overview:
        .. code-block:: python

            tool.invoke({
                "query": "best laptops for programming",
                "include_aioverview": True,
                "aioverview_markdown": True,
            })
    """

    name: str = "cloro_bing_search"
    description: str = (
        "A wrapper around cloro Bing Search API. "
        "Extracts structured data from Bing Search including organic results "
        "and optional AI Overview. "
        "Input should be a search query. "
        "Output is a JSON object with search results."
    )

    def _run(
        self,
        query: str,
        country: str = "US",
        pages: int = 1,
        first: int | None = None,
        include_aioverview: bool = False,
        aioverview_markdown: bool = False,
        include_html: bool = False,
        run_manager: CallbackManagerForToolRun | None = None,
        **kwargs: Any,
    ) -> str:
        """Use the cloro Bing Search tool.

        Args:
            query: The search query string. Max 3,500 characters after URL
                encoding, fewer for non-Latin scripts.
            country: ISO 3166-1 alpha-2 country code. It selects the Bing
                market. Default: "US"
            pages: Number of pages to scrape (1-10). Each page after the first
                adds 2 credits. Default: 1
            first: The result to start at, from 1. Bing shows no AI Overview
                when it is more than 1. Default: None
            include_aioverview: Include the Bing AI Overview. It adds 2 credits.
                Default: False
            aioverview_markdown: Format AI Overview as markdown. Default: False
            include_html: Include raw HTML response. Default: False
            run_manager: The run manager for callbacks.
            **kwargs: Additional parameters.

        Returns:
            JSON string of search results or error message.
        """
        include: dict[str, Any] = {}
        if include_aioverview:
            include["aioverview"] = {"markdown": aioverview_markdown}
        if include_html:
            include["html"] = True

        params: dict[str, Any] = {"query": query, "country": country, "pages": pages}
        if first is not None:
            params["first"] = first
        if include:
            params["include"] = include
        params.update(kwargs)

        return self._make_request("/v1/monitor/bing", params)


# Backwards compatibility aliases
CloroSearchRun = CloroGoogleSearch
CloroSearchResults = CloroGoogleSearch
