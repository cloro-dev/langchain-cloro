"""LangChain integration tests for cloro tools.

This module contains integration tests required by LangChain for tool integrations.
These tests make actual API calls to verify the tools work correctly.

To run these tests:
1. Set the CLORO_API_KEY environment variable with a valid cloro API key
2. Run: pytest tests/integration_tests/test_tools.py

Example:
    export CLORO_API_KEY="your-api-key"
    pytest tests/integration_tests/test_tools.py -v

See https://docs.langchain.com/oss/python/contributing/standard-tests-langchain
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_tests.integration_tests import ToolsIntegrationTests

from langchain_cloro import (
    CloroBingAIMode,
    CloroBingSearch,
    CloroChatGPT,
    CloroGemini,
    CloroGoogleSearch,
    CloroMetaAI,
)


class TestCloroGoogleSearchIntegration(ToolsIntegrationTests):
    """LangChain integration tests for CloroGoogleSearch."""

    @property
    def tool_constructor(self) -> type[CloroGoogleSearch]:
        """Return the CloroGoogleSearch tool class."""
        return CloroGoogleSearch

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        """Return parameters for tool construction.

        Uses CLORO_API_KEY from environment variable.
        """
        return {}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        """Return example parameters for tool invocation."""
        return {"query": "best laptops for programming"}


class TestCloroChatGPTIntegration(ToolsIntegrationTests):
    """LangChain integration tests for CloroChatGPT."""

    @property
    def tool_constructor(self) -> type[CloroChatGPT]:
        """Return the CloroChatGPT tool class."""
        return CloroChatGPT

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        """Return parameters for tool construction.

        Uses CLORO_API_KEY from environment variable.
        """
        return {}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        """Return example parameters for tool invocation."""
        return {"prompt": "What are the best sneakers under $100?"}


class TestCloroGeminiIntegration(ToolsIntegrationTests):
    """LangChain integration tests for CloroGemini."""

    @property
    def tool_constructor(self) -> type[CloroGemini]:
        """Return the CloroGemini tool class."""
        return CloroGemini

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        """Return parameters for tool construction.

        Uses CLORO_API_KEY from environment variable.
        """
        return {}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        """Return example parameters for tool invocation."""
        return {"prompt": "Explain quantum entanglement"}


class TestCloroBingAIModeIntegration(ToolsIntegrationTests):
    """LangChain integration tests for CloroBingAIMode."""

    @property
    def tool_constructor(self) -> type[CloroBingAIMode]:
        """Return the CloroBingAIMode tool class."""
        return CloroBingAIMode

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        """Return parameters for tool construction.

        Uses CLORO_API_KEY from environment variable.
        """
        return {}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        """Return example parameters for tool invocation."""
        return {"prompt": "What are the best project management tools?"}


class TestCloroBingSearchIntegration(ToolsIntegrationTests):
    """LangChain integration tests for CloroBingSearch."""

    @property
    def tool_constructor(self) -> type[CloroBingSearch]:
        """Return the CloroBingSearch tool class."""
        return CloroBingSearch

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        """Return parameters for tool construction.

        Uses CLORO_API_KEY from environment variable.
        """
        return {}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        """Return example parameters for tool invocation."""
        return {"query": "best project management tools"}


class TestCloroMetaAIIntegration(ToolsIntegrationTests):
    """LangChain integration tests for CloroMetaAI."""

    @property
    def tool_constructor(self) -> type[CloroMetaAI]:
        """Return the CloroMetaAI tool class."""
        return CloroMetaAI

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        """Return parameters for tool construction.

        Uses CLORO_API_KEY from environment variable.
        """
        return {}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        """Return example parameters for tool invocation."""
        return {"prompt": "What are the best project management tools?"}
