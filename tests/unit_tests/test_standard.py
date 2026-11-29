"""LangChain standard tests for cloro tools.

This module contains standard tests required by LangChain for tool integrations.
See https://docs.langchain.com/oss/python/contributing/standard-tests-langchain
"""

from __future__ import annotations

from typing import Any
from unittest import mock

import pytest
from langchain_tests.unit_tests.tools import ToolsUnitTests

from langchain_cloro import (
    CloroBingAIMode,
    CloroBingSearch,
    CloroChatGPT,
    CloroGemini,
    CloroGoogleSearch,
    CloroMetaAI,
)


class TestCloroGoogleSearchStandard(ToolsUnitTests):
    """LangChain standard tests for CloroGoogleSearch."""

    @property
    def tool_constructor(self) -> type[CloroGoogleSearch]:
        """Return the CloroGoogleSearch tool class."""
        return CloroGoogleSearch

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        """Return parameters for tool construction."""
        return {
            "cloro_api_key": "test-api-key",
        }

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        """Return example parameters for tool invocation."""
        return {"query": "test query"}

    @property
    def init_from_env_params(
        self,
    ) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        """Return params for environment variable initialization test."""
        return (
            {"CLORO_API_KEY": "env-api-key"},
            {},
            {"cloro_api_key": "env-api-key"},
        )


class TestCloroChatGPTStandard(ToolsUnitTests):
    """LangChain standard tests for CloroChatGPT."""

    @property
    def tool_constructor(self) -> type[CloroChatGPT]:
        """Return the CloroChatGPT tool class."""
        return CloroChatGPT

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        """Return parameters for tool construction."""
        return {
            "cloro_api_key": "test-api-key",
        }

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        """Return example parameters for tool invocation."""
        return {"prompt": "test prompt"}

    @property
    def init_from_env_params(
        self,
    ) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        """Return params for environment variable initialization test."""
        return (
            {"CLORO_API_KEY": "env-api-key"},
            {},
            {"cloro_api_key": "env-api-key"},
        )


class TestCloroGeminiStandard(ToolsUnitTests):
    """LangChain standard tests for CloroGemini."""

    @property
    def tool_constructor(self) -> type[CloroGemini]:
        """Return the CloroGemini tool class."""
        return CloroGemini

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        """Return parameters for tool construction."""
        return {
            "cloro_api_key": "test-api-key",
        }

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        """Return example parameters for tool invocation."""
        return {"prompt": "test prompt"}

    @property
    def init_from_env_params(
        self,
    ) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        """Return params for environment variable initialization test."""
        return (
            {"CLORO_API_KEY": "env-api-key"},
            {},
            {"cloro_api_key": "env-api-key"},
        )


class TestCloroBingAIModeStandard(ToolsUnitTests):
    """LangChain standard tests for CloroBingAIMode."""

    @property
    def tool_constructor(self) -> type[CloroBingAIMode]:
        """Return the CloroBingAIMode tool class."""
        return CloroBingAIMode

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        """Return parameters for tool construction."""
        return {
            "cloro_api_key": "test-api-key",
        }

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        """Return example parameters for tool invocation."""
        return {"prompt": "test prompt"}

    @property
    def init_from_env_params(
        self,
    ) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        """Return params for environment variable initialization test."""
        return (
            {"CLORO_API_KEY": "env-api-key"},
            {},
            {"cloro_api_key": "env-api-key"},
        )


class TestCloroBingSearchStandard(ToolsUnitTests):
    """LangChain standard tests for CloroBingSearch."""

    @property
    def tool_constructor(self) -> type[CloroBingSearch]:
        """Return the CloroBingSearch tool class."""
        return CloroBingSearch

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        """Return parameters for tool construction."""
        return {
            "cloro_api_key": "test-api-key",
        }

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        """Return example parameters for tool invocation."""
        return {"query": "test query"}

    @property
    def init_from_env_params(
        self,
    ) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        """Return params for environment variable initialization test."""
        return (
            {"CLORO_API_KEY": "env-api-key"},
            {},
            {"cloro_api_key": "env-api-key"},
        )


class TestCloroMetaAIStandard(ToolsUnitTests):
    """LangChain standard tests for CloroMetaAI."""

    @property
    def tool_constructor(self) -> type[CloroMetaAI]:
        """Return the CloroMetaAI tool class."""
        return CloroMetaAI

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        """Return parameters for tool construction."""
        return {
            "cloro_api_key": "test-api-key",
        }

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        """Return example parameters for tool invocation."""
        return {"prompt": "test prompt"}

    @property
    def init_from_env_params(
        self,
    ) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
        """Return params for environment variable initialization test."""
        return (
            {"CLORO_API_KEY": "env-api-key"},
            {},
            {"cloro_api_key": "env-api-key"},
        )
