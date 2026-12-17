# langchain-cloro

This package contains the LangChain integration for [cloro](https://cloro.com/), the API for AI answers. cloro covers nine engines: ChatGPT, Google Search, Google News, Google AI Overview, Google AI Mode, Gemini, Bing Search, Bing AI Mode (Copilot Search in Bing) and Meta AI. This package has tools for ChatGPT, Google Search (with AI Overview), Gemini, Bing Search, Bing AI Mode and Meta AI.

## Installation

```bash
pip install langchain-cloro
```

## Setup

You'll need a cloro API key. Get one at [https://cloro.com](https://cloro.com/).

Set the API key as an environment variable:

```bash
export CLORO_API_KEY="your-api-key-here"
```

Or pass it directly when initializing:

```python
from langchain_cloro import CloroGoogleSearch

tool = CloroGoogleSearch(cloro_api_key="your-api-key-here")
```

## Available Tools

### CloroGoogleSearch

Extract structured data from Google Search results, including organic results, People Also Ask questions, related searches, and optional AI Overview data.

```python
from langchain_cloro import CloroGoogleSearch

tool = CloroGoogleSearch()

# Basic search
results = tool.invoke({"query": "best laptops for programming"})

# With AI Overview
results = tool.invoke({
    "query": "best laptops for programming",
    "include_aioverview": True,
    "aioverview_markdown": True
})

# Multiple pages
results = tool.invoke({
    "query": "python tutorials",
    "pages": 3,
    "country": "US",
    "device": "desktop"
})

# Results past page 3: phones only, returned as one page
results = tool.invoke({
    "query": "python tutorials",
    "pages": 6,
    "device": "mobile",
    "infinite_scroll": True
})
```

**Parameters:**
- `query` (str, required): The search query
- `country` (str): ISO 3166-1 alpha-2 country code. Default: "US"
- `device` (str): "desktop", "mobile", "ios" or "android". Default: "desktop"
- `pages` (int): Number of pages to scrape. 1-3 on every device: Google asks for sign-in on page 4 and later, so more pages return a 400. Up to 10 with `infinite_scroll` on a phone. Default: 1
- `infinite_scroll` (bool): Phones only (`device` "mobile", "ios" or "android"; "desktop" returns a 400). Loads pages 2 to `pages` below page 1, as Google's phone page does when you press "More search results", and returns them as one page. Every result has `page` 1 and `position` counts on from 1. Costs the same as the same number of `pages`. Default: False
- `include_aioverview` (bool): Include Google AI Overview. Default: False
- `aioverview_markdown` (bool): Format AI Overview as markdown. Default: False
- `include_html` (bool): Include raw HTML response. Default: False

### CloroChatGPT

Extract structured data from ChatGPT with shopping cards, entity extraction, and advanced features for monitoring products, prices, and brand mentions.

```python
from langchain_cloro import CloroChatGPT

tool = CloroChatGPT()

# Basic query
results = tool.invoke({"prompt": "What are the best sneakers under $100?"})

# With shopping card data
results = tool.invoke({
    "prompt": "best running shoes",
    "include_raw_response": True,
    "include_search_queries": True
})
```

**Parameters:**
- `prompt` (str, required): The prompt/query
- `country` (str): ISO 3166-1 alpha-2 country code. Default: "US"
- `include_raw_response` (bool): Include raw streaming response events. Default: False
- `include_search_queries` (bool): Include search fan-out queries. Default: False
- `include_html` (bool): Include HTML response. Default: False
- `include_markdown` (bool): Include markdown response. Default: False

### CloroGemini

Extract structured data from Google's Gemini AI with source citations and multiple output formats.

```python
from langchain_cloro import CloroGemini

tool = CloroGemini()

results = tool.invoke({"prompt": "Explain quantum entanglement"})
```

**Parameters:**
- `prompt` (str, required): The prompt/query
- `country` (str): ISO 3166-1 alpha-2 country code. Default: "US"
- `include_html` (bool): Include HTML response. Default: False
- `include_markdown` (bool): Include markdown response. Default: False

### CloroBingAIMode

Get the answer that Bing AI Mode gives to a prompt, with its sources and inline citation pills.

```python
from langchain_cloro import CloroBingAIMode

tool = CloroBingAIMode()

results = tool.invoke({"prompt": "What are the best project management tools?"})

# From a US state, with the answer as Markdown
results = tool.invoke({
    "prompt": "best pizza near me",
    "country": "US",
    "state": "NY",
    "include_markdown": True
})
```

**Parameters:**
- `prompt` (str, required): The prompt/query. Max 3,500 characters after URL encoding (fewer for non-Latin scripts)
- `country` (str): ISO 3166-1 alpha-2 country code. Default: "US"
- `state` (str): Two-letter US state code. Use it only with country "US". Default: None
- `include_html` (bool): Include HTML response. Default: False
- `include_markdown` (bool): Include markdown response. Default: False

The response `result` has `text`, `sources`, `citationPills`, and `markdown` or `html` when you ask for them. A request costs 4 credits, plus 2 for a sync request, plus 2 for a US state.

### CloroBingSearch

Get the Bing results with the AI Overview: the organic results and, when you ask for it and Bing shows one, the Bing AI summary.

```python
from langchain_cloro import CloroBingSearch

tool = CloroBingSearch()

# Basic search
results = tool.invoke({"query": "best laptops for programming"})

# With AI Overview
results = tool.invoke({
    "query": "best laptops for programming",
    "country": "GB",
    "include_aioverview": True,
    "aioverview_markdown": True
})
```

**Parameters:**
- `query` (str, required): The search query. Max 3,500 characters after URL encoding (fewer for non-Latin scripts)
- `country` (str): ISO 3166-1 alpha-2 country code. It selects the Bing market. Default: "US"
- `pages` (int): Number of pages to scrape (1-10). Each page after the first adds 2 credits. Default: 1
- `first` (int): The result to start at, from 1. Bing shows no AI Overview when it is more than 1. Default: None
- `include_aioverview` (bool): Include the Bing AI Overview. Default: False
- `aioverview_markdown` (bool): Format AI Overview as markdown. Default: False
- `include_html` (bool): Include raw HTML response. Default: False

The response `result` has `organicResults`, `ads` when the page has ads, `aioverview` when you ask for it and Bing shows one, and `html` when you ask for it. `organicResults`, `ads` and `aioverview` have the same shape as in `CloroGoogleSearch`. Bing Search has no `device`. A request costs 3 credits, plus 2 for a sync request, plus 2 for each page after the first, plus 2 for the AI Overview.

### CloroMetaAI

Get the answer that Meta AI gives to a prompt, with its sources and inline citation pills.

```python
from langchain_cloro import CloroMetaAI

tool = CloroMetaAI()

results = tool.invoke({"prompt": "What are the best project management tools?"})

# From a US state, with the answer as Markdown
results = tool.invoke({
    "prompt": "best pizza near me",
    "country": "US",
    "state": "NY",
    "include_markdown": True
})
```

**Parameters:**
- `prompt` (str, required): The prompt/query. Max 10,000 characters
- `country` (str): ISO 3166-1 alpha-2 country code. All countries except CN and RU. Default: "US"
- `state` (str): Two-letter US state code. Use it only with country "US". Default: None
- `include_html` (bool): Include HTML response. Default: False
- `include_markdown` (bool): Include markdown response. Default: False

The response `result` has `text`, `sources`, `citationPills`, and `markdown` or `html` when you ask for them. A request costs 4 credits, plus 2 for a sync request, plus 2 for a US state. Meta AI gives no answer to some "best X" product prompts. Those requests fail, and a retry does not help.

### get_countries Utility

Get list of supported country codes for specific AI providers.

```python
from langchain_cloro import get_countries

# Get all countries
all_countries = get_countries()

# Get countries for specific model
chatgpt_countries = get_countries(model="chatgpt")
google_countries = get_countries(model="google")
```

## Usage with LangChain Agents

### With an Agent

Requires `langchain` 1.0 or later and the package of your model provider, for example `pip install langchain langchain-anthropic`.

```python
from langchain.agents import create_agent
from langchain_cloro import CloroGoogleSearch, CloroChatGPT

agent = create_agent(
    "anthropic:claude-sonnet-5-5",
    tools=[CloroGoogleSearch(), CloroChatGPT()],
)

agent.invoke({"messages": [{"role": "user", "content": "What are the latest developments in AI?"}]})
```

### Always include the AI Overview

`include_aioverview` is an argument of each call, and it is off by default. When you give an agent `CloroGoogleSearch` directly, the model decides whether to ask for the AI Overview. To get it on every call, wrap the tool. The wrapper below also gives the model only the AI Overview and the result snippets, not the full JSON response:

```python
import json

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_cloro import CloroGoogleSearch

search = CloroGoogleSearch()


@tool
def google_search(query: str) -> str:
    """Search Google. Returns Google's AI Overview and the snippets of the top results."""
    data = json.loads(search.invoke({"query": query, "include_aioverview": True, "aioverview_markdown": True}))
    if "error" in data:
        return data["error"]
    result = data["result"]
    overview = (result.get("aioverview") or {}).get("markdown", "")
    snippets = [r.get("snippet", "") for r in result.get("organicResults", [])]
    return "\n\n".join([overview, *snippets])


agent = create_agent("anthropic:claude-sonnet-5-5", tools=[google_search])
```

### With LCEL

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI
from langchain_cloro import CloroChatGPT

chatgpt = CloroChatGPT()

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer based on the AI's response:\n\n{response}"),
    ("user", "{question}")
])

chain = {
    "response": lambda x: chatgpt.invoke({"prompt": x["question"]}),
    "question": lambda x: x["question"]
} | prompt | ChatOpenAI() | StrOutputParser()

response = chain.invoke({"question": "What is LangChain?"})
print(response)
```

### Multiple Tools Example

```python
from langchain_cloro import (
    CloroGoogleSearch,
    CloroChatGPT,
    CloroGemini,
    CloroBingAIMode,
    CloroBingSearch,
    CloroMetaAI,
)

tools = [
    CloroGoogleSearch(),  # For search queries
    CloroChatGPT(),      # For shopping/product queries
    CloroGemini(),       # For general AI queries
    CloroBingAIMode(),   # For Bing AI answers with citations
    CloroBingSearch(),   # For Bing search results with the AI Overview
    CloroMetaAI(),       # For Meta AI answers with citations
]
```

## Supported Country Codes

Use the `get_countries()` utility to fetch supported countries:

```python
from langchain_cloro import get_countries

# Check which countries are available for each model
models = ["google", "chatgpt", "gemini", "bing_aimode", "bing", "meta_ai"]

for model in models:
    countries = get_countries(model=model)
    print(f"{model}: {len(countries)} countries")
```

## Development

### Running Tests

```bash
# Unit tests
pytest tests/unit_tests -v

# Linting
ruff check .
ruff format .

# Type checking
mypy langchain_cloro
```

### Release

The [Publish workflow](.github/workflows/publish.yml) publishes the package to PyPI when a version tag is pushed. It uses PyPI Trusted Publishing, so you do not need a PyPI token.

1. Increase `version` in `pyproject.toml` and commit the change.
2. Tag the commit with the same version and push the commit and the tag. The workflow runs the unit tests, builds and publishes:

   ```bash
   git tag v0.3.2
   git push origin main v0.3.2
   ```

## API Reference

For detailed API documentation, see [https://cloro.com/docs](https://cloro.com/docs/).

## License

MIT

## Links

- Documentation: [https://cloro.com/docs](https://cloro.com/docs/)
- Source: [https://github.com/cloro-dev/langchain-cloro](https://github.com/cloro-dev/langchain-cloro)
- cloro API: [https://cloro.com](https://cloro.com/)
