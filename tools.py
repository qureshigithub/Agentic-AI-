from langchain.tools import tool
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os
import logging
from dotenv import load_dotenv
from rich import print

load_dotenv()  # Sirf ek baar

# ============================================
# Logging
# ============================================
logger = logging.getLogger(__name__)

# ============================================
# Tavily Client Setup
# ============================================
tavily_api_key = os.getenv("TAVILY_API_KEY")

if not tavily_api_key:
    raise ValueError("TAVILY_API_KEY .env mein nahi mili!")

tavily = TavilyClient(api_key=tavily_api_key)

# ============================================
# Tool 1 — Web Search
# ============================================
@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on a topic.
    Returns titles, URLs and snippets."""
    try:
        results = tavily.search(query=query, max_results=5)

        if not results or not results.get('results'):
            return "No results found for this query."

        out = []
        for r in results['results']:
            out.append(
                f"Title: {r['title']}\n"
                f"URL: {r['url']}\n"
                f"Snippet: {r['content'][:200]}\n"  # 300 → 200 tokens bachao
            )

        logger.info(f"Web search complete: {len(out)} results")
        return "\n----\n".join(out)

    except Exception as e:
        logger.error(f"Web search failed: {e}")
        return f"Search failed: {str(e)}"


# ============================================
# Tool 2 — URL Scraper
# ============================================
@tool
def scrape_url(url: str) -> str:
    """Scrape and return clean text content from a given URL for deeper reading."""
    try:
        # URL validate karo
        if not url.startswith("http"):
            return "Invalid URL — must start with http or https"

        resp = requests.get(
            url,
            timeout=8,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        # Status check karo
        if resp.status_code != 200:
            return f"URL returned status code: {resp.status_code}"

        soup = BeautifulSoup(resp.text, "html.parser")

        # Noise remove karo
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)

        if not text:
            return "No readable content found on this page."

        logger.info(f"Scraping complete: {url}")
        return text[:1500]  # 3000 → 1500 rate limit ke liye

    except requests.exceptions.Timeout:
        return "URL scraping timed out after 8 seconds."

    except requests.exceptions.ConnectionError:
        return "Could not connect to URL — check internet connection."

    except Exception as e:
        logger.error(f"Scrape failed: {e}")
        return f"Could not scrape URL: {str(e)}"

# from langchain.tools import tool 
# import requests
# from bs4 import BeautifulSoup
# from tavily import TavilyClient
# import os 
# from dotenv import load_dotenv
# from rich import print
# load_dotenv()

# load_dotenv()

# tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
# @tool
# def web_search(query : str) -> str:
#     """Search the web for recent and reliable information on a topic . Returns Titles , URLs and snippets."""
#     results = tavily.search(query=query,max_results=5)

#     out = []

#     for r in results['results']:
#         out.append(
#             f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n"
#         )
    
#     return "\n----\n".join(out)

# # print(web_search("what are the recent news of war?"))

# @tool
# def scrape_url(url: str) -> str:
#     """Scrape and return clean text content from a given URL for deeper reading."""
#     try:
#         resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
#         soup = BeautifulSoup(resp.text, "html.parser")
#         for tag in soup(["script", "style", "nav", "footer"]):
#             tag.decompose()
#         return soup.get_text(separator=" ", strip=True)[:3000]
#     except Exception as e:
#         return f"Could not scrape URL: {str(e)}"