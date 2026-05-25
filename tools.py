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
    """Scrape and return clean text content from a given URL for deeper reading.
    Rejects YouTube URLs automatically and uses realistic browser headers."""
    
    # 1️⃣ YouTube URLs  reject 
    if "youtube.com" in url or "youtu.be" in url:
        return "[ERROR] YouTube URLs cannot be scraped (blocked by platform). Please use a news or article URL instead."

    # 2️⃣ Real Chrome browser headers 
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Cache-Control": "max-age=0",
    }

    try:
        # URL validation
        if not url.startswith(("http://", "https://")):
            return "[ERROR] Invalid URL — must start with http or https"

        # Session used (headers persistent rahenge)
        session = requests.Session()
        session.headers.update(headers)
        
        # Timeout 10 seconds
        resp = session.get(url, timeout=10)
        
        # HTTP error codes handle
        if resp.status_code == 403:
            return "[ERROR] Access forbidden (403). This website blocks automated scraping. Try a different source (e.g., news site)."
        elif resp.status_code == 404:
            return "[ERROR] Page not found (404). URL may be broken."
        elif resp.status_code != 200:
            return f"[ERROR] URL returned status code: {resp.status_code}"

        # Parse HTML
        soup = BeautifulSoup(resp.text, "html.parser")

        # Noise remove 
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            tag.decompose()

        # Text extract 
        text = soup.get_text(separator=" ", strip=True)

        if not text or len(text) < 50:
            return "[WARNING] No meaningful text content found on this page."

        logger.info(f"Scraping success: {url} → {len(text)} chars")
        return text[:2000]

    except requests.exceptions.Timeout:
        return "[ERROR] Request timed out after 10 seconds."
    except requests.exceptions.ConnectionError:
        return "[ERROR] Could not connect to URL — check internet or domain."
    except Exception as e:
        logger.error(f"Scrape failed for {url}: {e}")
        return f"[ERROR] Unexpected error: {str(e)}"