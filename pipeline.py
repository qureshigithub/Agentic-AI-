import re
import time
import logging
from tenacity import retry, wait_fixed, stop_after_attempt, retry_if_exception_type
from groq import RateLimitError
from agents import build_reader_agent, build_search_agent, writer_chain, critic_chain
from tools import web_search

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@retry(
    retry=retry_if_exception_type(RateLimitError),
    wait=wait_fixed(15),
    stop=stop_after_attempt(3),
    reraise=True
)
def safe_invoke(chain, inputs: dict):
    return chain.invoke(inputs)

def run_research_pipeline(topic: str) -> dict:

    state = {}

    # ------------------------------------------
    # Step 1 — Search Agent
    # ------------------------------------------
    print("\n" + " =" * 50)
    print("step 1 - search agent is working ...")
    print("=" * 50)

    # ✅ Pehle Tavily direct call karo — guaranteed URLs
    raw_tavily = ""
    try:
        raw_tavily = web_search.invoke({"query": topic})
        state['urls'] = re.findall(r'URL:\s*(https?://[^\s\n]+)', raw_tavily)
        print("\n📎 Real URLs found:", state['urls'])
    except Exception as e:
        logger.error(f"Tavily direct call failed: {e}")
        state['urls'] = []

    # Search Agent — sirf summary ke liye
    try:
        search_agent = build_search_agent()
        search_result = search_agent.invoke({
            "messages": [("user", f"Search ONCE for: {topic}")]
        })
        state["search_results"] = search_result['messages'][-1].content
        print("\n Search result:\n", state['search_results'])

    except Exception as e:
        logger.error(f"Step 1 agent failed: {e}")
        # ✅ Fallback — raw_tavily use karo
        state["search_results"] = raw_tavily if raw_tavily else f"Search failed: {str(e)}"

    time.sleep(5)

    # ------------------------------------------
    # Step 2 — Reader Agent
    # ------------------------------------------
    print("\n" + " =" * 50)
    print("step 2 - Reader agent is scraping top resources ...")
    print("=" * 50)

    try:
        if state.get('urls'):
            target_url = state['urls'][0]
            print(f"\n🔗 Scraping: {target_url}")

            reader_agent = build_reader_agent()
            reader_result = reader_agent.invoke({
                "messages": [("user",
                    f"Call scrape_url tool ONCE on this URL:\n{target_url}"
                )]
            })
            state['scraped_content'] = reader_result['messages'][-1].content

        else:
            # ✅ raw_tavily guaranteed available hai ab
            print("\n⚠️ No URLs — using Tavily content")
            state['scraped_content'] = raw_tavily

        print("\n Scraped content:\n", state['scraped_content'][:400])

    except Exception as e:
        logger.error(f"Step 2 failed: {e}")
        state['scraped_content'] = raw_tavily if raw_tavily else state.get('search_results', '')

    time.sleep(5)

    # ------------------------------------------
    # Step 3 — Writer Chain
    # ------------------------------------------
    print("\n" + " =" * 50)
    print("step 3 - Writer is drafting the report ...")
    print("=" * 50)

    try:
        research_combined = (
            f"SEARCH RESULTS:\n{state['search_results'][:800]}\n\n"
            f"SCRAPED CONTENT:\n{state['scraped_content'][:800]}"
        )

        state["report"] = safe_invoke(writer_chain, {
            "topic": topic,
            "research": research_combined
        })
        print("\n Final Report:\n", state['report'])

    except Exception as e:
        logger.error(f"Step 3 failed: {e}")
        state["report"] = f"Report failed: {str(e)}"

    print("\n⏳ Waiting 15s before critic...")
    time.sleep(15)

    # ------------------------------------------
    # Step 4 — Critic Chain
    # ------------------------------------------
    print("\n" + " =" * 50)
    print("step 4 - critic is reviewing the report ...")
    print("=" * 50)

    try:
        state["feedback"] = safe_invoke(critic_chain, {
            "report": state['report'][:1500]
        })
        print("\n Critic Report:\n", state["feedback"])

    except RateLimitError:
        state["feedback"] = "Rate limit — run again after 1 minute."

    except Exception as e:
        logger.error(f"Step 4 failed: {e}")
        state["feedback"] = f"Critic failed: {str(e)}"

    return state

if __name__ == "__main__":
    topic = input("\n Enter a research topic: ")
    run_research_pipeline(topic)