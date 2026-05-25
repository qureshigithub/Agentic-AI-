import re
import time
import logging
from tenacity import retry, wait_fixed, stop_after_attempt, retry_if_exception_type
from groq import RateLimitError
import streamlit as st

from agents import build_reader_agent, build_search_agent, writer_chain, critic_chain
from tools import web_search

# ── Logging setup (matches pipeline.py) ──────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Retry decorator (exactly as in pipeline.py) ──────────────────────────────
@retry(
    retry=retry_if_exception_type(RateLimitError),
    wait=wait_fixed(15),
    stop=stop_after_attempt(3),
    reraise=True
)
def safe_invoke(chain, inputs: dict):
    return chain.invoke(inputs)


# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResearchMind · AI Research Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ... (keep all your custom CSS – it’s unchanged) ...


# ── Helper: render a step card ────────────────────────────────────────────────
def step_card(num: str, title: str, state: str, desc: str = ""):
    status_map = {
        "waiting": ("WAITING", "status-waiting"),
        "running": ("● RUNNING", "status-running"),
        "done":    ("✓ DONE",   "status-done"),
    }
    label, cls = status_map.get(state, ("", ""))
    card_cls = {"running": "active", "done": "done"}.get(state, "")
    st.markdown(f"""
    <div class="step-card {card_cls}">
        <div class="step-header">
            <span class="step-num">{num}</span>
            <span class="step-title">{title}</span>
            <span class="step-status {cls}">{label}</span>
        </div>
        {"<div style='font-size:0.82rem;color:#706860;margin-top:0.3rem;'>"+desc+"</div>" if desc else ""}
    </div>
    """, unsafe_allow_html=True)


# ── Session state init ────────────────────────────────────────────────────────
for key in ("results", "running", "done"):
    if key not in st.session_state:
        st.session_state[key] = {} if key == "results" else False


# ── Hero section (unchanged) ──────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-eyebrow">Multi-Agent AI System</div>
    <h1>Research<span>Mind</span></h1>
    <p class="hero-sub">
        Four specialized AI agents collaborate — searching, scraping, writing,
        and critiquing — to deliver a polished research report on any topic.
    </p>
</div>
<div class="divider"></div>
""", unsafe_allow_html=True)


# ── Layout: input left, pipeline right ───────────────────────────────────────
col_input, col_spacer, col_pipeline = st.columns([5, 0.5, 4])

with col_input:
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    topic = st.text_input(
        "Research Topic",
        placeholder="e.g. Quantum computing breakthroughs in 2025",
        key="topic_input",
        label_visibility="visible",
    )
    run_btn = st.button("⚡  Run Research Pipeline", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Example chips (unchanged)
    st.markdown("""
    <div style="display:flex;gap:0.5rem;flex-wrap:wrap;margin-bottom:1.5rem;">
        <span style="font-family:'DM Mono',monospace;font-size:0.68rem;color:#605850;letter-spacing:0.1em;">TRY →</span>
    """, unsafe_allow_html=True)
    examples = ["LLM agents 2025", "CRISPR gene editing", "Fusion energy progress"]
    for ex in examples:
        st.markdown(f"""
        <span style="
            background:rgba(255,255,255,0.04);
            border:1px solid rgba(255,255,255,0.08);
            border-radius:6px;
            padding:0.25rem 0.7rem;
            font-size:0.75rem;
            color:#a09890;
            font-family:'DM Sans',sans-serif;
            cursor:default;
        ">{ex}</span>
        """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col_pipeline:
    st.markdown('<div class="section-heading">Pipeline</div>', unsafe_allow_html=True)

    r = st.session_state.results
    done = st.session_state.done

    def s(step):
        if not r:
            return "waiting"
        steps = ["search", "reader", "writer", "critic"]
        if step in r:
            return "done"
        if st.session_state.running:
            for i, k in enumerate(steps):
                if k not in r:
                    return "running" if k == step else "waiting"
        return "waiting"

    step_card("01", "Search Agent",  s("search"), "Gathers recent web information")
    step_card("02", "Reader Agent",  s("reader"), "Scrapes & extracts deep content")
    step_card("03", "Writer Chain",  s("writer"), "Drafts the full research report")
    step_card("04", "Critic Chain",  s("critic"), "Reviews & scores the report")


# ── Run pipeline (now matches pipeline.py logic) ──────────────────────────────
if run_btn:
    if not topic.strip():
        st.warning("Please enter a research topic first.")
    else:
        st.session_state.results = {}
        st.session_state.running = True
        st.session_state.done = False
        st.rerun()

if st.session_state.running and not st.session_state.done:
    results = {}
    topic_val = st.session_state.topic_input
    raw_tavily = ""          # will hold the direct web_search output
    urls = []                # extracted URLs

    # ──────────────────────────────────────────────────────────────────────────
    # Step 1: Search Agent + direct Tavily call
    # ──────────────────────────────────────────────────────────────────────────
    with st.spinner("🔍  Search Agent is working…"):
        # ✅ First: direct Tavily call to guarantee URLs
        try:
            raw_tavily = web_search.invoke({"query": topic_val})
            urls = re.findall(r'URL:\s*(https?://[^\s\n]+)', raw_tavily)
            logger.info(f"Extracted URLs: {urls}")
        except Exception as e:
            logger.error(f"Direct Tavily call failed: {e}")
            raw_tavily = ""
            urls = []

        # ✅ Second: search agent for summarised content (fallback to raw Tavily)
        try:
            search_agent = build_search_agent()
            sr = safe_invoke(search_agent, {
                "messages": [("user", f"Search ONCE for: {topic_val}")]
            })
            results["search"] = sr['messages'][-1].content
        except Exception as e:
            logger.error(f"Search agent failed: {e}")
            results["search"] = raw_tavily if raw_tavily else f"Search failed: {str(e)}"

        st.session_state.results = dict(results)
        time.sleep(5)        # gentle pause (mirrors pipeline.py)
        st.rerun() if False else None   # dummy to keep indentation

    # ──────────────────────────────────────────────────────────────────────────
    # Step 2: Reader Agent (uses extracted URL if available)
    # ──────────────────────────────────────────────────────────────────────────
    with st.spinner("📄  Reader Agent is scraping top resources…"):
        try:
            if urls:
                target_url = urls[0]
                logger.info(f"Scraping URL: {target_url}")
                reader_agent = build_reader_agent()
                rr = safe_invoke(reader_agent, {
                    "messages": [("user",
                        f"Call scrape_url tool ONCE on this URL:\n{target_url}"
                    )]
                })
                results["reader"] = rr['messages'][-1].content
            else:
                # Fallback: use raw Tavily content
                logger.warning("No URLs found – using raw Tavily content as reader output")
                results["reader"] = raw_tavily if raw_tavily else "No content available"

        except Exception as e:
            logger.error(f"Reader agent failed: {e}")
            results["reader"] = raw_tavily if raw_tavily else results.get('search', '')

        st.session_state.results = dict(results)
        time.sleep(5)

    # ──────────────────────────────────────────────────────────────────────────
    # Step 3: Writer Chain
    # ──────────────────────────────────────────────────────────────────────────
    with st.spinner("✍️  Writer is drafting the report…"):
        research_combined = (
            f"SEARCH RESULTS:\n{results['search'][:800]}\n\n"
            f"SCRAPED CONTENT:\n{results['reader'][:800]}"
        )
        try:
            results["writer"] = safe_invoke(writer_chain, {
                "topic": topic_val,
                "research": research_combined
            })
        except Exception as e:
            logger.error(f"Writer chain failed: {e}")
            results["writer"] = f"Report generation failed: {str(e)}"

        st.session_state.results = dict(results)
        time.sleep(15)       # pipeline.py waits 15s before critic

    # ──────────────────────────────────────────────────────────────────────────
    # Step 4: Critic Chain
    # ──────────────────────────────────────────────────────────────────────────
    with st.spinner("🧐  Critic is reviewing the report…"):
        try:
            results["critic"] = safe_invoke(critic_chain, {
                "report": results["writer"][:1500]
            })
        except RateLimitError:
            results["critic"] = "Rate limit — run again after 1 minute."
        except Exception as e:
            logger.error(f"Critic chain failed: {e}")
            results["critic"] = f"Critic failed: {str(e)}"

        st.session_state.results = dict(results)

    # Pipeline finished
    st.session_state.running = False
    st.session_state.done = True
    st.rerun()


# ── Results display (unchanged) ───────────────────────────────────────────────
r = st.session_state.results

if r:
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">Results</div>', unsafe_allow_html=True)

    # Raw outputs in expanders
    if "search" in r:
        with st.expander("🔍 Search Results (raw)", expanded=False):
            st.markdown(f'<div class="result-panel"><div class="result-panel-title">Search Agent Output</div>'
                        f'<div class="result-content">{r["search"]}</div></div>', unsafe_allow_html=True)

    if "reader" in r:
        with st.expander("📄 Scraped Content (raw)", expanded=False):
            st.markdown(f'<div class="result-panel"><div class="result-panel-title">Reader Agent Output</div>'
                        f'<div class="result-content">{r["reader"]}</div></div>', unsafe_allow_html=True)

    # Final report
    if "writer" in r:
        st.markdown("""
        <div class="report-panel">
            <div class="panel-label orange">📝 Final Research Report</div>
        """, unsafe_allow_html=True)
        st.markdown(r["writer"])
        st.markdown("</div>", unsafe_allow_html=True)

        st.download_button(
            label="⬇  Download Report (.md)",
            data=r["writer"],
            file_name=f"research_report_{int(time.time())}.md",
            mime="text/markdown",
        )

    # Critic feedback
    if "critic" in r:
        st.markdown("""
        <div class="feedback-panel">
            <div class="panel-label green">🧐 Critic Feedback</div>
        """, unsafe_allow_html=True)
        st.markdown(r["critic"])
        st.markdown("</div>", unsafe_allow_html=True)


# ── Footer (unchanged) ────────────────────────────────────────────────────────
st.markdown("""
<div class="notice">
    ResearchMind · Powered by LangChain multi-agent pipeline · Built with Streamlit
</div>
""", unsafe_allow_html=True)