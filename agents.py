import os
import logging
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search, scrape_url
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================
# Model Setup
# ============================================
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

critic_llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY")
)

# ============================================
# Agent 1 — Search Agent
# ============================================
def build_search_agent():
    try:
        agent = create_agent(
            model=llm,
            tools=[web_search],
            system_prompt="""You are a research assistant.
RULES:
1. Call web_search tool ONCE only
2. Return the raw output exactly as received
3. Do NOT call web_search again after first result
4. Do NOT summarize — return complete raw output""",
        )
        logger.info("Search agent ready!")
        return agent
    except Exception as e:
        logger.error(f"Search agent error: {e}")
        raise

# ============================================
# Agent 2 — Reader Agent  
# ============================================
def build_reader_agent():
    try:
        agent = create_agent(
            model=llm,
            tools=[scrape_url],
            system_prompt="""You are a web scraper.
RULES:
1. You have ONLY scrape_url tool
2. Call scrape_url ONCE on the given URL
3. Return exact content from scrape_url
4. NEVER use brave_search or any other tool
5. NEVER make up content""",
        )
        logger.info("Reader agent ready!")
        return agent
    except Exception as e:
        logger.error(f"Reader agent error: {e}")
        raise

# ============================================
# Writer Chain
# ============================================
writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""),
])

writer_chain = writer_prompt | llm | StrOutputParser()

# ============================================
# Critic Chain — chota model
# ============================================
critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = critic_prompt | critic_llm | StrOutputParser()