import asyncio
import os
import traceback
from typing import List
from aiolimiter import AsyncLimiter
from dotenv import load_dotenv
from bs4 import BeautifulSoup

from utils import fetch_with_scraperapi
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

SCRAPERAPI_KEY = os.getenv("SCRAPERAPI_API_KEY")
GEMINI_KEY = os.getenv("GOOGLE_API_KEY")

scraperapi_limiter = AsyncLimiter(1, 10)
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0)

def get_reddit_links_from_google(query: str, limit: int = 3) -> List[str]:
    google_url = f"https://www.google.com/search?q=site:reddit.com+{query}&tbs=qdr:w"
    html = fetch_with_scraperapi(google_url)
    soup = BeautifulSoup(html, "html.parser")
    links = []
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "reddit.com" in href and "/comments/" in href and href not in links:
            links.append(href)
        if len(links) >= limit:
            break
    return links

def fetch_reddit_thread_content(url: str) -> str:
    try:
        return fetch_with_scraperapi(url)
    except Exception as e:
        return f"Error fetching Reddit thread: {e}"

async def summarize_with_gemini(content: str, topic: str) -> str:
    try:
        soup = BeautifulSoup(content, "html.parser")
        text_blocks = [t.get_text(strip=True) for t in soup.find_all("p")]
        thread_text = "\n".join(text_blocks)[:5000]
        prompt = (
            f"Summarize the following recent Reddit discussion about '{topic}'. "
            "Include main discussion points, sentiment trends, and notable user comments.\n\n"
            f"{thread_text}"
        )
        response = await llm.ainvoke(prompt)
        return response.content
    except Exception as e:
        return f"Error during summarization: {e}"

async def process_topic_with_scraperapi(topic: str) -> str:
    async with scraperapi_limiter:
        try:
            thread_links = get_reddit_links_from_google(topic)
            if not thread_links:
                return f"No recent Reddit threads found for '{topic}'."
            summaries = []
            for link in thread_links:
                html_content = fetch_reddit_thread_content(link)
                if "Error" in html_content:
                    summaries.append(html_content)
                    continue
                summary = await summarize_with_gemini(html_content, topic)
                summaries.append(f"Thread: {link}\n{summary}")
            return "\n\n".join(summaries)
        except Exception as e:
            traceback.print_exc()
            return f"Error while processing '{topic}': {e}"

async def scrape_reddit_topics(topics: List[str]) -> dict:
    if not SCRAPERAPI_KEY or not GEMINI_KEY:
        print("Missing API keys. Skipping Reddit analysis.")
        return {"reddit_analysis": {}}
    tasks = {topic: process_topic_with_scraperapi(topic) for topic in topics}
    results = await asyncio.gather(*tasks.values())
    return {"reddit_analysis": {t: r for t, r in zip(tasks.keys(), results)}}
