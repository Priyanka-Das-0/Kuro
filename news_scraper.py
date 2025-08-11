import asyncio
from typing import Dict, List
from aiolimiter import AsyncLimiter
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from utils import generate_news_urls_to_scrape, summarize_headlines_with_gemini, fetch_with_scraperapi

load_dotenv()

async def scrape_google_news_headlines(url: str) -> dict:
    """Scrape headlines from Google News via ScraperAPI."""
    try:
        html = fetch_with_scraperapi(url)
        soup = BeautifulSoup(html, "html.parser")
        headlines = [a.text for a in soup.find_all('a', class_='JtKRv')]
        if not headlines:
            headlines = [h3.get_text(strip=True) for h3 in soup.find_all('h3')]
        return {"headlines": headlines[:10]}
    except Exception as e:
        return {"error": f"Error scraping headlines: {e}"}

class NewsScraper:
    _scrape_limiter = AsyncLimiter(5, 1)

    async def _process_topic(self, topic: str, url: str) -> tuple[str, str]:
        async with self._scrape_limiter:
            result = await scrape_google_news_headlines(url)
        if "error" in result:
            return topic, result["error"]
        headlines = result.get("headlines")
        if not headlines:
            return topic, f"No headlines found for {topic}."
        headlines_text = '\n'.join(f"- {h}" for h in headlines)
        summary = await summarize_headlines_with_gemini(headlines_text, topic)
        return topic, summary

    async def scrape_news(self, topics: List[str]) -> Dict[str, str]:
        urls = generate_news_urls_to_scrape(topics)
        tasks = [self._process_topic(topic, url) for topic, url in urls.items()]
        results_list = await asyncio.gather(*tasks)
        return {"news_analysis": dict(results_list)}
