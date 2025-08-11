import asyncio
import traceback
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from models import NewsRequest
from news_scraper import NewsScraper
from reddit_scraper import scrape_reddit_topics
from utils import generate_broadcast_news, text_to_audio

app = FastAPI()
load_dotenv()

@app.post("/generate-news-audio")
async def generate_news_audio(request: NewsRequest):
    try:
        news_data = {}
        reddit_data = {}
        if request.source_type == "both":
            news_scraper = NewsScraper()
            results = await asyncio.gather(
                news_scraper.scrape_news(request.topics),
                scrape_reddit_topics(request.topics)
            )
            news_data, reddit_data = results
        elif request.source_type == "news":
            news_scraper = NewsScraper()
            news_data = await news_scraper.scrape_news(request.topics)
        elif request.source_type == "reddit":
            reddit_data = await scrape_reddit_topics(request.topics)

        news_summary = await generate_broadcast_news(news_data, reddit_data, request.topics)
        if not news_summary or "No valid content" in news_summary:
            raise HTTPException(status_code=404, detail="Could not generate news summary.")

        audio_path = await text_to_audio(news_summary)
        if audio_path and Path(audio_path).exists():
            return FileResponse(path=audio_path, media_type="audio/mpeg", filename="news_broadcast.mp3")
        else:
            raise HTTPException(status_code=500, detail="Failed to create audio file.")

    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend:app", host="0.0.0.0", port=1234, reload=True)
