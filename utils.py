import asyncio
import os
from datetime import datetime
from pathlib import Path
from urllib.parse import quote_plus
import requests
import time

import google.generativeai as genai
from dotenv import load_dotenv
from elevenlabs import ElevenLabs
from elevenlabs.core import ApiError
from gtts import gTTS
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from tenacity import retry, stop_after_attempt, wait_exponential

# --- Load Environment Variables ---
load_dotenv()

# --- API Keys ---
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY")
SCRAPERAPI_API_KEY = os.getenv("SCRAPERAPI_API_KEY")
ELEVENLABS_API_KEY = os.getenv("ELEVEN_API_KEY")

if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)


def fetch_with_scraperapi(target_url: str) -> str:
    """
    Fetch a URL using ScraperAPI's proxy port method with retries, 
    automatic Google search handling, and longer timeouts.
    """
    if not SCRAPERAPI_API_KEY:
        raise ValueError("SCRAPERAPI_API_KEY environment variable not set")

    max_retries = 3
    timeout_seconds = 60
    last_exception = None

    for attempt in range(max_retries):
        try:
            if "google.com/search" in target_url:
                # Use ScraperAPI standard endpoint with render mode for Google searches
                params = {
                    "api_key": SCRAPERAPI_API_KEY,
                    "url": target_url,
                    "render": "true",  # Headless browser mode to avoid CAPTCHAs
                    "country_code": "us",
                    "timeout": str(timeout_seconds * 1000)  # in ms
                }
                resp = requests.get("https://api.scraperapi.com", params=params, timeout=timeout_seconds)
            else:
                # Use Proxy Port Method for other URLs
                proxies = {
                    "http": f"http://scraperapi.country_code=us:{SCRAPERAPI_API_KEY}@proxy-server.scraperapi.com:8001",
                    "https": f"http://scraperapi.country_code=us:{SCRAPERAPI_API_KEY}@proxy-server.scraperapi.com:8001"
                }
                headers = {
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                                  "Chrome/115.0.0.0 Safari/537.36"
                }
                resp = requests.get(target_url, proxies=proxies, headers=headers, timeout=timeout_seconds, verify=False)

            resp.raise_for_status()
            return resp.text

        except requests.exceptions.RequestException as e:
            last_exception = e
            wait_time = 2 ** attempt
            print(f"[fetch_with_scraperapi] Attempt {attempt+1} failed ({e}). Retrying in {wait_time}s...")
            time.sleep(wait_time)

    # If all retries failed, raise the last exception
    raise last_exception




# --- News URL Generator ---
def generate_news_urls_to_scrape(list_of_keywords: list[str]) -> dict:
    urls = {}
    for keyword in list_of_keywords:
        q = quote_plus(keyword)
        urls[keyword] = f"https://news.google.com/search?q={q}&tbs=sbd:1"
    return urls

# --- Gemini Summarizers ---
@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=30))
async def summarize_headlines_with_gemini(headlines_text: str, topic: str) -> str:
    if not GEMINI_API_KEY:
        return "Error: GOOGLE_API_KEY not configured."
    try:
        model = genai.GenerativeModel('gemini-1.5-flash-latest')
        prompt = (
            f"You are a professional news anchor. "
            f"Based on the following headlines for '{topic}', synthesize them into a 2-3 sentence narrative:\n\n"
            f"Headlines:\n{headlines_text}"
        )
        response = await model.generate_content_async(prompt)
        return response.text.strip()
    except Exception as e:
        return f"Error during Gemini summarization for '{topic}': {e}"

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=60))
async def generate_broadcast_news(news_data: dict, reddit_data: dict, topics: list[str]) -> str:
    system_prompt = ("""
                You are a master news broadcaster. Your task is to combine news summaries and Reddit sentiment 
                into a cohesive professional news report. Always begin with a greeting like 'Hello' or 'Good evening' 
                and then transition directly into the news. 

                Here are examples (few-shot) of how you should respond:

                ---
                Example 1:
                Input:
                News: "OpenAI releases new model."
                Reddit Sentiment: "Users are excited but worried about privacy."
                Output:
                Hello, OpenAI has just released a new model, sparking excitement across the tech community. 
                While many users on Reddit expressed enthusiasm about its potential, concerns over privacy and bias 
                remain a recurring theme in the discussion.

                ---
                Example 2:
                Input:
                News: "Google announces AI-powered search."
                Reddit Sentiment: "Mixed reactions: some praise speed, others fear misinformation."
                Output:
                Good evening, Google has unveiled its latest AI-powered search feature. The innovation is being 
                welcomed by many for its speed and efficiency. However, conversations on Reddit reveal mixed 
                feelings, with some users warning that misinformation could spread faster than ever.

                ---
                Now, follow this format for new inputs.
                """)

    try:
        content_blocks = []
        MAX_TEXT_LENGTH = 6000 
        for topic in topics:
            news_summary = news_data.get("news_analysis", {}).get(topic, "")[:MAX_TEXT_LENGTH]
            reddit_summary = reddit_data.get("reddit_analysis", {}).get(topic, "")[:MAX_TEXT_LENGTH]
            block = ""
            if news_summary and not news_summary.startswith("Error"):
                block += f"News Summary for '{topic}':\n{news_summary}\n\n"
            if reddit_summary and not reddit_summary.startswith("Error"):
                block += f"Public Discussion on Reddit about '{topic}':\n{reddit_summary}\n"
            if block:
                content_blocks.append(block)
        if not content_blocks:
            return "No valid content available."
        user_prompt = "\n\n---\n\n".join(content_blocks)
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash-latest", temperature=0.3)
        response = await llm.ainvoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
        return response.content
    except Exception as e:
        raise e

# --- Audio Functions ---
# --- Asynchronous Text-to-Speech (TTS) Functions ---
AUDIO_DIR = Path("audio")
AUDIO_DIR.mkdir(exist_ok=True)

async def text_to_audio_gtts(text: str, language: str = 'en') -> str:
    def _save_audio():
        filename = AUDIO_DIR / f"gtts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp3"
        tts = gTTS(text=text, lang=language, slow=False)
        tts.save(str(filename))
        return str(filename)

    loop = asyncio.get_event_loop()
    filepath = await loop.run_in_executor(None, _save_audio)
    return filepath

async def text_to_audio_elevenlabs(text: str, voice_id: str = "JBFqnCBsd6RMkjVDRZzb") -> str:
    if not ELEVENLABS_API_KEY:
        raise ValueError("ElevenLabs API key is required.")

    def _save_audio():
        client = ElevenLabs(api_key=ELEVENLABS_API_KEY)
        audio_stream = client.text_to_speech.convert(voice_id=voice_id, text=text)
        
        filename = f"elevenlabs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp3"
        filepath = os.path.join(AUDIO_DIR, filename)
        
        with open(filepath, "wb") as f:
            for chunk in audio_stream:
                f.write(chunk)
        return filepath

    loop = asyncio.get_event_loop()
    filepath = await loop.run_in_executor(None, _save_audio)
    return filepath

async def text_to_audio(text: str) -> str:
    """
    Tries to generate audio with ElevenLabs first, but falls back to gTTS on API errors.
    """
    try:
        if ELEVENLABS_API_KEY:
            print("--- Attempting to generate audio with ElevenLabs ---")
            return await text_to_audio_elevenlabs(text)
    except ApiError as e:
        # --- CORRECTED ERROR HANDLING ---
        # Simply print the error object 'e' which contains the full details.
        print(f"--- ElevenLabs API Error: {e} ---")
        print("--- Falling back to gTTS ---")
    except Exception as e:
        print(f"--- An unexpected error occurred with ElevenLabs: {e} ---")
        print("--- Falling back to gTTS ---")

    # If ElevenLabs fails or isn't configured, use gTTS
    return await text_to_audio_gtts(text)
