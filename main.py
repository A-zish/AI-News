#!/usr/bin/env python3
"""
AI News Digest Agent — Money & Tools Edition
Fetches AI news, classifies by topic, summarizes with Gemini, emails a rich HTML digest.
"""

import os
import re
import json
import logging
import smtplib
import urllib.parse
from datetime import datetime, timezone, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from collections import defaultdict
from typing import Optional

import time
import yaml
import feedparser
import requests
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def wait_for_internet(max_wait_seconds: int = 300, check_interval: int = 15) -> bool:
    """
    Block until the internet is reachable, or until max_wait_seconds elapses.
    Fixes the 'task fired at wake-up before Wi-Fi reconnected' failure (DNS gaierror).
    """
    import socket
    waited = 0
    while waited < max_wait_seconds:
        try:
            socket.gethostbyname("www.google.com")
            if waited:
                log.info("Internet available after %ds wait.", waited)
            return True
        except OSError:
            log.info("No internet yet — waiting %ds (%d/%ds)...",
                     check_interval, waited, max_wait_seconds)
            time.sleep(check_interval)
            waited += check_interval
    log.warning("Internet still unavailable after %ds — proceeding anyway.", max_wait_seconds)
    return False


def normalize_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    return parsed.scheme + "://" + parsed.netloc + parsed.path.rstrip("/")


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())


def keyword_score(text: str, keywords: list[str]) -> float:
    text_lower = text.lower()
    return sum(1 for kw in keywords if kw in text_lower)


def parse_dt(dt_str: str) -> Optional[datetime]:
    if not dt_str:
        return None
    for fmt in (
        "%a, %d %b %Y %H:%M:%S %z",
        "%a, %d %b %Y %H:%M:%S GMT",
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d %H:%M:%S%z",
    ):
        try:
            dt = datetime.strptime(dt_str.strip(), fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue
    return None


def safe_get(url: str, timeout: int = 8, **kwargs) -> Optional[requests.Response]:
    try:
        resp = requests.get(url, timeout=timeout, **kwargs)
        resp.raise_for_status()
        return resp
    except Exception as e:
        log.warning("HTTP error for %s: %s", url, e)
        return None


def classify_topic(title: str, summary: str, topic_cfg: dict) -> str:
    """Return the best-matching topic section for an item."""
    text = (title + " " + summary).lower()
    best_section = None
    best_score = 0
    for topic_name, topic_data in topic_cfg.items():
        score = sum(1 for kw in topic_data["keywords"] if kw in text)
        if score > best_score:
            best_score = score
            best_section = topic_data["section"]
    return best_section or "news"


# ---------------------------------------------------------------------------
# LLM providers — 4-tier free fallback chain
#   1. Gemini  2. Groq  3. GitHub Models  4. OpenRouter
# The first provider with a working key + available quota wins.
# ---------------------------------------------------------------------------

GEMINI_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_KEY = os.getenv("GROQ_API_KEY", "").strip()
GITHUB_TOKEN = os.getenv("GITHUB_MODELS_TOKEN", "").strip()
OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"


def _call_gemini(prompt: str, max_tokens: int) -> str:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.7},
    }
    resp = requests.post(f"{GEMINI_URL}?key={GEMINI_KEY}", json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()


def _call_openai_compatible(url: str, key: str, model: str, prompt: str,
                            max_tokens: int, extra_headers: dict | None = None) -> str:
    """Groq, GitHub Models, and OpenRouter all use the OpenAI chat-completions format."""
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
    }
    resp = requests.post(url, headers=headers, json=payload, timeout=40)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def _provider_chain() -> list[tuple]:
    """Return the ordered list of (name, callable) for providers that have a key set."""
    chain = []
    if GEMINI_KEY:
        chain.append(("Gemini", lambda p, m: _call_gemini(p, m)))
    if GROQ_KEY:
        chain.append(("Groq", lambda p, m: _call_openai_compatible(
            "https://api.groq.com/openai/v1/chat/completions",
            GROQ_KEY, "llama-3.3-70b-versatile", p, m)))
    if GITHUB_TOKEN:
        chain.append(("GitHub Models", lambda p, m: _call_openai_compatible(
            "https://models.inference.ai.azure.com/chat/completions",
            GITHUB_TOKEN, "gpt-4o-mini", p, m)))
    if OPENROUTER_KEY:
        chain.append(("OpenRouter", lambda p, m: _call_openai_compatible(
            "https://openrouter.ai/api/v1/chat/completions",
            OPENROUTER_KEY, "meta-llama/llama-3.3-70b-instruct:free", p, m,
            extra_headers={"HTTP-Referer": "https://github.com", "X-Title": "Daily AI News"})))
    return chain


def gemini(prompt: str, max_tokens: int = 300) -> str:
    """
    Try each configured LLM provider in order until one returns text.
    Named 'gemini' for backward-compat; actually runs the full fallback chain.
    """
    chain = _provider_chain()
    if not chain:
        return ""

    for name, fn in chain:
        try:
            result = fn(prompt, max_tokens)
            if result:
                log.info("LLM provider used: %s", name)
                return result
            log.warning("%s returned empty — trying next provider", name)
        except Exception as e:
            log.warning("%s failed (%s) — trying next provider", name, e)

    log.warning("All LLM providers failed — digest will have no summaries")
    return ""


def any_llm_key_set() -> bool:
    return bool(GEMINI_KEY or GROQ_KEY or GITHUB_TOKEN or OPENROUTER_KEY)


def generate_all_ai_content(items: list[dict]) -> dict:
    """
    Single Gemini call that returns summaries for every item + market brief + social post.
    One call = no rate limiting, much faster.
    """
    if not any_llm_key_set():
        return {"summaries": {}, "market_brief": "", "social_post": ""}

    # Include each item's description text (from the RSS/source feed) so Gemini
    # summarizes from real content, not just the headline.
    titles_block = "\n".join(
        f"{i+1}. [{item['section'].upper()}] {item['title']}"
        + (f"\n   Context: {item.get('raw_summary', '').strip()[:250]}"
           if item.get('raw_summary', '').strip() else "")
        for i, item in enumerate(items)
    )
    highlights = "\n".join(f"- {item['title']}" for item in items[:12])

    prompt = f"""You write a daily AI newsletter for ambitious people who want to USE AI to make money, build products, and grow an audience. Your reader is smart but busy — they want the "so what," not a press release.

Below are {len(items)} AI stories from today. Each has a title and, where available, Context text from the source. Use the Context to be accurate and specific — never just rephrase the title.

ITEMS:
{titles_block}

Do THREE tasks.

=== TASK 1 — SUMMARIES (one per item) ===
For each numbered item, write 2–3 sentences (max 55 words) that give the reader the INSIGHT and the ACTION, not just the fact. The reader should think "oh, I can use this" or "that's a real opportunity." Use the extra room to add genuine context — what it does, why it's notable, and the concrete takeaway — but every sentence must earn its place (no filler).

Rules:
- Tool/model → what you can DO with it + is it free/open + who should grab it.
- Business/funding → the signal or opportunity for someone building/selling with AI.
- Research → translate the jargon into a plain-English "what this means in practice." Never leave an academic title untranslated.
- Be specific (names, numbers, what's free). Write like a sharp friend explaining why it matters — never a news wire. Never start with "This article…" or just restate the title.

STUDY THESE EXAMPLES:
BAD: "Haystack is an open-source AI framework for production-ready agents."
GOOD: "Haystack is a free, open-source alternative to LangChain for building RAG and agent apps — worth a look if you're shipping AI products and don't want cloud lock-in."
BAD: "TriViewBench scales multimodal large language models for structural reasoning."
GOOD: "New benchmark shows today's image-understanding AIs still struggle with 3D/spatial reasoning — a gap (and opportunity) if you're building visual AI tools."
BAD: "Memory chip crunch boosts US company's revenue to $41.45 billion."
GOOD: "The AI chip shortage is minting fortunes — Micron just posted $41.45B revenue. Signal: hardware and 'AI infrastructure' plays are where big money is flowing right now."

CRITICAL — avoid robotic templates: Do NOT end every summary with a dash and a generic label like "- a tool for developers" or "- a play to watch." That pattern is lazy and repetitive. Instead, vary your sentence structure and make the insight part of the sentence. If you can't say anything genuinely useful beyond the headline, just write a crisp, specific one-liner — don't pad it with a fake takeaway.

Format exactly:
1. <summary>
2. <summary>
...

=== TASK 2 — DAILY BRIEF (3 bullets) ===
3 punchy sentences capturing today's biggest signals. Be SPECIFIC — name the actual tools, companies, or numbers from the stories above. Each bullet should make the reader feel they understand what's moving in AI today and where the opportunity is. Plain text, no markdown.
Format:
BRIEF_START
<line1>
<line2>
<line3>
BRIEF_END

=== TASK 3 — INSTAGRAM/LINKEDIN POST ===
Write a scroll-stopping caption (max 130 words) for the "Daily AI News" account. Requirements:
- Open with a strong HOOK line that creates curiosity (not "Stay ahead of the curve" — that's boring).
- Reference 2–3 SPECIFIC things from today's stories (real names/tools), so it feels current and credible.
- Make it valuable: the reader should learn something or feel FOMO.
- Conversational, energetic, a few tasteful emojis.
- End with a one-line call to action + 5 relevant hashtags.
Format:
POST_START
<caption>
POST_END"""

    response = gemini(prompt, max_tokens=3000)
    if not response:
        return {"summaries": {}, "market_brief": "", "social_post": ""}

    # Parse summaries
    summaries = {}
    for line in response.splitlines():
        m = re.match(r"^(\d+)\.\s+(.+)", line.strip())
        if m:
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(items):
                summaries[items[idx]["title"]] = m.group(2).strip()

    # Parse market brief
    market_brief = ""
    brief_match = re.search(r"BRIEF_START\s*(.*?)\s*BRIEF_END", response, re.DOTALL)
    if brief_match:
        market_brief = brief_match.group(1).strip()

    # Parse social post
    social_post = ""
    post_match = re.search(r"POST_START\s*(.*?)\s*POST_END", response, re.DOTALL)
    if post_match:
        social_post = post_match.group(1).strip()

    log.info("Gemini: parsed %d summaries, brief=%s, post=%s",
             len(summaries), bool(market_brief), bool(social_post))
    return {"summaries": summaries, "market_brief": market_brief, "social_post": social_post}


# ---------------------------------------------------------------------------
# Source: RSS Feeds
# ---------------------------------------------------------------------------

def fetch_rss(feed_cfg: dict, keywords: list[str], topic_cfg: dict) -> list[dict]:
    name = feed_cfg["name"]
    url = feed_cfg["url"]
    items = []
    cutoff = now_utc() - timedelta(hours=48)

    try:
        parsed = feedparser.parse(url, request_headers={"User-Agent": "AI-Digest-Bot/1.0"})
        if parsed.bozo and not parsed.entries:
            log.warning("Feed error [%s]: %s", name, parsed.bozo_exception)
            return []

        for entry in parsed.entries:
            pub = entry.get("published") or entry.get("updated") or ""
            dt = parse_dt(pub)
            if dt and dt < cutoff:
                continue

            title = entry.get("title", "").strip()
            link = entry.get("link", "").strip()
            summary = re.sub(r"<[^>]+>", "", entry.get("summary", ""))[:300]
            if not title or not link:
                continue

            section = classify_topic(title, summary, topic_cfg)
            items.append({
                "title": title,
                "url": link,
                "source": name,
                "published": dt or now_utc(),
                "section": section,
                "score": keyword_score(title + " " + summary, keywords),
                "raw_summary": summary,
            })
    except Exception as e:
        log.warning("Failed to fetch RSS [%s]: %s", name, e)

    log.info("RSS [%s]: %d items", name, len(items))
    return items


def fetch_all_rss(cfg: dict, keywords: list[str]) -> list[dict]:
    topic_cfg = cfg.get("topics", {})
    all_items = []
    for feed in cfg.get("rss_feeds", []):
        all_items.extend(fetch_rss(feed, keywords, topic_cfg))
    return all_items


# ---------------------------------------------------------------------------
# Source: arXiv
# ---------------------------------------------------------------------------

def fetch_arxiv(cfg: dict, keywords: list[str]) -> list[dict]:
    arxiv_cfg = cfg.get("arxiv", {})
    cats = arxiv_cfg.get("categories", ["cs.AI", "cs.LG"])
    max_results = arxiv_cfg.get("max_results", 15)
    cutoff = now_utc() - timedelta(hours=arxiv_cfg.get("lookback_hours", 24))

    cat_query = " OR ".join(f"cat:{c}" for c in cats)
    params = {
        "search_query": cat_query,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "max_results": max_results,
    }

    items = []
    try:
        resp = safe_get("https://export.arxiv.org/api/query", params=params, timeout=20)
        if not resp:
            return []

        import xml.etree.ElementTree as ET
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(resp.text)

        for entry in root.findall("atom:entry", ns):
            title = (entry.findtext("atom:title", "", ns) or "").strip().replace("\n", " ")
            link = (entry.findtext("atom:id", "", ns) or "").strip()
            pub_str = (entry.findtext("atom:published", "", ns) or "").strip()
            summary = (entry.findtext("atom:summary", "", ns) or "").strip()[:300]

            dt = parse_dt(pub_str)
            if dt and dt < cutoff:
                continue
            if not title or not link:
                continue

            link = link.replace("http://arxiv.org/abs/", "https://arxiv.org/abs/")
            items.append({
                "title": title,
                "url": link,
                "source": "arXiv",
                "published": dt or now_utc(),
                "section": "research",
                "score": keyword_score(title + " " + summary, keywords),
                "raw_summary": summary,
            })
    except Exception as e:
        log.warning("arXiv fetch failed: %s", e)

    log.info("arXiv: %d items", len(items))
    return items


# ---------------------------------------------------------------------------
# Source: Hacker News
# ---------------------------------------------------------------------------

def fetch_hackernews(cfg: dict, keywords: list[str], topic_cfg: dict) -> list[dict]:
    hn_cfg = cfg.get("hacker_news", {})
    queries = hn_cfg.get("queries", ["AI"])
    min_score = hn_cfg.get("min_score", 50)
    cutoff = now_utc() - timedelta(hours=hn_cfg.get("lookback_hours", 24))
    cutoff_ts = int(cutoff.timestamp())

    seen_ids = set()
    items = []

    for query in queries:
        try:
            params = [
                ("query", query),
                ("tags", "story"),
                ("numericFilters", f"created_at_i>{cutoff_ts}"),
                ("numericFilters", f"points>={min_score}"),
                ("hitsPerPage", "20"),
            ]
            resp = safe_get("https://hn.algolia.com/api/v1/search", params=params)
            if not resp:
                continue

            for hit in resp.json().get("hits", []):
                story_id = hit.get("objectID")
                if story_id in seen_ids:
                    continue
                seen_ids.add(story_id)

                title = (hit.get("title") or "").strip()
                url = hit.get("url") or f"https://news.ycombinator.com/item?id={story_id}"
                points = hit.get("points", 0)
                ts = hit.get("created_at_i", 0)
                dt = datetime.fromtimestamp(ts, tz=timezone.utc) if ts else now_utc()

                if not title or points < min_score:
                    continue

                section = classify_topic(title, "", topic_cfg)
                items.append({
                    "title": title,
                    "url": url,
                    "source": f"Hacker News ({points} pts)",
                    "published": dt,
                    "section": section,
                    "score": keyword_score(title, keywords) + min(points / 100, 5),
                    "raw_summary": "",
                })
        except Exception as e:
            log.warning("HN fetch failed for '%s': %s", query, e)

    log.info("Hacker News: %d items", len(items))
    return items


# ---------------------------------------------------------------------------
# Source: Reddit
#   Primary:  official OAuth API (reliable, gives upvote scores, no blocking)
#   Fallback: public .rss feeds (used when no OAuth creds set)
# ---------------------------------------------------------------------------

REDDIT_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
             "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36 DailyAINews/1.0")


def _reddit_oauth_token() -> Optional[str]:
    """Get an app-only OAuth token. Returns None if creds missing or auth fails."""
    client_id = os.getenv("REDDIT_CLIENT_ID", "").strip()
    client_secret = os.getenv("REDDIT_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        return None
    try:
        resp = requests.post(
            "https://www.reddit.com/api/v1/access_token",
            auth=(client_id, client_secret),
            data={"grant_type": "client_credentials"},
            headers={"User-Agent": REDDIT_UA},
            timeout=15,
        )
        resp.raise_for_status()
        return resp.json().get("access_token")
    except Exception as e:
        log.warning("Reddit OAuth failed: %s", e)
        return None


def _fetch_reddit_oauth(cfg, keywords, topic_cfg, token) -> list[dict]:
    reddit_cfg = cfg.get("reddit", {})
    subreddits = reddit_cfg.get("subreddits", [])
    min_score = reddit_cfg.get("min_score", 10)
    max_per_sub = reddit_cfg.get("max_per_subreddit", 15)
    cutoff = now_utc() - timedelta(hours=reddit_cfg.get("lookback_hours", 24))

    session = requests.Session()
    session.headers.update({
        "Authorization": f"bearer {token}",
        "User-Agent": REDDIT_UA,
    })
    items = []

    for sub in subreddits:
        try:
            url = f"https://oauth.reddit.com/r/{sub}/top?t=day&limit=25&raw_json=1"
            resp = session.get(url, timeout=12)
            if resp.status_code != 200:
                log.warning("Reddit OAuth r/%s returned %d", sub, resp.status_code)
                continue

            posts = resp.json().get("data", {}).get("children", [])
            count = 0
            for post in posts:
                d = post.get("data", {})
                title = (d.get("title") or "").strip()
                score = d.get("score", 0)
                created = d.get("created_utc", 0)
                permalink = d.get("permalink", "")
                selftext = (d.get("selftext") or "")[:300]
                is_self = d.get("is_self", False)
                link_url = d.get("url") or f"https://reddit.com{permalink}"

                if not title or score < min_score:
                    continue
                dt = datetime.fromtimestamp(created, tz=timezone.utc) if created else now_utc()
                if dt < cutoff:
                    continue

                final_url = f"https://reddit.com{permalink}" if is_self else link_url
                section = classify_topic(title, selftext, topic_cfg)
                items.append({
                    "title": title,
                    "url": final_url,
                    "source": f"r/{sub} ({score} upvotes)",
                    "published": dt,
                    "section": section,
                    "score": keyword_score(title + " " + selftext, keywords) + min(score / 200, 3),
                    "raw_summary": selftext,
                })
                count += 1
                if count >= max_per_sub:
                    break

            log.info("Reddit [r/%s]: %d items (OAuth)", sub, count)
        except Exception as e:
            log.warning("Reddit OAuth fetch failed [r/%s]: %s", sub, e)

    return items


def _fetch_reddit_rss(cfg, keywords, topic_cfg) -> list[dict]:
    reddit_cfg = cfg.get("reddit", {})
    subreddits = reddit_cfg.get("subreddits", [])
    max_per_sub = reddit_cfg.get("max_per_subreddit", 15)
    cutoff = now_utc() - timedelta(hours=reddit_cfg.get("lookback_hours", 24))
    headers = {"User-Agent": REDDIT_UA}
    items = []

    for sub in subreddits:
        try:
            url = f"https://www.reddit.com/r/{sub}/top/.rss?t=day&limit=25"
            parsed = feedparser.parse(url, request_headers=headers)
            if parsed.bozo and not parsed.entries:
                log.warning("Reddit RSS [r/%s]: blocked/empty", sub)
                time.sleep(2)
                continue

            count = 0
            for entry in parsed.entries:
                dt = parse_dt(entry.get("published") or entry.get("updated") or "")
                if dt and dt < cutoff:
                    continue
                title = entry.get("title", "").strip()
                link = entry.get("link", "").strip()
                if not title or not link:
                    continue
                content = re.sub(r"<[^>]+>", " ", entry.get("summary", ""))[:300]
                section = classify_topic(title, content, topic_cfg)
                items.append({
                    "title": title,
                    "url": link,
                    "source": f"r/{sub}",
                    "published": dt or now_utc(),
                    "section": section,
                    "score": keyword_score(title + " " + content, keywords) + 1,
                    "raw_summary": "",
                })
                count += 1
                if count >= max_per_sub:
                    break

            log.info("Reddit [r/%s]: %d items (RSS)", sub, count)
            time.sleep(1.5)
        except Exception as e:
            log.warning("Reddit RSS fetch failed [r/%s]: %s", sub, e)
            time.sleep(2)

    return items


def fetch_reddit(cfg: dict, keywords: list[str], topic_cfg: dict) -> list[dict]:
    token = _reddit_oauth_token()
    if token:
        log.info("Reddit: using official OAuth API")
        return _fetch_reddit_oauth(cfg, keywords, topic_cfg, token)
    log.info("Reddit: no OAuth creds — falling back to RSS (set REDDIT_CLIENT_ID/SECRET for reliability)")
    return _fetch_reddit_rss(cfg, keywords, topic_cfg)


# ---------------------------------------------------------------------------
# Source: YouTube
# ---------------------------------------------------------------------------

def fetch_youtube(cfg: dict, keywords: list[str], topic_cfg: dict) -> list[dict]:
    api_key = os.getenv("YOUTUBE_API_KEY", "").strip()
    if not api_key:
        log.info("YouTube: YOUTUBE_API_KEY not set, skipping.")
        return []

    yt_cfg = cfg.get("youtube", {})
    channel_ids = yt_cfg.get("channel_ids", [])
    lookback_hours = yt_cfg.get("lookback_hours", 48)
    cutoff = now_utc() - timedelta(hours=lookback_hours)
    published_after = cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")
    items = []

    for channel_id in channel_ids:
        try:
            params = {
                "part": "snippet",
                "channelId": channel_id,
                "publishedAfter": published_after,
                "order": "date",
                "type": "video",
                "maxResults": yt_cfg.get("max_results", 5),
                "key": api_key,
            }
            resp = safe_get("https://www.googleapis.com/youtube/v3/search", params=params)
            if not resp:
                continue

            data = resp.json()
            if "error" in data:
                log.warning("YouTube API error: %s", data["error"].get("message"))
                continue

            for item in data.get("items", []):
                snippet = item.get("snippet", {})
                video_id = item.get("id", {}).get("videoId")
                if not video_id:
                    continue
                title = snippet.get("title", "").strip()
                channel = snippet.get("channelTitle", "")
                dt = parse_dt(snippet.get("publishedAt", ""))
                if not title:
                    continue

                section = classify_topic(title, "", topic_cfg)
                if section == "news":
                    section = "video"

                items.append({
                    "title": title,
                    "url": f"https://www.youtube.com/watch?v={video_id}",
                    "source": f"YouTube / {channel}",
                    "published": dt or now_utc(),
                    "section": section,
                    "score": keyword_score(title, keywords),
                    "raw_summary": "",
                })
        except Exception as e:
            log.warning("YouTube fetch failed [%s]: %s", channel_id, e)

    log.info("YouTube: %d items", len(items))
    return items


# ---------------------------------------------------------------------------
# Source: Tavily
# ---------------------------------------------------------------------------

def fetch_tavily(cfg: dict, keywords: list[str], topic_cfg: dict) -> list[dict]:
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        log.info("Tavily: TAVILY_API_KEY not set, skipping.")
        return []

    items = []
    for query in cfg.get("tavily", {}).get("queries", []):
        try:
            payload = {
                "api_key": api_key,
                "query": query,
                "search_depth": "basic",
                "max_results": cfg.get("tavily", {}).get("max_results_per_query", 3),
            }
            resp = requests.post("https://api.tavily.com/search", json=payload, timeout=15)
            resp.raise_for_status()
            for result in resp.json().get("results", []):
                title = (result.get("title") or "").strip()
                url = (result.get("url") or "").strip()
                snippet = (result.get("content") or "")[:300]
                if not title or not url:
                    continue
                section = classify_topic(title, snippet, topic_cfg)
                items.append({
                    "title": title,
                    "url": url,
                    "source": "Tavily Search",
                    "published": now_utc(),
                    "section": section,
                    "score": keyword_score(title, keywords) + 2,
                    "raw_summary": snippet,
                })
        except Exception as e:
            log.warning("Tavily fetch failed for '%s': %s", query, e)

    log.info("Tavily: %d items", len(items))
    return items


# ---------------------------------------------------------------------------
# Dedup + Rank
# ---------------------------------------------------------------------------

def dedup(items: list[dict]) -> list[dict]:
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    result = []
    for item in items:
        norm_url = normalize_url(item["url"])
        norm_title = normalize_title(item["title"])
        if norm_url in seen_urls:
            continue
        if len(norm_title) > 20 and norm_title in seen_titles:
            continue
        seen_urls.add(norm_url)
        seen_titles.add(norm_title)
        result.append(item)
    return result


def rank_and_select(items: list[dict], cfg: dict) -> dict[str, list[dict]]:
    section_limits = cfg.get("ranking", {}).get("section_limits", {})
    reference_time = now_utc()

    for item in items:
        pub = item.get("published") or reference_time
        if isinstance(pub, datetime) and pub.tzinfo is None:
            pub = pub.replace(tzinfo=timezone.utc)
        age_hours = max(0, (reference_time - pub).total_seconds() / 3600)
        recency_bonus = max(0, 5 - age_hours / 6)
        item["final_score"] = item.get("score", 0) + recency_bonus

    by_section: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_section[item["section"]].append(item)

    result = {}
    for section, limit in section_limits.items():
        sorted_items = sorted(
            by_section.get(section, []),
            key=lambda x: x["final_score"],
            reverse=True,
        )
        result[section] = sorted_items[:limit]

    return result


# ---------------------------------------------------------------------------
# Add AI summaries (Gemini)
# ---------------------------------------------------------------------------

def enrich_with_ai(sections: dict[str, list[dict]]) -> tuple[str, str]:
    """Single Gemini call: adds summaries to all items, returns (market_brief, social_post)."""
    all_items = [item for items in sections.values() for item in items]
    if not all_items:
        return "", ""

    log.info("Calling Gemini for %d items (single batch call)...", len(all_items))
    result = generate_all_ai_content(all_items)

    for item in all_items:
        item["ai_summary"] = result["summaries"].get(item["title"], "")

    return result["market_brief"], result["social_post"]


# ---------------------------------------------------------------------------
# HTML Email Builder
# ---------------------------------------------------------------------------

SECTION_META = {
    "money":     {"emoji": "💰", "label": "Make Money with AI"},
    "free_tools":{"emoji": "🆓", "label": "Free Tools & Open Models"},
    "video_gen": {"emoji": "🎬", "label": "Video Generation AI"},
    "agents":    {"emoji": "🤖", "label": "Agents & Automation"},
    "news":      {"emoji": "📰", "label": "News"},
    "research":  {"emoji": "🔬", "label": "Research (arXiv)"},
    "community": {"emoji": "💬", "label": "Community (HN + Reddit)"},
    "video":     {"emoji": "▶️",  "label": "Watch"},
}

SECTION_ORDER = ["money", "free_tools", "video_gen", "agents", "news", "research", "community", "video"]


def build_html(
    sections: dict[str, list[dict]],
    date_str: str,
    market_brief: str,
    social_post: str,
) -> str:
    total = sum(len(v) for v in sections.values())

    # Market brief block
    brief_html = ""
    if market_brief:
        lines = [l.strip().lstrip("•-123456789. ") for l in market_brief.strip().splitlines() if l.strip()]
        brief_rows = "".join(
            f'<div style="padding:6px 0;border-bottom:1px solid #1e2a1e;font-size:14px;color:#c8e6c9;line-height:1.5;">• {line}</div>'
            for line in lines[:3]
        )
        brief_html = f"""
        <tr><td style="padding:20px 24px;background:#0d1f0d;border-radius:8px;margin-bottom:16px;">
          <div style="font-size:11px;color:#66bb6a;letter-spacing:0.12em;text-transform:uppercase;margin-bottom:10px;font-weight:700;">Today's AI Brief</div>
          {brief_rows}
        </td></tr>
        <tr><td style="height:16px;"></td></tr>"""

    # Sections
    sections_html = ""
    for key in SECTION_ORDER:
        items = sections.get(key, [])
        if not items:
            continue
        meta = SECTION_META.get(key, {"emoji": "📌", "label": key.title()})
        label = f"{meta['emoji']} {meta['label']}"

        rows = ""
        for item in items:
            title = item["title"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            url = item["url"]
            source = item["source"].replace("&", "&amp;")
            pub = item.get("published")
            time_str = pub.strftime("%b %d, %H:%M UTC") if isinstance(pub, datetime) else ""
            ai_summary = item.get("ai_summary", "")

            summary_html = (
                f'<div style="color:#9e9e9e;font-size:12px;line-height:1.5;margin-top:4px;">{ai_summary}</div>'
                if ai_summary else ""
            )

            rows += f"""
            <tr>
              <td style="padding:12px 0;border-bottom:1px solid #1e1e1e;">
                <a href="{url}" style="color:#7eb8f7;text-decoration:none;font-size:15px;font-weight:600;line-height:1.4;">{title}</a>
                <br>
                <span style="color:#616161;font-size:12px;">{source}</span>
                {f'<span style="color:#424242;font-size:12px;"> · {time_str}</span>' if time_str else ''}
                {summary_html}
              </td>
            </tr>"""

        sections_html += f"""
        <tr>
          <td style="padding:22px 0 6px 0;">
            <span style="color:#e0a060;font-size:12px;font-weight:700;letter-spacing:0.1em;text-transform:uppercase;">{label}</span>
          </td>
        </tr>
        {rows}"""

    # Social post block
    social_html = ""
    if social_post:
        escaped = social_post.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
        social_html = f"""
        <tr><td style="height:24px;"></td></tr>
        <tr><td style="background:#0d1a2e;border-radius:8px;padding:20px 24px;">
          <div style="font-size:11px;color:#7eb8f7;letter-spacing:0.12em;text-transform:uppercase;margin-bottom:10px;font-weight:700;">📱 Post This Today (Instagram / LinkedIn)</div>
          <div style="font-size:13px;color:#b0bec5;line-height:1.7;">{escaped}</div>
        </td></tr>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI News Digest – {date_str}</title>
</head>
<body style="margin:0;padding:0;background:#0a0a0a;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;">
  <table width="100%" cellpadding="0" cellspacing="0" style="background:#0a0a0a;">
    <tr>
      <td align="center" style="padding:32px 16px;">
        <table width="620" cellpadding="0" cellspacing="0" style="max-width:620px;width:100%;">

          <!-- Header -->
          <tr>
            <td style="background:linear-gradient(135deg,#0d1f0d 0%,#1a2a1a 50%,#0d1a2e 100%);border-radius:12px 12px 0 0;padding:32px 32px 24px;">
              <div style="font-size:11px;color:#66bb6a;letter-spacing:0.15em;text-transform:uppercase;margin-bottom:8px;">Daily AI Intelligence</div>
              <div style="font-size:28px;font-weight:800;color:#ffffff;line-height:1.2;">AI News Digest</div>
              <div style="font-size:13px;color:#757575;margin-top:6px;">{date_str} · {total} stories curated for you</div>
            </td>
          </tr>

          <!-- Body -->
          <tr>
            <td style="background:#111111;padding:16px 32px 32px;border-radius:0 0 12px 12px;">
              <table width="100%" cellpadding="0" cellspacing="0">
                {brief_html}
                {sections_html}
                {social_html}
              </table>
            </td>
          </tr>

          <!-- Footer -->
          <tr>
            <td style="padding:20px 0 0;text-align:center;">
              <span style="color:#333;font-size:11px;">
                Free sources only · No tracking · Built for Daily AI News
              </span>
            </td>
          </tr>

        </table>
      </td>
    </tr>
  </table>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Email Sender
# ---------------------------------------------------------------------------

def send_email(html: str, date_str: str) -> None:
    gmail_user = os.environ["GMAIL_USER"]
    gmail_pass = os.environ["GMAIL_APP_PASSWORD"]
    recipient = os.environ["RECIPIENT_EMAIL"]

    msg = MIMEMultipart("alternative")
    msg["Subject"] = f"🤖 AI Digest – {date_str}"
    msg["From"] = f"Daily AI News <{gmail_user}>"
    msg["To"] = recipient
    msg.attach(MIMEText(html, "html", "utf-8"))

    log.info("Sending email to %s ...", recipient)
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
        server.login(gmail_user, gmail_pass)
        server.sendmail(gmail_user, recipient, msg.as_string())
    log.info("Email sent successfully.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    cfg = load_config()
    keywords: list[str] = cfg.get("ai_keywords", [])
    topic_cfg = cfg.get("topics", {})
    date_str = now_utc().strftime("%B %d, %Y")

    log.info("=== AI News Digest – %s ===", date_str)

    # Wait for the network — handles laptop waking at 7 AM before Wi-Fi reconnects
    wait_for_internet()

    providers = [n for n, _ in _provider_chain()]
    if providers:
        log.info("LLM fallback chain: %s", " → ".join(providers))
    else:
        log.info("No LLM keys set — digest will have no AI summaries")

    # Fetch
    all_items: list[dict] = []
    all_items.extend(fetch_all_rss(cfg, keywords))
    all_items.extend(fetch_arxiv(cfg, keywords))
    all_items.extend(fetch_hackernews(cfg, keywords, topic_cfg))
    all_items.extend(fetch_reddit(cfg, keywords, topic_cfg))
    all_items.extend(fetch_youtube(cfg, keywords, topic_cfg))
    all_items.extend(fetch_tavily(cfg, keywords, topic_cfg))

    log.info("Total raw: %d  →  after dedup: ", len(all_items))
    unique = dedup(all_items)
    log.info("%d unique items", len(unique))

    sections = rank_and_select(unique, cfg)

    # AI enrichment — one Gemini call for everything
    market_brief, social_post = enrich_with_ai(sections)

    # Summary log
    log.info("=== SOURCE SUMMARY ===")
    source_counts: dict[str, int] = defaultdict(int)
    for item in unique:
        src = item["source"].split("(")[0].strip()
        source_counts[src] += 1
    for src, count in sorted(source_counts.items(), key=lambda x: -x[1]):
        log.info("  %-40s %d", src, count)

    log.info("=== SECTIONS SELECTED ===")
    for section, items in sections.items():
        log.info("  %-20s %d items", section, len(items))

    # Build & send
    html = build_html(sections, date_str, market_brief, social_post)

    with open("digest_preview.html", "w", encoding="utf-8") as f:
        f.write(html)
    log.info("Preview saved → digest_preview.html")

    if os.getenv("GMAIL_USER") and os.getenv("GMAIL_APP_PASSWORD") and os.getenv("RECIPIENT_EMAIL"):
        send_email(html, date_str)
    else:
        log.warning("Email env vars not set — skipping send.")


if __name__ == "__main__":
    main()
