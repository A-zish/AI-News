#!/usr/bin/env python3
"""
AI News Digest Agent
Fetches AI news from multiple free sources, ranks by relevance, and emails an HTML digest.
"""

import os
import re
import logging
import smtplib
import hashlib
import urllib.parse
from datetime import datetime, timezone, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from collections import defaultdict
from typing import Optional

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


def normalize_url(url: str) -> str:
    """Strip query params / fragments for dedup."""
    parsed = urllib.parse.urlparse(url.strip())
    return parsed.scheme + "://" + parsed.netloc + parsed.path.rstrip("/")


def normalize_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())


def relevance_score(text: str, keywords: list[str]) -> float:
    text_lower = text.lower()
    return sum(1 for kw in keywords if kw in text_lower)


def parse_dt(dt_str: str) -> Optional[datetime]:
    """Best-effort datetime parse from various formats."""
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


def safe_get(url: str, timeout: int = 10, **kwargs) -> Optional[requests.Response]:
    try:
        resp = requests.get(url, timeout=timeout, **kwargs)
        resp.raise_for_status()
        return resp
    except Exception as e:
        log.warning("HTTP error for %s: %s", url, e)
        return None


# ---------------------------------------------------------------------------
# Source: RSS Feeds
# ---------------------------------------------------------------------------

def fetch_rss(feed_cfg: dict, lookback_hours: int, keywords: list[str]) -> list[dict]:
    name = feed_cfg["name"]
    url = feed_cfg["url"]
    items = []
    cutoff = now_utc() - timedelta(hours=lookback_hours)

    try:
        parsed = feedparser.parse(url, request_headers={"User-Agent": "AI-Digest-Bot/1.0"})
        if parsed.bozo and not parsed.entries:
            log.warning("Feed error [%s]: %s", name, parsed.bozo_exception)
            return []

        for entry in parsed.entries:
            pub = (
                entry.get("published")
                or entry.get("updated")
                or entry.get("created")
                or ""
            )
            dt = parse_dt(pub)

            # Accept items even without a parseable date (published today assumed)
            if dt and dt < cutoff:
                continue

            title = entry.get("title", "").strip()
            link = entry.get("link", "").strip()
            if not title or not link:
                continue

            items.append({
                "title": title,
                "url": link,
                "source": name,
                "published": dt or now_utc(),
                "section": "news",
                "score": relevance_score(title, keywords),
            })
    except Exception as e:
        log.warning("Failed to fetch RSS [%s]: %s", name, e)

    log.info("RSS [%s]: %d items", name, len(items))
    return items


def fetch_all_rss(cfg: dict, keywords: list[str]) -> list[dict]:
    lookback = cfg.get("hacker_news", {}).get("lookback_hours", 24)
    all_items = []
    for feed in cfg.get("rss_feeds", []):
        all_items.extend(fetch_rss(feed, lookback_hours=48, keywords=keywords))
    return all_items


# ---------------------------------------------------------------------------
# Source: arXiv
# ---------------------------------------------------------------------------

def fetch_arxiv(cfg: dict, keywords: list[str]) -> list[dict]:
    arxiv_cfg = cfg.get("arxiv", {})
    cats = arxiv_cfg.get("categories", ["cs.AI", "cs.LG"])
    max_results = arxiv_cfg.get("max_results", 20)
    lookback_hours = arxiv_cfg.get("lookback_hours", 24)
    cutoff = now_utc() - timedelta(hours=lookback_hours)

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
            title_el = entry.find("atom:title", ns)
            link_el = entry.find("atom:id", ns)
            pub_el = entry.find("atom:published", ns)
            summary_el = entry.find("atom:summary", ns)

            title = (title_el.text or "").strip().replace("\n", " ")
            link = (link_el.text or "").strip()
            pub_str = (pub_el.text or "").strip()
            summary = (summary_el.text or "").strip()[:300]

            dt = parse_dt(pub_str)
            if dt and dt < cutoff:
                continue
            if not title or not link:
                continue

            # Convert abstract URL to HTML page
            link = link.replace("http://arxiv.org/abs/", "https://arxiv.org/abs/")

            items.append({
                "title": title,
                "url": link,
                "source": "arXiv",
                "published": dt or now_utc(),
                "section": "research",
                "score": relevance_score(title + " " + summary, keywords),
                "summary": summary,
            })
    except Exception as e:
        log.warning("arXiv fetch failed: %s", e)

    log.info("arXiv: %d items", len(items))
    return items


# ---------------------------------------------------------------------------
# Source: Hacker News (Algolia API)
# ---------------------------------------------------------------------------

def fetch_hackernews(cfg: dict, keywords: list[str]) -> list[dict]:
    hn_cfg = cfg.get("hacker_news", {})
    queries = hn_cfg.get("queries", ["AI", "LLM"])
    min_score = hn_cfg.get("min_score", 50)
    lookback_hours = hn_cfg.get("lookback_hours", 24)
    cutoff = now_utc() - timedelta(hours=lookback_hours)
    cutoff_ts = int(cutoff.timestamp())

    seen_ids = set()
    items = []

    for query in queries:
        try:
            # Algolia requires numericFilters as repeated params (list of tuples)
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

            data = resp.json()
            for hit in data.get("hits", []):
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

                items.append({
                    "title": title,
                    "url": url,
                    "source": f"Hacker News ({points} pts)",
                    "published": dt,
                    "section": "community",
                    "score": relevance_score(title, keywords) + min(points / 100, 5),
                })
        except Exception as e:
            log.warning("HN fetch failed for query '%s': %s", query, e)

    log.info("Hacker News: %d items", len(items))
    return items


# ---------------------------------------------------------------------------
# Source: Reddit (free RSS, no auth)
# ---------------------------------------------------------------------------

def fetch_reddit(cfg: dict, keywords: list[str]) -> list[dict]:
    reddit_cfg = cfg.get("reddit", {})
    subreddits = reddit_cfg.get("subreddits", [])
    lookback_hours = reddit_cfg.get("lookback_hours", 24)
    cutoff = now_utc() - timedelta(hours=lookback_hours)

    items = []
    headers = {"User-Agent": "AI-Digest-Bot/1.0 (by /u/ai_digest)"}

    for sub in subreddits:
        try:
            url = f"https://www.reddit.com/r/{sub}/top/.rss?t=day&limit=25"
            parsed = feedparser.parse(url, request_headers=headers)

            if parsed.bozo and not parsed.entries:
                log.warning("Reddit RSS error [r/%s]: %s", sub, parsed.bozo_exception)
                continue

            count = 0
            for entry in parsed.entries:
                pub = entry.get("published") or entry.get("updated") or ""
                dt = parse_dt(pub)
                if dt and dt < cutoff:
                    continue

                title = entry.get("title", "").strip()
                link = entry.get("link", "").strip()
                if not title or not link:
                    continue

                items.append({
                    "title": title,
                    "url": link,
                    "source": f"r/{sub}",
                    "published": dt or now_utc(),
                    "section": "community",
                    "score": relevance_score(title, keywords),
                })
                count += 1

            log.info("Reddit [r/%s]: %d items", sub, count)
        except Exception as e:
            log.warning("Reddit fetch failed [r/%s]: %s", sub, e)

    return items


# ---------------------------------------------------------------------------
# Source: YouTube Data API v3
# ---------------------------------------------------------------------------

def fetch_youtube(cfg: dict, keywords: list[str]) -> list[dict]:
    api_key = os.getenv("YOUTUBE_API_KEY", "").strip()
    if not api_key:
        log.info("YouTube: YOUTUBE_API_KEY not set, skipping.")
        return []

    yt_cfg = cfg.get("youtube", {})
    channel_ids = yt_cfg.get("channel_ids", [])
    lookback_hours = yt_cfg.get("lookback_hours", 24)
    max_results = yt_cfg.get("max_results", 10)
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
                "maxResults": max_results,
                "key": api_key,
            }
            resp = safe_get("https://www.googleapis.com/youtube/v3/search", params=params)
            if not resp:
                continue

            data = resp.json()
            if "error" in data:
                log.warning("YouTube API error for %s: %s", channel_id, data["error"].get("message"))
                continue

            for item in data.get("items", []):
                snippet = item.get("snippet", {})
                video_id = item.get("id", {}).get("videoId")
                if not video_id:
                    continue

                title = snippet.get("title", "").strip()
                channel = snippet.get("channelTitle", channel_id)
                pub_str = snippet.get("publishedAt", "")
                dt = parse_dt(pub_str)

                if not title:
                    continue

                items.append({
                    "title": title,
                    "url": f"https://www.youtube.com/watch?v={video_id}",
                    "source": f"YouTube / {channel}",
                    "published": dt or now_utc(),
                    "section": "video",
                    "score": relevance_score(title, keywords),
                })
        except Exception as e:
            log.warning("YouTube fetch failed [%s]: %s", channel_id, e)

    log.info("YouTube: %d items", len(items))
    return items


# ---------------------------------------------------------------------------
# Source: Tavily (optional)
# ---------------------------------------------------------------------------

def fetch_tavily(cfg: dict, keywords: list[str]) -> list[dict]:
    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        log.info("Tavily: TAVILY_API_KEY not set, skipping.")
        return []

    tavily_cfg = cfg.get("tavily", {})
    queries = tavily_cfg.get("queries", [])
    max_per_query = tavily_cfg.get("max_results_per_query", 3)

    items = []
    for query in queries:
        try:
            payload = {
                "api_key": api_key,
                "query": query,
                "search_depth": "basic",
                "max_results": max_per_query,
                "include_answer": False,
            }
            resp = requests.post(
                "https://api.tavily.com/search",
                json=payload,
                timeout=15,
            )
            resp.raise_for_status()
            data = resp.json()

            for result in data.get("results", []):
                title = (result.get("title") or "").strip()
                url = (result.get("url") or "").strip()
                if not title or not url:
                    continue

                items.append({
                    "title": title,
                    "url": url,
                    "source": "Tavily Search",
                    "published": now_utc(),
                    "section": "news",
                    "score": relevance_score(title, keywords) + 1,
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

        # Skip if exact URL seen
        if norm_url in seen_urls:
            continue

        # Skip if very similar title seen (simple prefix match, len > 20)
        if len(norm_title) > 20 and norm_title in seen_titles:
            continue

        seen_urls.add(norm_url)
        seen_titles.add(norm_title)
        result.append(item)

    return result


def rank_and_select(items: list[dict], cfg: dict) -> dict[str, list[dict]]:
    ranking_cfg = cfg.get("ranking", {})
    section_limits = ranking_cfg.get("section_limits", {
        "news": 8, "research": 5, "community": 5, "video": 4
    })

    # Sort by recency first, then relevance score
    reference_time = now_utc()
    for item in items:
        pub = item.get("published") or reference_time
        if isinstance(pub, datetime) and pub.tzinfo is None:
            pub = pub.replace(tzinfo=timezone.utc)
        age_hours = max(0, (reference_time - pub).total_seconds() / 3600)
        # Decay: full score within 6h, halved at 24h
        recency_bonus = max(0, 5 - age_hours / 6)
        item["final_score"] = item.get("score", 0) + recency_bonus

    by_section: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_section[item["section"]].append(item)

    result = {}
    for section, limit in section_limits.items():
        section_items = sorted(
            by_section.get(section, []),
            key=lambda x: x["final_score"],
            reverse=True,
        )
        result[section] = section_items[:limit]

    return result


# ---------------------------------------------------------------------------
# HTML Email
# ---------------------------------------------------------------------------

SECTION_LABELS = {
    "news": "📰 News",
    "research": "🔬 Research (arXiv)",
    "community": "💬 Community (HN + Reddit)",
    "video": "🎬 Video",
}

SECTION_ORDER = ["news", "research", "community", "video"]


def build_html(sections: dict[str, list[dict]], date_str: str) -> str:
    total = sum(len(v) for v in sections.values())

    sections_html = ""
    for section_key in SECTION_ORDER:
        items = sections.get(section_key, [])
        if not items:
            continue

        label = SECTION_LABELS.get(section_key, section_key.title())
        rows = ""
        for item in items:
            title = item["title"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            url = item["url"]
            source = item["source"].replace("&", "&amp;")
            pub = item.get("published")
            time_str = pub.strftime("%b %d, %H:%M UTC") if isinstance(pub, datetime) else ""

            rows += f"""
            <tr>
              <td style="padding:10px 0;border-bottom:1px solid #2a2a2a;">
                <a href="{url}" style="color:#7eb8f7;text-decoration:none;font-size:15px;font-weight:500;line-height:1.4;">{title}</a>
                <br>
                <span style="color:#888;font-size:12px;">{source}</span>
                {f'<span style="color:#555;font-size:12px;"> &middot; {time_str}</span>' if time_str else ''}
              </td>
            </tr>"""

        sections_html += f"""
        <tr>
          <td style="padding:20px 0 6px 0;">
            <span style="color:#e0a060;font-size:13px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;">{label}</span>
          </td>
        </tr>
        {rows}"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI News Digest – {date_str}</title>
</head>
<body style="margin:0;padding:0;background:#0d0d0d;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;">
  <table width="100%" cellpadding="0" cellspacing="0" style="background:#0d0d0d;">
    <tr>
      <td align="center" style="padding:32px 16px;">
        <table width="600" cellpadding="0" cellspacing="0" style="max-width:600px;width:100%;">

          <!-- Header -->
          <tr>
            <td style="background:linear-gradient(135deg,#1a1a2e 0%,#16213e 100%);border-radius:12px 12px 0 0;padding:32px 32px 24px;">
              <div style="font-size:11px;color:#7eb8f7;letter-spacing:0.15em;text-transform:uppercase;margin-bottom:8px;">Daily Intelligence</div>
              <div style="font-size:26px;font-weight:700;color:#ffffff;line-height:1.2;">AI News Digest</div>
              <div style="font-size:13px;color:#888;margin-top:6px;">{date_str} &middot; {total} items curated</div>
            </td>
          </tr>

          <!-- Body -->
          <tr>
            <td style="background:#111111;padding:8px 32px 24px;border-radius:0 0 12px 12px;">
              <table width="100%" cellpadding="0" cellspacing="0">
                {sections_html}
              </table>
            </td>
          </tr>

          <!-- Footer -->
          <tr>
            <td style="padding:24px 0 0;text-align:center;">
              <span style="color:#444;font-size:11px;">
                Automated digest · Free sources only · No tracking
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
    msg["Subject"] = f"AI Digest – {date_str}"
    msg["From"] = f"AI Digest <{gmail_user}>"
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
    date_str = now_utc().strftime("%B %d, %Y")

    log.info("=== AI News Digest – %s ===", date_str)

    # Fetch from all sources
    all_items: list[dict] = []

    rss_items = fetch_all_rss(cfg, keywords)
    all_items.extend(rss_items)

    arxiv_items = fetch_arxiv(cfg, keywords)
    all_items.extend(arxiv_items)

    hn_items = fetch_hackernews(cfg, keywords)
    all_items.extend(hn_items)

    reddit_items = fetch_reddit(cfg, keywords)
    all_items.extend(reddit_items)

    yt_items = fetch_youtube(cfg, keywords)
    all_items.extend(yt_items)

    tavily_items = fetch_tavily(cfg, keywords)
    all_items.extend(tavily_items)

    log.info("Total raw items: %d", len(all_items))

    # Dedup
    unique_items = dedup(all_items)
    log.info("After dedup: %d items", len(unique_items))

    # Rank and group
    sections = rank_and_select(unique_items, cfg)

    # Summary log
    log.info("=== SOURCE SUMMARY ===")
    source_counts: dict[str, int] = defaultdict(int)
    for item in unique_items:
        source_counts[item["source"]] += 1
    for source, count in sorted(source_counts.items(), key=lambda x: -x[1]):
        log.info("  %-40s %d", source, count)

    log.info("=== SELECTED ITEMS ===")
    for section, items in sections.items():
        log.info("  %s: %d items", section, len(items))

    # Build and send
    html = build_html(sections, date_str)

    # Write HTML locally for inspection
    with open("digest_preview.html", "w", encoding="utf-8") as f:
        f.write(html)
    log.info("Preview saved to digest_preview.html")

    # Send email (requires env vars)
    if os.getenv("GMAIL_USER") and os.getenv("GMAIL_APP_PASSWORD") and os.getenv("RECIPIENT_EMAIL"):
        send_email(html, date_str)
    else:
        log.warning("Email env vars not set — skipping send. Check digest_preview.html locally.")


if __name__ == "__main__":
    main()
