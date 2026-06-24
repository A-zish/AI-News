# AI News Digest

A fully-automated, free AI news digest agent that runs daily on GitHub Actions and emails you a curated HTML digest at 7:00 AM IST.

**Sources:** RSS feeds (15 outlets) · arXiv · Hacker News · Reddit · YouTube · Tavily (optional)

---

## Quick Start (Local Test)

### 1. Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/ai-news-digest.git
cd ai-news-digest
pip install -r requirements.txt
```

### 2. Set up your `.env` file

```bash
cp .env.example .env
```

Edit `.env` with your values (see sections below for how to get each key).

### 3. Run locally

```bash
python main.py
```

This will:
- Fetch from all configured sources
- Print a summary log of items per source
- Save `digest_preview.html` (open in browser to preview)
- Send the email **only** if all three Gmail env vars are set

---

## Credentials Setup

### Gmail App Password (required)

You need a Gmail **App Password** — NOT your regular Gmail password.

1. Enable 2-Step Verification on your Google account: https://myaccount.google.com/security
2. Go to: https://myaccount.google.com/apppasswords
3. App name: `AI Digest` → click **Create**
4. Copy the 16-character password (with spaces is fine)

Set in `.env`:
```
GMAIL_USER=your.email@gmail.com
GMAIL_APP_PASSWORD=xxxx xxxx xxxx xxxx
RECIPIENT_EMAIL=your.email@gmail.com
```

### YouTube Data API v3 (required for YouTube section)

Free quota: **10,000 units/day** (one search = 100 units → ~100 searches/day free).

1. Go to: https://console.cloud.google.com
2. Create a project (or select existing)
3. Enable **YouTube Data API v3**: APIs & Services → Library → search "YouTube Data API v3" → Enable
4. Create credentials: APIs & Services → Credentials → Create Credentials → API key
5. (Optional) Restrict the key to YouTube Data API v3 for security

Set in `.env`:
```
YOUTUBE_API_KEY=AIza...
```

To skip YouTube entirely: leave `YOUTUBE_API_KEY` blank.

### Tavily API (optional)

Free tier: **1,000 searches/month**.

1. Sign up at: https://app.tavily.com
2. Copy your API key from the dashboard

Set in `.env`:
```
TAVILY_API_KEY=tvly-...
```

Leave blank to skip Tavily silently.

---

## GitHub Actions Setup

### 1. Push to GitHub

```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin https://github.com/YOUR_USERNAME/ai-news-digest.git
git push -u origin main
```

### 2. Add GitHub Secrets

Go to your repo → **Settings** → **Secrets and variables** → **Actions** → **New repository secret**

Add these secrets:

| Secret name | Value |
|---|---|
| `GMAIL_USER` | your.email@gmail.com |
| `GMAIL_APP_PASSWORD` | your 16-char app password |
| `RECIPIENT_EMAIL` | recipient@email.com |
| `YOUTUBE_API_KEY` | your YouTube API key |
| `TAVILY_API_KEY` | your Tavily key (or leave empty) |

### 3. Enable Actions

Go to **Actions** tab → click **"I understand my workflows, go ahead and enable them"** if prompted.

### 4. Test manually

Actions tab → **AI News Digest** → **Run workflow** → **Run workflow**

Check the run logs. The HTML digest is also saved as an artifact for 7 days.

### Scheduled time

The workflow runs at **01:30 UTC = 07:00 AM IST** every day. To change it, edit the `cron` line in `.github/workflows/daily.yml`.

---

## Customization

### Add or remove RSS feeds

Edit `config.yaml` → `rss_feeds`. Each entry needs `name` and `url`.

```yaml
rss_feeds:
  - name: "My New Feed"
    url: "https://example.com/feed.xml"
```

Dead feeds are automatically skipped (logged as warnings, never crash).

### Add YouTube channels

Find a channel's ID:
- Go to the channel page on YouTube
- Click "More" → "About" → share icon → "Copy channel ID"
- Or use: https://commentpicker.com/youtube-channel-id.php

Add to `config.yaml`:
```yaml
youtube:
  channel_ids:
    - "UC_your_channel_id_here"
```

### Change how many items appear

Edit `config.yaml` → `ranking` → `section_limits`:

```yaml
ranking:
  section_limits:
    news: 8        # RSS + Tavily
    research: 5    # arXiv
    community: 5   # HN + Reddit
    video: 4       # YouTube
```

### Add subreddits

```yaml
reddit:
  subreddits:
    - "LocalLLaMA"
    - "MachineLearning"
    - "artificial"   # add more here
```

---

## Architecture

```
main.py
├── load_config()           — reads config.yaml
├── fetch_all_rss()         — feedparser, 15+ outlets
├── fetch_arxiv()           — arxiv export API (free, no key)
├── fetch_hackernews()      — Algolia HN search API (free, no key)
├── fetch_reddit()          — Reddit .rss endpoints (free, no auth)
├── fetch_youtube()         — YouTube Data API v3 (free quota)
├── fetch_tavily()          — Tavily search API (optional)
├── dedup()                 — URL + fuzzy title deduplication
├── rank_and_select()       — recency × keyword relevance scoring
├── build_html()            — responsive dark-theme HTML email
└── send_email()            — Gmail SMTP SSL
```

Every network call is wrapped in `try/except` — one dead source never kills the run.

---

## Excluded sources (intentionally)

- Twitter/X — requires paid API
- LinkedIn — no public API / scraping blocked
- The Information, Bloomberg, Stratechery — paywalled
- Any site requiring login or paid subscription
