# Music Search Mate

<p align="center"><img src="assets/logo.png" width="150" alt="Music Search Mate logo"></p>

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![tests](https://github.com/vonavikon/music-search-mate-bot/actions/workflows/tests.yml/badge.svg)](https://github.com/vonavikon/music-search-mate-bot/actions/workflows/tests.yml)
[![VirusTotal](https://img.shields.io/badge/VirusTotal-61%2F61_clean-brightgreen)](https://www.virustotal.com/gui/file/0959048b0b4c448c69a67f37282537679db9b3480901395b342e692d1c545859)

[Русский](README.ru.md) · **English** · [中文](README.zh.md) · [Español](README.es.md) · [Français](README.fr.md)

A Telegram bot that finds music from a free-form description: "AC/DC, but something more modern, and in German", "the song from the taxi chase with the Mercedes", "similar to Moody Blues, Nights in White Satin". It also downloads audio and video by link, up to 2 GB per file through a self-hosted local Bot API server. A live instance is running: [@music_search_mate_bot](https://t.me/music_search_mate_bot).

<p align="center"><img src="assets/demo.gif" alt="Demo: a search by description returns a track card with artwork and match buttons" width="420"></p>
Full quality video: [demo.mp4](assets/demo.mp4)

## How it works

```text
[user description]      free-form text, any language
        ↓
[LLM #1: extract]       intent (this_track / similar / mood / from_source /
                        surprise) + search queries; destructive requests (drugs,
                        weapons, violence, self-harm, extremism) are cut here
                        and by a regex prefilter before the LLM
        ↓
[youtube search]        yt-dlp runs three queries at a time, up to about 48 raw candidates
        ↓
[filter + enrich]       dedup and cleanup; Last.fm tags, iTunes metadata and album artwork
        ↓
[LLM #2: rank]          picks the best candidate, sets confidence; not confident enough
                        → asks a clarifying question instead of downloading
        ↓
[track card]            top-1 with artwork and artist bio, "hit / miss" buttons,
                        plus refine, "similar" and a fact button
        ↓
[download]              audio as a tagged file with embedded artwork; video only by link
```

Behind that common spine, the tail of the flow is split by intent: a router (`services/pipelines`, `route(intent)`) hands the extracted intent to its own pipeline. this_track gets a fuzzy confident-match shortcut that can skip the rank call, and superlative asks ("their first single") are fact-resolved through the web-grounded model before search; similar injects Last.fm neighbors of the reference into the queries and bans the reference itself from the results; mood builds candidate pools from real Last.fm tag charts instead of pure LLM guesses; from_source resolves the source with a web-grounded question, and "something like that song" markers switch it into similar mode; surprise picks at random among the top few candidates, without a second LLM call, from the neighbors of the artists you previously marked as a hit. Unknown intents fall back to the legacy single pipeline that used to serve everything.

- **Similar searches.** The reference track is resolved through Last.fm `track.search` into a canonical artist, its neighbors (`getSimilar`) are injected into the search queries, and the reference itself is banned from the results.
- **Feedback loop.** A "miss" tap remembers the rejected candidate and offers the next one; the follow-up search excludes what you already turned down.
- **Moderation that survives tricks.** The request text is normalized before any check: NFKC plus folding of Latin and Cyrillic homoglyph lookalikes in both directions, so obfuscated spellings and prompt injections do not slip through.

A recorded walkthrough of the web version: [how-it-works.mp4](https://github.com/vonavikon/music-search-mate-web/blob/main/docs/how-it-works.mp4).

## Features

- **Search by description:** a concrete track, "something similar to X", or "that song from the movie/game/ad"; the LLM picks the intent and rewrites the query for search.
- **Downloads by link:** audio or video from an allowlist of hosts (YouTube, SoundCloud, Bandcamp, VK; the allowlist exists because an open URL would turn the container into an SSRF proxy). Video quality is picked with buttons, 240p to 1440p, through a codec cascade from native mp4 to a merged fallback.
- **2 GB files:** uploads go through a self-hosted local Bot API server; without it the standard Telegram cloud API caps files at 50 MB.
- **Tagged audio:** sent as a file with canonical artist/title/album tags and embedded album artwork (iTunes artwork when available, video thumbnail as fallback). The download path takes yt-dlp's best audio stream and converts it to m4a at top quality (remuxed as is when already AAC); mp3 320k is the fallback.
- **Track card:** artwork, canonical artist, short bio, "hit / miss" buttons.
- **Track facts:** the 💡 button fetches one web-grounded fact about the track via Perplexity sonar, cached for 30 days; repeated taps are free.
- **Studio first:** live and concert recordings rank below studio versions; a live take only tops the list when no studio recording exists.
- **No repeats:** "more like this" avoids re-serving tracks delivered recently, even when the same song resurfaces under a fan-channel cover; when nothing fresh is trustworthy, the bot honestly repeats the strong pick instead of digging up tail junk.
- **"Surprise me" stays a surprise:** the request always means "play something unexpected"; the previous track's context never quietly turns it into "more like the last one".
- **Clean verdict cards:** the model's verdict is facts about the artist and the track; a sanitizer strips invented advice (file-tag tips and the like) at every render point.
- **Persistent metadata cache:** track cards, artist bios (EN plus bought-once RU translations), facts and 2000+ prebuilt album covers survive restarts in a 10 GiB LRU cache with a sliding TTL; a repeated track resolves instantly, and iTunes and Last.fm are asked once per track.
- **Facts bound to the record:** the 💡 button carries the record class (studio vs live) of the pressed card; the studio card and the concert card of the same song tell different facts.
- **Repeat 💡 shows the fact again:** the fact reappears in place, never a "see above" pointer.
- **Clean bios:** Last.fm's "multiple artists with this name" boilerplate is stripped from About-artist lines.
- **Caches:** Telegram file_id (a track sent before is re-sent without downloading again), fact cache, similar pools, Last.fm lookups with a TTL.
- **Groups:** the bot reacts only to @mentions (privacy mode off plus an explicit gate in code); per-user limits apply everywhere. Groups with Telegram slow mode are handled: the bot waits out the window once (up to 45 s, with a status note) and, if Telegram still refuses, tells the admins plainly instead of burning through candidates.
- **Graceful degradation:** when the LLM gateway is down, the bot says so ("the AI is unavailable for a moment, going the simple way for now") and shows a pick-list of raw search results instead of silently auto-sending whatever the search topped with; one 5xx costs one attempt, not three.
- **Instant repeats:** an identical clean query answered once is replayed from cache in ~0.1 s with no model calls; per-user no-repeat and studio-first guards still run on every replay.
- **Right artist on cards:** when a video title hides the performer behind a film or series name ("Fight Club - This Is Your Life"), the card shows the real artist (The Dust Brothers), resolved via Last.fm.
- **Prompt-injection gates:** known manipulation phrasings ("ignore previous instructions" and equivalents, attempts smuggled through the "not it:" restart channel, disguised spellings) never reach the search. With the easter-egg reaction off they are cut before the first LLM call (zero model calls); with it on, one call goes to the moderation verdict first. A separate prefilter stops destructive how-to requests dressed as song searches. The hostile-input battery (prompt extraction, evasions, injections) is part of the test suite.
- **Localization:** RU/EN for errors, buttons and the opening status; several search stages and the clarifying questions are Russian only; switch with /lang.
- **Limits, in pieces not gigabytes:** 20 requests an hour per user; per day 200 searches, 200 downloads by link, 30 videos, 100 audio sends and 2 facts (cache hits are free), plus global daily budgets for everyone. These are the code defaults; a deployment sets its own values by env.
- **Commands:** `/start`, `/help`, `/new` (fresh search), `/lang` (RU or EN) and `/donate` (Telegram Stars) are in the menu; `/stats` is not in the menu and answers only the owner (`BOT_OWNER_ID`); without the variable it is closed.
- **What is stored:** search texts and "hit / miss" taps are kept for 180 days (`DATA_RETENTION_DAYS`), then deleted by a daily cleanup; a track fact is cached for 30 days.
- **Honest progress:** a percent progress bar (updates roughly every 3% / 1.2 s) and a separate "preparing file" stage while the file is converted, tagged, and uploaded.
- **Observability:** a SQLite funnel of request outcomes (ok / clarify / empty / blocked / limit / error) and optional Langfuse tracing of every pipeline stage; tracing stays off without keys.

## Web site

The same engine runs a public web site, [musicsearchmate.pro](https://musicsearchmate.pro) (a FastAPI app that lives in the companion repository). A search returns a track card, the whole track plays in a player docked at the bottom of the page, and the full tagged file can be downloaded (30 downloads a day per IP by default, `WEB_DOWNLOAD_DAILY_LIMIT`). The interface is in Russian and English. A link to a track on SoundCloud, Bandcamp or VK pasted into the search field opens a card too. A card can be shared by a link, `/t/<videoId>`, which comes with a track preview in messengers. Searches are limited to three an hour per visitor by default.

The site has its own public repository, [music-search-mate-web](https://github.com/vonavikon/music-search-mate-web), with its code and tests. This repository ships the bot and the shared engine.

## Installing from source

You need Python 3.12+, ffmpeg and deno on PATH (yt-dlp needs deno for YouTube's JS challenge) and a bot token from @BotFather. The bot is not published as a package; source runs only. All LLM calls go through your own OpenAI-compatible gateway with your own key, and optional layers (Last.fm, Langfuse) use your keys too.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
# edit .env, then start (the same command the Docker image runs):
.venv/bin/python -m bot.main
```

Keys in `.env`:

- `BOT_TOKEN`: token from @BotFather. Required.
- `BOTHUB_API_KEY` + `BOTHUB_BASE`: any OpenAI-compatible gateway. One model extracts and ranks (`LLM_MODEL`), another does web-grounded facts (`LLM_MODEL_SONAR`, empty disables the fact layer). `LLM_MODEL_PIPELINES` optionally sets a different chat model per intent (this_track / similar / mood / from_source / surprise); extraction always runs on `LLM_MODEL`, since the intent only exists after it answers.
- `LASTFM_API_KEY`: optional; without it the Last.fm layer is skipped gracefully.
- `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST`: optional tracing; without keys tracing is off.
- `TG_API_ID` / `TG_API_HASH` / `LOCAL_BOT_API_URL`: optional local Bot API server for files up to 2 GB (your own app credentials from my.telegram.org). Without it the 50 MB cloud limit applies. When switching a bot to the local server for the first time, call `logOut` against api.telegram.org once, or updates keep going to the cloud. Video downloads also read `VIDEO_MAX_FILESIZE` (default `50M`); set it to `2000M` to get large videos.

Tests cover the bot and the engine (the site has its own suite in its repository) and run offline against mocks, no network needed. The suite includes a battery of hostile inputs (prompt injections, homoglyph and spaced-out evasions).

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

There is also a real-network smoke gate (`make smoke`, ~2 minutes) that hits the actual gateway and yt-dlp; the offline suite is enough for development.

### Docker

```bash
docker compose -f docker-compose.public.yml up -d
```

The image is built from this repository: Python 3.12-slim, ffmpeg, deno (a JS runtime yt-dlp needs for YouTube's n-challenge), and a nightly yt-dlp build installed on top of the stable release. `requirements.txt` only sets a lower bound for yt-dlp (`yt-dlp>=2025.5.22`), so a plain `pip install` gives the stable release; the image upgrades it to the nightly, which tracks YouTube changes faster.

## Architecture

```text
bot/
  main.py                     entrypoint (python -m bot.main): handlers, rate limiter,
                              local Bot API wiring, error handler
  handler.py                  message flow: search pipeline, URL fast path,
                              feedback / similar / clarify / download callbacks
services/
  llm_search.py               LLM #1 (extract) and LLM #2 (rank), moderation block,
                              similar-reference resolve via Last.fm
  pipelines/                  intent pipelines: route(intent) registry; this_track /
                              similar / mood / from_source / surprise each own the
                              post-extract tail, legacy pipeline is the fallback
  search.py                   yt-dlp metadata search without downloading
                              (YouTube first, SoundCloud as fallback)
  media.py                    audio/video download via yt-dlp subprocess, live progress,
                              temp TTL cleanup, circuit breaker
  metadata.py                 metadata cascade: yt-dlp info dict → Last.fm → iTunes artwork
  tag_enrichment.py           writes canonical tags and artwork into the file (ffmpeg)
  match_score.py              deterministic rule-based match score that guards auto-download
  store.py                    SQLite (aiosqlite): queries, feedback, usage limits, caches
  cache_api.py                msm-cache: HTTP facade over the shared metadata cache
                              (token-protected, loopback only); the site reads the
                              bot's cards, bios and facts through it
  observability.py            circuit breaker for upstreams, PII redaction in logs
  tracing.py                  optional Langfuse tracing, one trace per search
config.py                     env config: models, limits, allowlists, retention
tests/                        offline tests with mocks for the bot and the
                              engine; pytest
```

## Status

A pet project with one maintainer. Version 1.24.0 (November 2026); the public instance runs this code.

The project grew from real usage, not a roadmap: slowed-down and sped-up upload variants were breaking tags and artwork until the candidate filter learned to drop them; group mode was rebuilt after complaints from live group chats; the local Bot API server appeared when the 50 MB cloud ceiling became the actual limit.

Limitations, honestly: search quality depends on how well the LLM understands you, and when it is unsure it will ask back instead of guessing; yt-dlp lives on YouTube internals, so when YouTube changes something, downloads can break until a new build fixes it (the Docker image takes the nightly builds, a source install gets the stable release from pip); you need your own API keys for the LLM gateway (Last.fm too, if you want the metadata layer); and the pace of fixes is one person's.

## License

MIT, see [LICENSE](LICENSE).
