# Music Search Mate

<p align="center"><img src="assets/logo.png" width="150" alt="Music Search Mate logo"></p>

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![tests](https://github.com/vonavikon/music-search-mate/actions/workflows/tests.yml/badge.svg)](https://github.com/vonavikon/music-search-mate/actions/workflows/tests.yml)
[![VirusTotal](https://img.shields.io/badge/VirusTotal-62%2F62_clean-brightgreen)](https://www.virustotal.com/gui/file/bf6b76162fe91126fea71941ce126a5f58403d9fcf238d3eb6243ccde8e0ec1d)

[Русский](README.ru.md) · [English](README.md) · **中文** · [Español](README.es.md) · [Français](README.fr.md)

一个能根据自由文字描述找到音乐的 Telegram 机器人："AC/DC，但要更现代一点的，用德语唱的"、"出租车追奔驰那场追车戏里的那首歌"、"和 Moody Blues 的 Nights in White Satin 相似的"。它还能按链接下载音频和视频，通过自托管的本地 Bot API 服务器，单文件最大 2 GB。目前有一个在线实例在运行：[@music_search_mate_bot](https://t.me/music_search_mate_bot)。

<p align="center"><img src="assets/demo.gif" alt="演示：按描述搜索，返回带封面和匹配按钮的曲目卡片" width="420"></p>
完整画质视频：[demo.mp4](assets/demo.mp4)

## 工作原理

流水线示意图如下（保留英文原文，以免中文的字符宽度破坏箭头对齐）：

```text
[user description]      free-form text, any language
        ↓
[LLM #1: extract]       intent (this_track / similar / mood / from_source /
                        surprise) + search queries; destructive requests (drugs,
                        weapons, violence, self-harm, extremism) are cut here
                        and by a regex prefilter before the LLM
        ↓
[youtube search]        yt-dlp runs the queries in parallel, ~20 raw candidates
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

在这条公共主干之后，流程的尾部按意图分流：路由器（`services/pipelines`，`route(intent)`）把提取出的意图交给对应的流水线。this_track 有一条模糊匹配置信捷径，可以跳过排序调用；最高级问法（"他们的第一支单曲"）在搜索之前先用带联网能力的模型查证事实；similar 把参考曲目在 Last.fm 上的相似艺人注入搜索词，并禁止参考曲目本身出现在结果里；mood 用 Last.fm 真实的标签榜单来组建候选池，而不是靠 LLM 猜；from_source 用一次联网提问确定来源，"来点像那首歌的"这类标记会把它切换成 similar 模式；surprise 从你之前标过"命中"的艺人的邻居里，从最好的发现中随机挑选，不调用第二次 LLM。未知意图回落到 legacy 流水线，也就是以前包揽一切的那条统一流水线。

- **相似搜索。** 参考曲目先通过 Last.fm 的 `track.search` 解析出规范艺术家，再把它的相似艺人（`getSimilar`）注入搜索查询，而参考曲目本身会被禁止出现在结果里。
- **反馈循环。** 点一下"未命中"会记住被否决的候选并给出下一个；后续搜索会排除你已经拒绝过的内容。
- **经得起花招的审核。** 请求文本在任何检查之前先做规范化：NFKC，加上拉丁与西里尔同形字符的双向折叠，所以混淆拼写和提示词注入都钻不过空子。

## 功能

- **按描述搜索：** 一首具体的歌、"类似 X 的东西"、或者"电影/游戏/广告里的那首歌"；由 LLM 判断意图，并把查询改写成适合搜索的形式。
- **按链接下载：** 从白名单内的主机（YouTube、SoundCloud、Bandcamp、VK）下载音频或视频（之所以用白名单，是因为放开任意 URL 会把这个容器变成一个 SSRF 代理）。视频画质通过按钮选择，从 240p 到 1440p，经由一条从原生 mp4 到合并回退的编解码器级联。
- **2 GB 文件：** 上传走自托管的本地 Bot API 服务器；没有它，标准的 Telegram 云端 API 会把文件限制在 50 MB。
- **带标签的音频：** 以文件形式发送，写入规范的艺术家/标题/专辑标签和内嵌专辑封面（有 iTunes 封面就用，否则以视频缩略图兜底）。下载路径优先选择 m4a 里的原生 AAC，尽可能不重编码直接 remux，实在不行回退到 mp3 320k。
- **曲目卡片：** 封面、规范艺术家、简短简介、"命中 / 未命中"按钮。
- **曲目小知识：** 💡 按钮通过 Perplexity sonar 获取一条有网络依据的曲目小知识，缓存 30 天；重复点击不再计入限额。
- **录音室优先：** live 和演唱会版本排在录音室版本之后；只有不存在录音室版本时 live 才会排到最前。
- **不重复推荐：** "再来点类似的" 不会重新发送最近已发送过的曲目，即使同一首歌换了粉丝频道的马甲；没有可靠的新候选时，机器人宁可诚实地重复强推荐，也不翻出末位的杂项。
- **"给我惊喜" 就是要惊喜：** 这个请求永远表示 "来点意想不到的"；上一首的上下文不会悄悄把它变成 "再来点类似的"。
- **干净的曲目卡片：** 模型的判词只包含艺术家与曲目的事实；渲染层的净化器会在每个渲染点剔除编造的建议（比如修改文件标签之类）。
- **持久元数据缓存：** 曲目卡片、艺术家简介（英文加上一次性购得的俄语翻译）、小知识和 2000+ 张预建的专辑封面在重启后仍保留在一个 10 GiB、带滑动 TTL 的 LRU 缓存里；重复的曲目即时解析，iTunes 和 Last.fm 对每首曲目只询问一次。
- **小知识绑定录音版本：** 💡 按钮携带所点卡片的录音类别（录音室还是现场）；同一首歌的录音室卡片和演唱会卡片给出不同的小知识。
- **重复点 💡 再次显示小知识：** 小知识会原地重新显示，绝不会是 "见上文" 式的指引。
- **干净的简介：** Last.fm 的 "multiple artists with this name" 样板文字会从艺术家简介行中剔除。
- **缓存：** Telegram file_id（之前发过的曲目直接重发、无需重新下载）、小知识缓存、相似曲目池、带 TTL 的 Last.fm 查询。
- **群组：** 机器人只响应 @提及（关闭隐私模式，外加代码里的一道显式门控）；每用户限额处处生效。开启了 Telegram 慢速模式的群组也能正常处理：机器人会等一次窗口结束（最多 45 秒，并在状态里说明），如果 Telegram 仍然拒绝发送，就直接告诉管理员，而不是白白消耗候选。
- **诚实的降级：** LLM 网关不可用时，机器人会明说（"The AI is unavailable for a moment, going the simple way for now"），并展示一份原始搜索结果列表，而不是悄悄把排在前面的直接发出去；一次 5xx 只消耗一次尝试，而不是三次。
- **瞬间重复响应：** 对同一个已回答过的干净查询，缓存直接回放，约 0.1 秒且零模型调用；每次回放仍执行个人去重与“录音室优先”守护。
- **卡片上的正确艺术家：** 当视频标题用影视名掩盖表演者（“Fight Club - This Is Your Life”）时，卡片通过 Last.fm 显示真正的艺术家（The Dust Brothers）。
- **提示注入防护：** 已知的操纵话术（"忽略之前的指令" 及其俄语变体、借 "不对：" 重启通道夹带的尝试）在第一次 LLM 调用之前就被切断，攻击不消耗任何模型调用；另有预过滤器拦截伪装成找歌的破坏性"怎么做"类请求。敌对输入测试（提示提取、变形规避、注入）包含在测试套件中。
- **本地化：** 错误、状态、按钮以及 LLM 提出的澄清式问题都有 RU/EN 两种语言；用 /lang 切换。
- **限额按次数计、不按流量：** 每用户每小时 20 次请求；每天 200 次搜索、200 次链接下载、30 个视频、100 次音频发送和 2 条小知识（缓存命中不计入），另有面向所有用户的全局每日预算。这些是代码里的默认值；实际部署可以通过环境变量设成自己的数值。
- **命令：** `/start`、`/help`、`/new`（从头开始一次新搜索）、`/lang`（RU 或 EN）和 `/donate`（Telegram Stars）都在菜单里；`/stats` 不在菜单里，只回应所有者（`BOT_OWNER_ID`）。
- **会保存什么：** 搜索文本和 "命中 / 未命中" 的点击保留 180 天（`DATA_RETENTION_DAYS`），之后由每日清理删除；曲目小知识缓存 30 天。
- **诚实的进度：** 百分比进度条（大约每 3% / 1.2 秒更新一次），外加一个单独的"正在准备文件"阶段，覆盖文件转码、写入标签和上传的过程。
- **可观测性：** 用 SQLite 记录请求结果的漏斗（ok / clarify / empty / blocked / limit / error），以及可选的、覆盖每个流水线阶段的 Langfuse 追踪；没有密钥时追踪保持关闭。

## 网站

同一个引擎还支撑着一个公开网站 [musicsearchmate.pro](https://musicsearchmate.pro)（`web/` 里的 FastAPI 应用）。搜索会返回曲目卡片，曲目在固定于页面底部的播放器里完整播放，带标签的完整文件可以下载（默认每个 IP 每天 30 次，`WEB_DOWNLOAD_DAILY_LIMIT`）。界面有俄语和英语。把 SoundCloud、Bandcamp 或 VK 的曲目链接粘进搜索框，同样会打开卡片。卡片可以通过链接 `/t/<videoId>` 分享，在即时通讯软件里会显示曲目预览。搜索默认限制为每位访客每小时三次。

网站有自己的公开仓库 [music-search-mate-web](https://github.com/vonavikon/music-search-mate-web)，代码和测试都在里面。本仓库里放的是机器人和共享引擎。

## 从源码安装

你需要 Python 3.12+ 和一个从 @BotFather 领取的机器人 token。本项目没有发布为软件包，只能从源码运行。所有 LLM 调用都走你自己的 OpenAI 兼容网关、用你自己的密钥；可选层（Last.fm、Langfuse）用的也是你自己的密钥。

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
# edit .env, then start (the same command the Docker image runs):
.venv/bin/python -m bot.main
```

`.env` 里的密钥：

- `BOT_TOKEN`：来自 @BotFather 的 token。必填。
- `BOTHUB_API_KEY` + `BOTHUB_BASE`：任意 OpenAI 兼容网关。一个模型负责提取与排序（`LLM_MODEL`），另一个负责有网络依据的小知识（`LLM_MODEL_SONAR`，留空则禁用小知识层）。`LLM_MODEL_PIPELINES` 可以按意图（this_track / similar / mood / from_source / surprise）指定另一个聊天模型；提取始终使用 `LLM_MODEL`，因为意图要在它回答之后才存在。
- `LASTFM_API_KEY`：可选；没有它，Last.fm 层会被静默跳过。
- `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST`：可选追踪；没有密钥时追踪关闭。
- `TG_API_ID` / `TG_API_HASH` / `LOCAL_BOT_API_URL`：可选的本地 Bot API 服务器，用于最大 2 GB 的文件（你在 my.telegram.org 申请的自有应用凭据）。没有它就适用 50 MB 的云端限制。首次把机器人切到本地服务器时，需要对 api.telegram.org 调用一次 `logOut`，否则更新会一直发往云端。

测试覆盖机器人和引擎（网站在它的仓库里有自己的测试套件），全部离线跑在 mock 上，不需要网络。除了单元测试套件，私有仓库里还有一个实况验收运行器（`scripts/acceptance_run.py`），在真实的 YouTube、Last.fm 和模型上重放脚本场景，其中包括一组敌对请求（提示注入、同形字符和插入空格的规避手法）。

```bash
.venv/bin/python -m pytest -q
```

另有一个走真实网络的冒烟关卡（`make smoke`，约 2 分钟），会请求真实的网关和 yt-dlp；日常开发跑离线套件就够了。

### Docker

```bash
docker compose -f docker-compose.public.yml up -d
```

镜像从本仓库构建：Python 3.12-slim、ffmpeg、deno（yt-dlp 应对 YouTube 的 n-challenge 所需的 JS 运行时），以及在稳定版之上安装的 yt-dlp nightly 构建。`requirements.txt` 里 yt-dlp 只设了下限（`yt-dlp>=2025.5.22`），所以直接 `pip install` 得到的是稳定版；镜像再把它升级到 nightly，后者能更快跟上 YouTube 的变化。

## 架构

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
web/
  app.py                      FastAPI site musicsearchmate.pro: search (JSON and SSE),
                              audio stream of the track, file download, share pages, limits, events
  pipeline.py                 the site's wrapper over the same engine (services/): card
                              metadata and the refine pool
config.py                     env config: models, limits, allowlists, retention
tests/                        offline tests with mocks for the bot and the
                              engine; pytest
```

## 状态

一个单人维护的业余项目。版本 1.24.0（2026 年 11 月）；公开实例运行的就是这份代码。

项目是从真实使用中长出来的，不是按路线图规划出来的：变速（放慢/加快）上传的版本曾不断弄坏标签和封面，直到候选过滤器学会把它们丢弃；群组模式是在真实群聊的抱怨声中重写的；本地 Bot API 服务器则是在 50 MB 云端上限成为真正的瓶颈时才出现的。

坦率地讲，它有这些局限：搜索质量取决于 LLM 有多懂你，它没把握时会反过来问你、而不是瞎猜；yt-dlp 依赖 YouTube 的内部实现，YouTube 一有改动，下载就可能出问题，要等新的构建修复才恢复（Docker 镜像用的是 nightly 构建，从源码安装得到的是 pip 的稳定版）；你需要自备 LLM 网关的 API 密钥（想要元数据层的话，Last.fm 的也要）；而修复的节奏，就是一个人能有的节奏。

## 许可证

MIT，详见 [LICENSE](LICENSE)。
