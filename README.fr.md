# Music Search Mate

<p align="center"><img src="assets/logo.png" width="150" alt="Music Search Mate logo"></p>

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![tests](https://github.com/vonavikon/music-search-mate-bot/actions/workflows/tests.yml/badge.svg)](https://github.com/vonavikon/music-search-mate-bot/actions/workflows/tests.yml)
[![VirusTotal](https://img.shields.io/badge/VirusTotal-61%2F61_clean-brightgreen)](https://www.virustotal.com/gui/file/0959048b0b4c448c69a67f37282537679db9b3480901395b342e692d1c545859)

[Русский](README.ru.md) · [English](README.md) · [中文](README.zh.md) · [Español](README.es.md) · **Français**

Un bot Telegram qui trouve de la musique à partir d'une description libre: « dans le style d'AC/DC, mais plus récent, et en allemand », « la chanson de la poursuite en taxi avec la Mercedes », « quelque chose comme Moody Blues, Nights in White Satin ». Il télécharge aussi l'audio et la vidéo depuis un lien, jusqu'à 2 Go par fichier via un serveur Bot API local auto-hébergé. Une instance est en ligne: [@music_search_mate_bot](https://t.me/music_search_mate_bot).

<p align="center"><img src="assets/demo.gif" alt="Démo: une recherche par description renvoie une fiche du morceau avec pochette et boutons de correspondance" width="420"></p>
Vidéo en pleine qualité: [demo.mp4](assets/demo.mp4)

## Comment ça marche

Le schéma du pipeline ci-dessous est laissé en anglais pour préserver l'alignement des flèches.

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

Derrière cette colonne commune, la fin du flux se divise selon l'intention: un routeur (`services/pipelines`, `route(intent)`) confie l'intention extraite à son propre pipeline. this_track dispose d'un raccourci flou de correspondance sûre qui peut éviter l'appel de classement, et les demandes au superlatif («leur premier single») sont résolues par un fait du modèle avec recherche web avant la recherche; similar injecte dans les requêtes les voisins Last.fm de la référence et bannit la référence elle-même des résultats; mood construit des pools de candidats à partir des vrais classements de tags Last.fm plutôt que de suppositions du LLM; from_source résout la source par une question avec recherche web, et les marqueurs du genre «un truc comme cette chanson» le font passer en mode similar; surprise choisit au hasard parmi les meilleures trouvailles prises chez les voisins des artistes que vous avez marqués comme réussites, sans second appel au LLM. Les intentions inconnues basculent sur le pipeline hérité (legacy), celui qui servait à tout avant.

- **Recherche de morceaux similaires.** Le morceau de référence est résolu via `track.search` de Last.fm en un artiste canonique, ses voisins (`getSimilar`) sont injectés dans les requêtes de recherche, et la référence elle-même est bannie des résultats.
- **Boucle de retour.** Un appui sur « miss » (raté) mémorise le candidat rejeté et propose le suivant; la recherche suivante exclut ce que vous avez déjà écarté.
- **Une modération qui résiste aux astuces.** Le texte de la requête est normalisé avant toute vérification: NFKC plus repliement des homoglyphes latins et cyrilliques ressemblants, dans les deux sens, si bien que les orthographes obfusquées et les injections de prompt ne passent pas.

Une visite guidée enregistrée de la version web: [how-it-works.mp4](https://github.com/vonavikon/music-search-mate-web/blob/main/docs/how-it-works.mp4).

## Fonctionnalités

- **Recherche par description:** un morceau précis, « quelque chose comme X » ou « cette chanson du film/du jeu/de la pub»; le LLM détermine l'intention et reformule la requête pour la recherche.
- **Téléchargements par lien:** audio ou vidéo depuis une liste d'hôtes autorisés (YouTube, SoundCloud, Bandcamp, VK; cette liste existe parce qu'une URL libre transformerait le conteneur en proxy SSRF). La qualité vidéo se choisit via des boutons, de 240p à 1440p, à travers une cascade de codecs du mp4 natif jusqu'à un repli par fusion des flux.
- **Fichiers de 2 Go:** les envois passent par un serveur Bot API local auto-hébergé; sans lui, l'API cloud standard de Telegram plafonne les fichiers à 50 Mo.
- **Audio avec tags:** envoyé sous forme de fichier avec des tags canoniques artiste/titre/album et la pochette intégrée (pochette iTunes quand elle existe, miniature de la vidéo en repli). Le chemin de téléchargement prend le meilleur flux audio de yt-dlp et le convertit en m4a à la qualité maximale (remuxé tel quel s'il est déjà en AAC); le repli est le mp3 320k.
- **Fiche du morceau:** pochette, artiste canonique, courte bio, boutons « hit / miss » (trouvé / raté).
- **Faits sur le morceau:** le bouton 💡 va chercher un fait sur le morceau, ancré dans le web, via Perplexity sonar, mis en cache pour 30 jours; les appuis répétés sont gratuits.
- **Le studio d'abord:** les enregistrements live et de concert passent après les versions studio; une version live ne prend la tête que lorsqu'aucune version studio n'existe.
- **Sans répétitions:** "encore dans le même esprit" ne réenvoie pas les morceaux livrés récemment, même si la même chanson réapparaît sous la jaquette d'une chaîne de fans; faute de candidat neuf fiable, le bot répète honnêtement le bon choix plutôt que de remonter des fonds de liste.
- **"Surprends-moi" reste une surprise:** la demande signifie toujours "mets de l'inattendu"; le contexte du morceau précédent ne la transforme jamais discrètement en "encore du même genre".
- **Fiches propres:** le verdict du modèle ne contient que des faits sur l'artiste et le morceau; un assainisseur supprime les conseils inventés (astuces sur les balises de fichier, etc.) à chaque point de rendu.
- **Cache persistant de métadonnées:** les fiches de morceaux, les bios d'artistes (EN plus traductions RU achetées une seule fois), les faits et 2000+ pochettes d'album préconstruites survivent aux redémarrages dans un cache LRU de 10 GiB à TTL glissant; un morceau répété se résout instantanément, et iTunes et Last.fm ne sont interrogés qu'une fois par morceau.
- **Faits liés à l'enregistrement:** le bouton 💡 porte la classe d'enregistrement (studio ou live) de la fiche sur laquelle on appuie; la fiche studio et la fiche concert d'une même chanson racontent des faits différents.
- **Répéter 💡 réaffiche le fait:** le fait réapparaît à sa place, jamais sous forme de renvoi « voir plus haut ».
- **Bios propres:** la mention standard de Last.fm « multiple artists with this name » est retirée des lignes sur l'artiste.
- **Caches:** file_id Telegram (un morceau déjà envoyé est renvoyé sans retéléchargement), cache des faits, pools de morceaux similaires, consultations Last.fm avec TTL.
- **Groupes:** le bot ne réagit qu'aux @mentions (mode confidentialité désactivé plus un garde-fou explicite dans le code); les limites par utilisateur s'appliquent partout. Les groupes en mode lent de Telegram sont gérés: le bot attend une seule fois la fin de la fenêtre (45 s au maximum, avec une note dans le statut) et, si Telegram refuse toujours, le dit clairement aux administrateurs au lieu de brûler des candidats.
- **Dégradation honnête:** quand la passerelle du LLM ne répond pas, le bot le dit ("The AI is unavailable for a moment, going the simple way for now") et affiche une liste de résultats de recherche bruts au lieu d'envoyer en silence ce qui arrivait en tête; une erreur 5xx coûte un essai, pas trois.
- **Répétitions instantanées:** une même requête propre déjà traitée est rejouée depuis le cache en ~0,1 s sans appel au modèle; les garde-fous anti-répétition et studio-d'abord s'appliquent à chaque rejeu.
- **Le bon artiste sur la fiche:** quand le titre de la vidéo cache l'interprète derrière un nom de film ou de série ("Fight Club - This Is Your Life"), la fiche affiche le véritable artiste (The Dust Brothers) via Last.fm.
- **Barrières anti injection de prompt:** les formulations de manipulation connues ("ignore previous instructions" et équivalents, tentatives passées par le canal de redémarrage "pas ça:", orthographes déguisées) n'atteignent jamais la recherche. Sans la réaction-plaisanterie, elles sont coupées avant le premier appel au LLM (zéro appel au modèle); avec elle, un appel sert d'abord au verdict de modération. Un préfiltre séparé arrête les demandes destructrices de type "comment faire" déguisées en recherche de chanson. La batterie d'entrées hostiles (extraction de prompt, évasions, injections) fait partie de la suite de tests.
- **Localisation:** RU/EN pour les erreurs, les boutons et le statut d'ouverture; plusieurs étapes de la recherche et les questions de clarification n'existent qu'en russe; on bascule avec /lang.
- **Limites, en unités plutôt qu'en gigaoctets:** 20 requêtes par heure et par utilisateur; par jour 200 recherches, 200 téléchargements par lien, 30 vidéos, 100 envois d'audio et 2 faits (les accès en cache sont gratuits), plus des budgets journaliers globaux pour tout le monde. Ce sont les valeurs par défaut du code; chaque déploiement règle les siennes par variables d'environnement.
- **Commandes:** `/start`, `/help`, `/new` (recherche depuis zéro), `/lang` (RU ou EN) et `/donate` (Stars Telegram) figurent dans le menu; `/stats` n'est pas dans le menu et ne répond qu'au propriétaire (`BOT_OWNER_ID`); sans la variable, la commande est fermée.
- **Ce qui est conservé:** les textes des requêtes et les appuis sur « hit / miss » sont gardés 180 jours (`DATA_RETENTION_DAYS`), puis supprimés par un nettoyage quotidien; un fait sur un morceau reste en cache 30 jours.
- **Progression honnête:** une barre de progression en pourcentage (mise à jour environ tous les 3 % / 1,2 s) et une étape distincte « préparation du fichier » pendant que le fichier est converti, tagué et envoyé.
- **Observabilité:** un funnel SQLite de l'issue des requêtes (ok / clarify / empty / blocked / limit / error) et un traçage Langfuse optionnel de chaque étape du pipeline; sans les clés, le traçage reste désactivé.

## Site web

Le même moteur fait tourner un site public, [musicsearchmate.pro](https://musicsearchmate.pro) (une application FastAPI qui vit dans le dépôt compagnon). Une recherche renvoie une fiche du morceau, le morceau se joue en entier dans un lecteur fixé en bas de la page, et le fichier complet avec tags peut être téléchargé (30 téléchargements par jour et par IP par défaut, `WEB_DOWNLOAD_DAILY_LIMIT`). L'interface est en russe et en anglais. Un lien vers un morceau de SoundCloud, Bandcamp ou VK collé dans le champ de recherche ouvre aussi une fiche. La fiche se partage par un lien, `/t/<videoId>`, qui affiche un aperçu du morceau dans les messageries. Les recherches sont limitées à trois par heure et par visiteur par défaut.

Le site a son propre dépôt public, [music-search-mate-web](https://github.com/vonavikon/music-search-mate-web), avec son code et ses tests. Ce dépôt contient le bot et le moteur partagé.

## Installation depuis les sources

Il vous faut Python 3.12+, ffmpeg et deno dans le PATH (yt-dlp a besoin de deno pour le défi JS de YouTube) et un token de bot obtenu auprès de @BotFather. Le bot n'est pas publié comme paquet; il se lance uniquement depuis les sources. Tous les appels LLM passent par votre propre passerelle compatible OpenAI avec votre propre clé, et les couches optionnelles (Last.fm, Langfuse) utilisent elles aussi vos clés.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
# edit .env, then start (the same command the Docker image runs):
.venv/bin/python -m bot.main
```

Clés dans `.env`:

- `BOT_TOKEN`: token de @BotFather. Obligatoire.
- `BOTHUB_API_KEY` + `BOTHUB_BASE`: n'importe quelle passerelle compatible OpenAI. Un modèle fait l'extraction et le classement (`LLM_MODEL`), un autre s'occupe des faits ancrés dans le web (`LLM_MODEL_SONAR`, une valeur vide désactive la couche de faits). `LLM_MODEL_PIPELINES` permet de définir un autre modèle de chat par intention (this_track / similar / mood / from_source / surprise); l'extraction passe toujours par `LLM_MODEL`, car l'intention n'existe qu'après sa réponse.
- `LASTFM_API_KEY`: optionnel; sans lui, la couche Last.fm est simplement ignorée.
- `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST`: traçage optionnel; sans les clés, le traçage est désactivé.
- `TG_API_ID` / `TG_API_HASH` / `LOCAL_BOT_API_URL`: serveur Bot API local optionnel pour des fichiers jusqu'à 2 Go (vos propres identifiants d'application depuis my.telegram.org). Sans lui, la limite cloud de 50 Mo s'applique. Lors du premier passage d'un bot au serveur local, appelez `logOut` une fois contre api.telegram.org, sinon les updates continuent de partir vers le cloud. Les téléchargements vidéo lisent aussi `VIDEO_MAX_FILESIZE` (`50M` par défaut); mettez `2000M` pour télécharger de grosses vidéos.

Les tests couvrent le bot et le moteur (le site a sa propre suite dans son dépôt) et tournent hors ligne sur des mocks, sans réseau nécessaire. La suite comprend une batterie d'entrées hostiles (injections de prompt, contournements par homoglyphes et par espaces insérés).

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

Il existe aussi un test smoke sur réseau réel (`make smoke`, ~2 minutes) qui sollicite la passerelle et yt-dlp pour de vrai; la suite hors ligne suffit pour développer.

### Docker

```bash
docker compose -f docker-compose.public.yml up -d
```

L'image est construite depuis ce dépôt: Python 3.12-slim, ffmpeg, deno (un runtime JS dont yt-dlp a besoin pour le n-challenge de YouTube), et un build nightly de yt-dlp installé par-dessus la version stable. Dans `requirements.txt`, yt-dlp n'a qu'une borne inférieure (`yt-dlp>=2025.5.22`), donc un simple `pip install` donne la version stable; l'image la remplace par la nightly, qui suit de plus près les changements de YouTube.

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

## Statut

Un projet personnel avec un seul mainteneur. Version 1.24.0 (novembre 2026); l'instance publique exécute ce code.

Le projet a grandi à partir d'un usage réel, pas d'une feuille de route: les variantes ralenties et accélérées des morceaux cassaient les tags et les pochettes jusqu'à ce que le filtre de candidats apprenne à les écarter; le mode groupes a été refait après des plaintes venant de vrais chats de groupe; le serveur Bot API local est apparu quand le plafond cloud de 50 Mo est devenu la limite réelle.

Les limites, sans détour: la qualité de recherche dépend de la façon dont le LLM vous comprend, et quand il doute, il pose une question de clarification au lieu de deviner; yt-dlp repose sur les rouages internes de YouTube, donc quand YouTube change quelque chose, les téléchargements peuvent casser jusqu'à ce qu'un build nouveau corrige le problème (l'image Docker prend les builds nightly, une installation depuis les sources reçoit la version stable de pip); il vous faut vos propres clés API pour la passerelle LLM (Last.fm aussi, si vous voulez la couche de métadonnées); et le rythme des correctifs est celui d'une seule personne.

## Licence

MIT, voir [LICENSE](LICENSE).
