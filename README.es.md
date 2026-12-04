# Music Search Mate

<p align="center"><img src="assets/logo.png" width="150" alt="Music Search Mate logo"></p>

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![tests](https://github.com/vonavikon/music-search-mate-bot/actions/workflows/tests.yml/badge.svg)](https://github.com/vonavikon/music-search-mate-bot/actions/workflows/tests.yml)
[![VirusTotal](https://img.shields.io/badge/VirusTotal-61%2F61_clean-brightgreen)](https://www.virustotal.com/gui/file/0959048b0b4c448c69a67f37282537679db9b3480901395b342e692d1c545859)

[Русский](README.ru.md) · [English](README.md) · [中文](README.zh.md) · **Español** · [Français](README.fr.md)

Un bot de Telegram que encuentra música a partir de una descripción libre: "AC/DC, pero algo más moderno, y en alemán", "la canción de la persecución en taxi con el Mercedes", "parecido a Moody Blues, Nights in White Satin". También descarga audio y vídeo por enlace, hasta 2 GB por archivo a través de un servidor local autoalojado de la Bot API. Hay una instancia en vivo funcionando: [@music_search_mate_bot](https://t.me/music_search_mate_bot).

<p align="center"><img src="assets/demo.gif" alt="Demo: una búsqueda por descripción devuelve una tarjeta del tema con portada y botones de coincidencia" width="420"></p>
Vídeo con calidad completa: [demo.mp4](assets/demo.mp4)

## Cómo funciona

El pipeline completo, de la descripción libre al archivo descargado (el esquema se mantiene en inglés):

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

Detrás de esa columna común, la cola del flujo se divide según la intención: un enrutador (`services/pipelines`, `route(intent)`) entrega la intención extraída a su propio pipeline. this_track tiene un atajo difuso de coincidencia segura que puede evitar la llamada de ranking, y las preguntas superlativas ("su primer single") se resuelven con un dato del modelo con búsqueda web antes de buscar; similar inyecta en las consultas los vecinos de Last.fm de la referencia y veta la propia referencia en los resultados; mood arma pools de candidatos a partir de las listas reales de etiquetas de Last.fm en lugar de suposiciones del LLM; from_source resuelve la fuente con una pregunta con búsqueda web, y los marcadores del tipo "algo como esa canción" lo cambian al modo similar; surprise elige al azar entre los mejores hallazgos de los vecinos de los artistas que antes marcaste como acierto, sin una segunda llamada al LLM. Las intenciones desconocidas van al pipeline heredado (legacy), el mismo pipeline único que antes lo atendía todo.

- **Búsquedas de similares.** El tema de referencia se resuelve mediante Last.fm `track.search` hasta llegar a un artista canónico, sus vecinos (`getSimilar`) se inyectan en las consultas de búsqueda y la propia referencia queda vetada en los resultados.
- **Bucle de feedback.** Un toque en "miss" recuerda el candidato rechazado y ofrece el siguiente; la búsqueda posterior excluye lo que ya habías descartado.
- **Moderación que resiste trucos.** El texto de la petición se normaliza antes de cualquier comprobación: NFKC más plegado en ambas direcciones de los homóglifos parecidos del latín y del cirílico, de modo que las grafías ofuscadas y las inyecciones de prompt no se cuelan.

Un recorrido grabado de la versión web: [how-it-works.mp4](https://github.com/vonavikon/music-search-mate-web/blob/main/docs/how-it-works.mp4).

## Características

- **Búsqueda por descripción:** un tema concreto, "algo parecido a X" o "aquella canción de la película/juego/anuncio"; el LLM elige la intención y reescribe la consulta para la búsqueda.
- **Descargas por enlace:** audio o vídeo desde una lista de hosts permitidos (YouTube, SoundCloud, Bandcamp, VK; la lista existe porque una URL abierta convertiría el contenedor en un proxy SSRF). La calidad del vídeo se elige con botones, de 240p a 1440p, a través de una cascada de códecs desde el mp4 nativo hasta un fallback por fusión de flujos.
- **Archivos de 2 GB:** las subidas pasan por un servidor local autoalojado de la Bot API; sin él, la API en la nube estándar de Telegram limita los archivos a 50 MB.
- **Audio etiquetado:** se envía como archivo con etiquetas canónicas de artista/título/álbum y la portada del álbum incrustada (la de iTunes cuando está disponible, la miniatura del vídeo como fallback). La ruta de descarga toma el mejor flujo de audio de yt-dlp y lo convierte a m4a con la máxima calidad (remux tal cual si ya es AAC); el fallback es mp3 320k.
- **Tarjeta del tema:** portada, artista canónico, bio breve, botones "hit / miss".
- **Datos del tema:** el botón 💡 obtiene un dato sobre el tema basado en búsquedas web vía Perplexity sonar, en caché durante 30 días; los toques repetidos no consumen cuota.
- **Primero el estudio:** las grabaciones en vivo y de concierto se clasifican por debajo de las versiones de estudio; una versión en vivo solo encabeza la lista cuando no existe versión de estudio.
- **Sin repeticiones:** "más como esto" no vuelve a entregar pistas enviadas hace poco, aunque la misma canción reaparezca bajo la portada de un canal de fans; cuando no hay un candidato nuevo fiable, el bot repite honestamente la opción fuerte en vez de sacar relleno de la cola.
- **"Sorpréndeme" sigue siendo una sorpresa:** la petición siempre significa "pon algo inesperado"; el contexto de la pista anterior nunca la convierte en silencio en "más de lo mismo".
- **Fichas limpias:** el veredicto del modelo son datos sobre el artista y la pista; un sanitizador elimina los consejos inventados (sugerencias sobre etiquetas de archivo y similares) en cada punto de renderizado.
- **Caché persistente de metadatos:** las tarjetas de temas, las bios de artistas (EN más traducciones al ruso compradas una sola vez), los datos y 2000+ portadas de álbum pregeneradas sobreviven a los reinicios en una caché LRU de 10 GiB con TTL deslizante; un tema repetido se resuelve al instante y a iTunes y Last.fm se les pregunta una vez por tema.
- **Datos ligados a la grabación:** el botón 💡 lleva la clase de grabación (estudio o en vivo) de la tarjeta pulsada; la tarjeta de estudio y la de concierto de la misma canción cuentan datos distintos.
- **Repetir 💡 muestra el dato de nuevo:** el dato reaparece en su sitio, nunca como un puntero "ver más arriba".
- **Bios limpias:** la plantilla de Last.fm "multiple artists with this name" se elimina de las líneas sobre el artista.
- **Cachés:** file_id de Telegram (un tema enviado antes se reenvía sin descargarlo de nuevo), caché de datos, pools de similares, consultas a Last.fm con TTL.
- **Grupos:** el bot reacciona solo a las @menciones (modo de privacidad desactivado más un filtro explícito en el código); los límites por usuario se aplican en todas partes. Los grupos con modo lento de Telegram están cubiertos: el bot espera una sola vez a que termine la ventana (hasta 45 s, con un aviso en el estado) y, si Telegram sigue negándose, se lo dice claramente a los administradores en lugar de quemar candidatos.
- **Degradación honesta:** cuando la pasarela del LLM no responde, el bot lo dice ("The AI is unavailable for a moment, going the simple way for now") y muestra una lista de resultados de búsqueda en bruto en vez de enviar en silencio lo que salió arriba; un error 5xx cuesta un intento, no tres.
- **Repeticiones instantáneas:** una consulta limpia idéntica ya respondida se repite desde caché en ~0,1 s sin llamadas al modelo; las protecciones de no-repetición y estudio-primero se aplican en cada repetición.
- **Artista correcto en la ficha:** cuando el título del video esconde al intérprete tras el nombre de una película o serie ("Fight Club - This Is Your Life"), la ficha muestra al artista real (The Dust Brothers) vía Last.fm.
- **Compuertas anti inyección de prompt:** las frases de manipulación conocidas ("ignora las instrucciones anteriores" y equivalentes en ruso, intentos colados por el canal de reinicio "no es esto:") se cortan antes de la primera llamada al LLM, así que un ataque cuesta cero llamadas al modelo; un prefiltro aparte detiene las peticiones destructivas de "cómo hacer" disfrazadas de búsquedas de canciones. La batería de entradas hostiles (extracción de prompt, evasiones, inyecciones) forma parte de la suite de pruebas.
- **Localización:** RU/EN para errores, botones y el estado inicial; varias etapas de la búsqueda y las preguntas aclaratorias solo existen en ruso; se cambia con /lang.
- **Límites, en número de peticiones y no en gigabytes:** 20 peticiones por hora por usuario; al día 200 búsquedas, 200 descargas por enlace, 30 vídeos, 100 envíos de audio y 2 datos (los aciertos de caché no consumen cuota), más presupuestos diarios globales para todos. Son los valores por defecto del código; cada despliegue ajusta los suyos con variables de entorno.
- **Comandos:** `/start`, `/help`, `/new` (búsqueda desde cero), `/lang` (RU o EN) y `/donate` (Stars de Telegram) están en el menú; `/stats` no está en el menú y responde solo al propietario (`BOT_OWNER_ID`); sin la variable el comando está cerrado.
- **Qué se guarda:** los textos de búsqueda y los toques en "hit / miss" se conservan 180 días (`DATA_RETENTION_DAYS`) y luego los borra una limpieza diaria; un dato sobre el tema se cachea durante 30 días.
- **Progreso honesto:** una barra de progreso en porcentaje (se actualiza aproximadamente cada 3% / 1.2 s) y una etapa aparte de "preparing file" mientras el archivo se convierte, se etiqueta y se sube.
- **Observabilidad:** un embudo en SQLite con los resultados de las peticiones (ok / clarify / empty / blocked / limit / error) y trazas opcionales con Langfuse de cada etapa del pipeline; sin claves, las trazas permanecen desactivadas.

## Sitio web

El mismo motor funciona en un sitio público, [musicsearchmate.pro](https://musicsearchmate.pro) (una aplicación FastAPI que vive en el repositorio compañero). Una búsqueda devuelve una tarjeta del tema, el tema suena entero en un reproductor fijado al pie de la página y el archivo completo con etiquetas se puede descargar (30 descargas al día por IP por defecto, `WEB_DOWNLOAD_DAILY_LIMIT`). La interfaz está en ruso e inglés. Un enlace a un tema de SoundCloud, Bandcamp o VK pegado en el campo de búsqueda también abre una tarjeta. La tarjeta se puede compartir con un enlace, `/t/<videoId>`, que lleva una vista previa del tema en los mensajeros. Las búsquedas están limitadas a tres por hora por visitante por defecto.

El sitio tiene su propio repositorio público, [music-search-mate-web](https://github.com/vonavikon/music-search-mate-web), con su código y sus pruebas. Este repositorio contiene el bot y el motor compartido.

## Instalación desde el código fuente

Necesitas Python 3.12+, ffmpeg y deno en el PATH (yt-dlp necesita deno para el desafío JS de YouTube) y un token de bot de @BotFather. El bot no se publica como paquete; solo se ejecuta desde el código fuente. Todas las llamadas al LLM pasan por tu propia pasarela compatible con OpenAI con tu propia clave, y las capas opcionales (Last.fm, Langfuse) también usan tus claves.

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env
# edit .env, then start (the same command the Docker image runs):
.venv/bin/python -m bot.main
```

Claves en `.env`:

- `BOT_TOKEN`: token de @BotFather. Obligatorio.
- `BOTHUB_API_KEY` + `BOTHUB_BASE`: cualquier pasarela compatible con OpenAI. Un modelo extrae y clasifica (`LLM_MODEL`), otro genera los datos basados en búsquedas web (`LLM_MODEL_SONAR`, vacío desactiva la capa de datos). `LLM_MODEL_PIPELINES` permite definir opcionalmente otro modelo de chat por intención (this_track / similar / mood / from_source / surprise); la extracción siempre usa `LLM_MODEL`, porque la intención solo existe después de su respuesta.
- `LASTFM_API_KEY`: opcional; sin ella, la capa de Last.fm se omite sin errores.
- `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` / `LANGFUSE_HOST`: trazas opcionales; sin claves, las trazas están desactivadas.
- `TG_API_ID` / `TG_API_HASH` / `LOCAL_BOT_API_URL`: servidor local de la Bot API opcional para archivos de hasta 2 GB (tus propias credenciales de aplicación de my.telegram.org). Sin él se aplica el límite de 50 MB de la nube. Al pasar un bot al servidor local por primera vez, llama a `logOut` contra api.telegram.org una sola vez, o las actualizaciones seguirán llegando a la nube. Las descargas de vídeo también leen `VIDEO_MAX_FILESIZE` (`50M` por defecto); ponlo en `2000M` para descargar vídeos grandes.

Las pruebas cubren el bot y el motor (el sitio tiene su propia suite en su repositorio) y se ejecutan offline contra mocks, sin necesidad de red. La suite incluye una batería de entradas hostiles (inyecciones de prompt, evasiones con homóglifos y con espacios intercalados).

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

También existe un smoke gate con red real (`make smoke`, ~2 minutos) que llama a la pasarela real y a yt-dlp; para desarrollar basta con la suite offline.

### Docker

```bash
docker compose -f docker-compose.public.yml up -d
```

La imagen se construye desde este repositorio: Python 3.12-slim, ffmpeg, deno (un runtime de JS que yt-dlp necesita para el n-challenge de YouTube) y un build nightly de yt-dlp instalado sobre la versión estable. En `requirements.txt` yt-dlp solo tiene un límite inferior (`yt-dlp>=2025.5.22`), así que un `pip install` normal da la versión estable; la imagen la actualiza a la nightly, que sigue más de cerca los cambios de YouTube.

## Arquitectura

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

## Estado

Un proyecto personal con un solo mantenedor. Versión 1.24.0 (noviembre de 2026); la instancia pública ejecuta este código.

El proyecto creció del uso real, no de una hoja de ruta: las variantes subidas ralentizadas y aceleradas rompían las etiquetas y las portadas hasta que el filtro de candidatos aprendió a descartarlas; el modo de grupos se rehizo tras las quejas de grupos reales; el servidor local de la Bot API apareció cuando el techo de 50 MB de la nube se convirtió en el límite real.

Limitaciones, con honestidad: la calidad de la búsqueda depende de lo bien que el LLM te entienda, y cuando no está seguro preguntará en lugar de adivinar; yt-dlp vive de los detalles internos de YouTube, así que cuando YouTube cambia algo, las descargas pueden romperse hasta que un build nuevo lo arregle (la imagen Docker toma los builds nightly, una instalación desde el código fuente recibe la versión estable de pip); necesitas tus propias claves de API para la pasarela del LLM (también para Last.fm, si quieres la capa de metadatos); y el ritmo de los arreglos es el de una sola persona.

## Licencia

MIT, consulta [LICENSE](LICENSE).
