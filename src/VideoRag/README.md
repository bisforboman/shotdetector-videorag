# VideoRag: a video reader for Microsoft.Extensions.DataIngestion

A sample, not a package ([the scoping note](https://github.com/bisforboman/shotdetector/blob/main/docs/ideas/dataingestion-video-reader.md)). It turns a video
into searchable chunks with [Microsoft.Extensions.DataIngestion](https://learn.microsoft.com/dotnet/ai/conceptual/data-ingestion)
(MEDI) and answers a question with the shot it found and that shot's times.

```
video ──VideoDocumentReader──► one section per shot ──ImageAlternativeTextEnricher──► captioned stills
      ──SceneGrouper (--scenes)──► alike neighbours as one section
      ──SectionChunker (or SentenceChunker, --sentences)──► a chunk per shot (or scene), its "## start – end" header as context ──VectorStoreWriter──► in-memory store
```

- **`VideoDocumentReader`** (an `IngestionDocumentReader`) detects the shots with `ShotDetection.DetectAsync` and makes
  one `IngestionDocumentSection` per shot: a header `## 00:00:02.000 – 00:00:04.000`, a paragraph naming the shot, and
  the shot's middle frame as a JPEG (at most 640 px wide, quality 85) with no alternative text yet. The stills are
  decoded and encoded in managed code by [ManagedCodecs.Thumbnails](https://github.com/bisforboman/ManagedCodecs)
  (`VideoThumbnail`, `Thumbnail.ToJpeg`): MP4 and AVI with H.264 or MJPEG, no FFmpeg; any other file (MKV, WebM,
  HEVC, MPEG-4 Part 2, ...) gets sections without stills. Each still decodes from the keyframe before it (about 0.24 s
  on Sintel's 480p trailer, whose keyframes are up to 10 s apart), so the stills run in parallel, one per processor
  (`StillThreads`): the trailer's reading went from 3.4 to 2.0 s on 4 cores. A shot longer than 8 s (`StillInterval`, `--still-every`) gets a still in
  the middle of each 8 s or shorter stretch instead, since a fade or a dissolve the detector doesn't cut at leaves one
  long "shot" over several scenes (Sintel's trailer: two of 14 and 24 s). `--detector` picks ShotDetector's detectors,
  comma-separated to run several (`content,threshold` also cuts at fades to black: 20 shots there instead of 10). Each
  element's metadata has the shot's number and its start and end in seconds. A `Stream` that isn't a file's is copied to a temporary file first, since the stills seek.
- **Black and still pictures** (`Qc`, on by default; `--no-qc`): ShotDetector's blackdetect and freezedetect run on the
  detection pass (ffmpeg's defaults, spans of 2 s or more). A shot at least 90% black gets a paragraph `Black screen.`
  and no stills, so no vision-model call; a still picture in a shot (a title card, a frozen frame; at least 1 s of the
  shot) gets `Still picture from A to B.` and one still, however many intervals it covers. About 0.4 s more on
  Sintel's 52 s trailer, whose end title is such a still. freezedetect needs FFmpeg 8: in-process (`--ffmpeg-libs`) or
  an ffmpeg 8 executable; an older ffmpeg reports no still pictures (black still works).
- **Transcripts**: with an `ITranscriber` (`WhisperTranscriber`: whisper.cpp through Whisper.net, a ggml model file)
  each shot also gets a paragraph `Said: …` of the speech in it; a segment goes to the shot it overlaps most. Sound
  annotations (`[MUSIC PLAYING]`, `(laughs)`, ♪) are removed from any transcriber's text, so a shot with only music
  says nothing and shots don't look alike for it; `--keep-sound-tags` keeps them. The
  soundtrack is decoded in managed code by [ManagedCodecs](https://github.com/bisforboman/ManagedCodecs) (AAC LC and
  HE-AAC in MP4 or ADTS), downmixed and resampled to Whisper's 16 kHz mono (`Soundtrack`, a windowed-sinc resampler).
  No FFmpeg is involved; other containers (MKV, WebM, AVI's audio) and codecs (Opus, MP3) get no transcript.
- **Why the header**: MEDI's chunkers don't carry element metadata into the chunks, but `SectionChunker` makes a
  section's first header the context of every chunk in it, and `VectorStoreWriter` stores that context. So each stored
  record says where in the video it is, with no custom chunker.
- **`ImageAlternativeTextEnricher`** (MEDI's own) captions every still with a vision model; the chunker then embeds the
  caption with the transcript. That's the visual and spoken search. It asks for up to 20 stills' captions as one JSON list,
  and when the model returns another number of them it logs that and leaves the whole batch without.
- **`CaptionRetry`** runs after it and asks for each still left without a caption on its own, in plain text. That's what
  small local models need: on Sintel's trailer Qwen2.5-VL 3B returned 10 captions for 14 stills. The console says how many
  were asked for again, and warns when stills have no caption even then (`VideoIndex.Captions` has the counts).
- **`SceneGrouper`** (an `IngestionDocumentProcessor`, opt-in with `--scenes`) runs after the enricher: it embeds each
  shot's captions and transcript and merges a shot into the scene before it when its cosine similarity to the previous
  shot is at least `Threshold` (0.6, `--scene-threshold`; it depends on the embedding model), until the scene reaches
  `MaxDuration` (60 s, `--scene-max`). A shot with neither caption nor transcript stays on its own. A scene is one
  flat section with one header: `## start – end` (the chunk's context), then each shot after a paragraph
  `Shot n: start – end.`. `SectionChunker` makes a chunk per nested section, and `SentenceChunker` starts one at every
  header.
- **`SentenceChunker`** (StanzaSharp.DataIngestion, opt-in with `--sentences <dir>`) chunks in place of `SectionChunker`
  with the same header context, but cuts a shot or scene too long for one chunk between sentences (Stanza's tokenizer
  and sentence splitter, managed code), never inside one. It starts a chunk at every header, which is why a scene holds
  one header and marks its shots with paragraphs.
- **`EntityEnricher`** (StanzaSharp.DataIngestion, opt-in with `--entities <dir>`) tags each chunk with the named
  entities in its captions and transcript (Stanza's `default_fast` ner), kept to people, organizations, places, groups,
  events, works and products (`VideoIndex.EntityTypes`; no dates or numbers, which timecodes would flood). They are
  stored with the chunk and printed with every hit, and `--entity NAME` searches only the chunks naming NAME.
- **`VideoIndex`** puts the pipeline together on Semantic Kernel's in-memory vector store and searches it.

## Run it

```
dotnet run --project src/VideoRag -- --ffmpeg-libs <dir> --whisper-model ggml-base.en.bin --ask "where are the colour bars?" video.mp4
```

Without `--ask` it asks for questions on the console. Each answer lists the nearest chunks with their score, the shot's
times and its text.

- **FFmpeg**: `--ffmpeg-libs` (or `SHOTDETECTOR_FFMPEG_LIBS`) names a folder with FFmpeg 8's shared libraries: an
  FFmpeg 8 "shared" build, or the ones in the [FrameReader.Native](https://github.com/bisforboman/shotdetector/blob/main/src/FrameReader.Native/README.md) packages
  (LGPL-2.1-or-later; the sample doesn't reference them). With them detection decodes in-process; without them it runs
  through the `ffmpeg` executable on PATH. The stills and the transcripts don't need FFmpeg at all.
- **Whisper**: `--whisper-model` (or `VIDEORAG_WHISPER_MODEL`) names a ggml model file, e.g. `ggml-base.en.bin` from
  [whisper.cpp's models](https://huggingface.co/ggerganov/whisper.cpp). Nothing is downloaded; without one, no
  transcripts. The language is detected.
- **Sentences**: `--sentences` names a language folder of Stanza's models with its tokenizer:
  `dotnet tool install -g StanzaSharp.Tool`, then `stanzasharp download models/stanza/en --processors tokenize` (about
  1.2 MB). **Entities**: `--entities` names one with `default_fast`'s ner too: after that,
  `stanzasharp download models/stanza/en --package default_fast --processors tokenize,ner` (about 135 MB in all; one
  folder can serve both). `--stanza-lang` for another language (default `en`).
- **Models**: any OpenAI-compatible endpoint, through Microsoft.Extensions.AI.OpenAI.

  | Variable | Default | |
  |---|---|---|
  | `OPENAI_API_KEY` | (needed for OpenAI) | Any value for a local server. |
  | `OPENAI_BASE_URL` | OpenAI | e.g. `http://localhost:11434/v1` for Ollama. |
  | `VIDEORAG_CHAT_MODEL` | `gpt-4o-mini` | A vision model: it captions the stills. |
  | `VIDEORAG_EMBEDDING_MODEL` | `text-embedding-3-small` | |
  | `VIDEORAG_DIMENSIONS` | `1536` | The embedding model's vector size. |

## Caveats

- MEDI is preview; the sample pins `11.1.0-preview.1.26607.12` (Directory.Packages.props) and may need changes on the
  next one.
- A shot is the unit unless `--scenes`: a long shot is one chunk (the chunker splits it only past its token limit).
  Scenes compare neighbours only, so a slow drift (A like B, B like C) can chain into one scene; the cap bounds it.
- A Whisper segment is a sentence or so; one that spans a cut lands in one shot, the one it overlaps most.
- AOT and trimming are untested here.

The test, tests/VideoRag.Tests, runs the reader and the whole pipeline offline on a 3-shot clip with a 440 Hz AAC
soundtrack, with a stub chat client, a scripted transcriber and a bag-of-words embedding generator; no Whisper model.
The sentence chunker's and entity tests need Stanza's tokenizer and default_fast ner: `STANZASHARP_MODELS` names their
folder (CI downloads them); without it they have nothing to run on and pass.
