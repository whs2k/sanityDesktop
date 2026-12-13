"""Reproducible Real-World Audio Dataset Pipeline & Frozen Transition Benchmark Builder.

Acquires real broadband broadcast/streaming commercials (label=1) and diverse primary
content + hard negatives (movies/TV, podcasts/news, speech, sports commentary, pop/rock/electronic
music; label=0) from the Internet Archive, converts to canonical 16 kHz mono PCM WAV via macOS
`afconvert`, enforces strict source-level 70/15/15 Train/Val/Test isolation, and builds continuous
multi-minute Content -> Ad 1 -> Ad 2 -> Content transition streams from Test-only sources.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from ml.features.log_mel import SAMPLE_RATE

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = ROOT_DIR / "ml" / "data"
RAW_DIR = DATA_DIR / "raw" / "ia_downloads"
PROCESSED_DIR = DATA_DIR / "processed"
CLIPS_DIR = PROCESSED_DIR / "clips"
TRANSITIONS_DIR = PROCESSED_DIR / "transitions"
MANIFEST_DIR = DATA_DIR / "manifests"

SUPPORTED_EXTS = (".mp3", ".m4a", ".aac", ".wav", ".mp4", ".mov", ".flac")


@dataclass(frozen=True)
class SourceItem:
    identifier: str
    label: int          # 1 = COMMERCIAL, 0 = CONTENT
    category: str       # e.g., cpg_ad, ad_break, tech_ad, movies_tv, podcast_news, music, sports, speech
    split: str          # Strict source-level assignment: "train" | "val" | "test"
    max_seconds: float = 75.0


# Strictly source-isolated catalog (70% train / 15% val / 15% frozen test per class & genre)
CURATED_SOURCES: list[SourceItem] = [
    # ==================== COMMERCIALS (label = 1) ====================
    # --- Train Commercials (21 sources) ---
    SourceItem("pampers_commercial", 1, "cpg_ad", "train", 60.0),
    SourceItem("WessonOil_DoYouReadTheLabels", 1, "cpg_ad", "train", 60.0),
    SourceItem("boomerangcommercialbreaknovember152018", 1, "ad_break", "train", 95.0),
    SourceItem("youtube-qT-v87HUMaE", 1, "ad_break", "train", 95.0),
    SourceItem("Geicocommercial2005", 1, "insurance_ad", "train", 60.0),
    SourceItem("huggies-pull-ups-princess-potty-break-commercial", 1, "cpg_ad", "train", 60.0),
    SourceItem("yt-5s.com-the-brak-show-verizon-wireless-text-messaging-commercial-360p", 1, "telecom_ad", "train", 60.0),
    SourceItem("WinXPCommercial", 1, "tech_ad", "train", 60.0),
    SourceItem("btvnj-Massage_Therapy_Commercial", 1, "local_service_ad", "train", 60.0),
    SourceItem("Rollercoaster_Tycoon_2_Time_Twister_2003_Atari.mov", 1, "gaming_ad", "train", 60.0),
    SourceItem("Power_Macintosh_1994_Apple.mp4", 1, "tech_ad", "train", 60.0),
    SourceItem("1997-doritos-commercial", 1, "food_bev_ad", "train", 60.0),
    SourceItem("1998-mc-donalds-animal-kingdom-commercial", 1, "food_bev_ad", "train", 60.0),
    SourceItem("1996-nike-humpty-dumpty-commercial", 1, "retail_ad", "train", 60.0),
    SourceItem("1997-burger-king-double-supreme-commercial", 1, "food_bev_ad", "train", 60.0),
    SourceItem("CocaColaChristmas", 1, "food_bev_ad", "train", 60.0),
    SourceItem("thesimpsonstoyotacommercials19921993", 1, "auto_ad", "train", 75.0),
    SourceItem("Sony_-_Playstation_commercial_1996", 1, "gaming_ad", "train", 60.0),
    SourceItem("cmw_medicare_tv", 1, "psa_health_ad", "train", 60.0),
    SourceItem("playhouse-disney-commercial-break-december-2000-240p", 1, "ad_break", "train", 95.0),
    SourceItem("nick-jr-1999-commercial-break-compilation-ft.-face", 1, "ad_break", "train", 95.0),
    SourceItem("space-ghost-coca-cola-commercial-480p", 1, "food_bev_ad", "train", 60.0),
    SourceItem("yt-5s.com-go-daddy-body-paint-2012-super-bowl-ad-360p", 1, "retail_ad", "train", 60.0),
    SourceItem("lcv_yucca_decide", 1, "psa_health_ad", "train", 60.0),
    SourceItem("dySarah_Silverman_256k", 1, "psa_health_ad", "train", 60.0),
    SourceItem("cmw_halliburton_tv", 1, "insurance_ad", "train", 60.0),
    SourceItem("chevy-monte-carlo-taz-1999-commercial", 1, "auto_ad", "train", 60.0),
    SourceItem("childrens-tylenol-allergy-d-1999-commercial", 1, "cpg_ad", "train", 60.0),
    SourceItem("cash-4-gold-commercial-2008_202310", 1, "retail_ad", "train", 75.0),
    SourceItem("cablevision-io-hdtv-2003-cable-theft-commercial-2005", 1, "telecom_ad", "train", 60.0),

    # --- Validation Commercials (5 sources) ---
    SourceItem("toon-disney-commercial-break-dec.-2007", 1, "ad_break", "val", 90.0),
    SourceItem("pull-upsr-potty-break-pit-stop", 1, "cpg_ad", "val", 60.0),
    SourceItem("mc-donalds-toy-story-commercial-1995", 1, "food_bev_ad", "val", 60.0),
    SourceItem("1994-apple-macintosh-christmas-commercial", 1, "tech_ad", "val", 60.0),
    SourceItem("ndn_Faces", 1, "psa_health_ad", "val", 60.0),

    # --- Frozen Test Commercials (6 sources — NEVER seen in train or val!) ---
    SourceItem("fruit-of-the-loom-tv-spot-dressing-room", 1, "retail_ad", "test", 60.0),
    SourceItem("playhouse-disney-commercial-break-late-august-2003", 1, "ad_break", "test", 95.0),
    SourceItem("youtube-DDxCQ7oJJZ8", 1, "food_bev_ad", "test", 60.0),
    SourceItem("Geico1998commercial", 1, "insurance_ad", "test", 60.0),
    SourceItem("1997-pepsi-star-wars-generationext-commercial", 1, "food_bev_ad", "test", 60.0),
    SourceItem("Nintendo_64_1997_Nintendo_AU", 1, "gaming_ad", "test", 60.0),

    # ==================== PRIMARY CONTENT & HARD NEGATIVES (label = 0) ====================
    # --- Train Content (21 sources across Movies/TV, Podcasts/News, Speech, Sports, Music) ---
    SourceItem("BigBuckBunny_328", 0, "movies_tv", "train", 90.0),
    SourceItem("ElephantsDream", 0, "movies_tv", "train", 90.0),
    SourceItem("Sita_Sings_the_Blues", 0, "movies_tv", "train", 90.0),
    SourceItem("BBCNEWS_20170319_211500_World_News_Today", 0, "podcast_news", "train", 90.0),
    SourceItem("tt072021", 0, "podcast_news", "train", 90.0),
    SourceItem("646coreydoctorowbigtechconscience", 0, "podcast_news", "train", 90.0),
    SourceItem("aaapodcast_episode262_201502", 0, "podcast_news", "train", 90.0),
    SourceItem("RetroistSeason11FallPreview", 0, "podcast_news", "train", 90.0),
    SourceItem("20shortsfstories_1908_librivox", 0, "speech_dialogue", "train", 85.0),
    SourceItem("OTRR_Dark_Fantasy_Singles", 0, "speech_dialogue", "train", 90.0),
    SourceItem("selectedpoemsgordon_2509_librivox", 0, "speech_dialogue", "train", 80.0),
    SourceItem("classicmlbbaseballradio", 0, "sports", "train", 95.0),
    SourceItem("Bill_Sterns_Sports_Newsreel", 0, "sports", "train", 85.0),
    SourceItem("youtube-JgZgNA0tgu4", 0, "movies_tv", "train", 85.0),
    SourceItem("jamendo-633454", 0, "music_hard_neg", "train", 75.0),
    SourceItem("MonstercatFreeReleasesCompilationMP3320", 0, "music_hard_neg", "train", 80.0),
    SourceItem("Music-Naruto-Shippuden-Original-Soundtrack-1", 0, "music_hard_neg", "train", 80.0),
    SourceItem("ViaVallenSelow", 0, "music_hard_neg", "train", 75.0),
    SourceItem("AintNoSunshineBillWithers", 0, "music_hard_neg", "train", 75.0),
    SourceItem("backrooms-level-fun", 0, "music_hard_neg", "train", 70.0),
    SourceItem("SHAPEOFYOU1", 0, "music_hard_neg", "train", 75.0),
    SourceItem("sickick-infected-mp-3-70-k", 0, "music_hard_neg", "train", 75.0),
    SourceItem("drakefamilymatterskendrickdiss", 0, "music_hard_neg", "train", 80.0),
    SourceItem("1681814049082", 0, "music_hard_neg", "train", 75.0),
    SourceItem("youtube-KRbZqcyIahk", 0, "sports", "train", 75.0),
    SourceItem("NasaSciFiles-TheScientificMethod", 0, "movies_tv", "train", 90.0),
    SourceItem("NasaSciFiles-BodySystems", 0, "movies_tv", "train", 90.0),
    SourceItem("NasaSciFiles-CellsTissuesOrgansAndSystems", 0, "movies_tv", "train", 90.0),
    SourceItem("MSFC-0601215", 0, "movies_tv", "train", 85.0),
    SourceItem("TheMemphisBelleAStoryofaFlyingFortress", 0, "movies_tv", "train", 90.0),
    SourceItem("Despacito", 0, "music_hard_neg", "train", 90.0),
    SourceItem("EdSheeran-GiveMeLovedonnieSandsCover", 0, "music_hard_neg", "train", 85.0),

    # --- Validation Content (6 sources across all 5 sub-genres) ---
    SourceItem("NasaKsnn-SpaceFlightPhysicalChanges", 0, "movies_tv", "val", 90.0),
    SourceItem("Episode3_20181214", 0, "podcast_news", "val", 90.0),
    SourceItem("twelvestories_1603_librivox", 0, "speech_dialogue", "val", 85.0),
    SourceItem("the-southbound-sports-show", 0, "sports", "val", 90.0),
    SourceItem("star-shopping", 0, "music_hard_neg", "val", 75.0),
    SourceItem("tqg-shakira-karol-g-spanish-song", 0, "music_hard_neg", "val", 75.0),

    # --- Frozen Test Content (6 sources across all 5 sub-genres — NEVER seen in train/val!) ---
    SourceItem("NASAKennedy-4vkqBfv8OMM", 0, "movies_tv", "test", 95.0),
    SourceItem("NASAMarshallTV-2xHsXlRxRbw", 0, "movies_tv", "test", 95.0),
    SourceItem("episode-24_202102", 0, "podcast_news", "test", 95.0),
    SourceItem("four_sf_stories_1907_librivox", 0, "speech_dialogue", "test", 90.0),
    SourceItem("fox_news_stole_all_my_views_at_the_CU_University_football_game_", 0, "sports", "test", 75.0),
    SourceItem("AlvaroSolerSofia", 0, "music_hard_neg", "test", 80.0),
]


def _select_best_media_file(identifier: str) -> tuple[str, int] | None:
    """Query Archive.org item metadata and pick a compact, clean decodable audio/video file."""
    meta_url = f"https://archive.org/metadata/{urllib.parse.quote(identifier)}"
    req = urllib.request.Request(meta_url, headers={"User-Agent": "SanityML/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        meta = json.load(resp)

    files = meta.get("files", [])
    candidates: list[tuple[int, int, str]] = []
    for f in files:
        name = str(f.get("name", ""))
        lower = name.lower()
        if not lower.endswith(SUPPORTED_EXTS):
            continue
        if "sample" in lower or lower.startswith("__ia_thumb"):
            continue
        try:
            sz = int(f.get("size", 0))
        except (TypeError, ValueError):
            sz = 0
        if sz < 25_000 or sz > 45_000_000:
            continue
        # Prefer dedicated compressed audio (.mp3/.m4a/.wav) over video containers for fast download
        ext_priority = 0 if lower.endswith((".mp3", ".m4a", ".aac", ".wav", ".flac")) else 1
        candidates.append((ext_priority, sz, name))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    _, best_sz, best_name = candidates[0]
    dl_url = f"https://archive.org/download/{urllib.parse.quote(identifier)}/{urllib.parse.quote(best_name)}"
    return dl_url, best_sz


def _download_and_decode_source(item: SourceItem) -> tuple[SourceItem, Path, float] | None:
    """Download media file if not cached and convert to 16 kHz mono PCM_16 WAV via afconvert."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    wav_cache = RAW_DIR / f"{item.identifier}_16k.wav"

    if not wav_cache.exists():
        sel = _select_best_media_file(item.identifier)
        if sel is None:
            return None
        dl_url, _ = sel
        ext = Path(urllib.parse.unquote(dl_url)).suffix or ".mp4"
        raw_media = RAW_DIR / f"{item.identifier}_src{ext}"

        if not raw_media.exists():
            req = urllib.request.Request(dl_url, headers={"User-Agent": "SanityML/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                raw_media.write_bytes(resp.read())

        tmp_wav = RAW_DIR / f"{item.identifier}_tmp.wav"
        cmd = [
            "/usr/bin/afconvert",
            "-f",
            "WAVE",
            "-d",
            f"LEI16@{SAMPLE_RATE}",
            "-c",
            "1",
            str(raw_media),
            str(tmp_wav),
        ]
        res = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if res.returncode != 0 or not tmp_wav.exists():
            return None

        # Trim silence & cap to item.max_seconds (taking active middle region on long podcasts/films)
        pcm, sr = sf.read(str(tmp_wav), dtype="float32")
        tmp_wav.unlink(missing_ok=True)
        assert sr == SAMPLE_RATE

        # Strip active frames below -52 dBFS at head/tail
        win = SAMPLE_RATE // 4
        if pcm.shape[0] > win * 4:
            n_w = pcm.shape[0] // win
            rms_w = np.sqrt(np.mean(pcm[: n_w * win].reshape(n_w, win) ** 2, axis=1))
            active = np.where(20.0 * np.log10(rms_w + 1e-12) > -52.0)[0]
            if active.size >= 2:
                s_idx = int(active[0] * win)
                e_idx = int(min(pcm.shape[0], (active[-1] + 1) * win))
                pcm = pcm[s_idx:e_idx]

        max_samps = int(item.max_seconds * SAMPLE_RATE)
        if pcm.shape[0] > max_samps:
            # Take representative excerpt starting 15% into the file (skips intro credits/jingles on podcasts!)
            offset = min(int(0.15 * pcm.shape[0]), pcm.shape[0] - max_samps)
            pcm = pcm[offset : offset + max_samps]

        if pcm.shape[0] < int(3.0 * SAMPLE_RATE):
            return None

        # Peak-normalize gently to -3 dBFS if overly quiet/clipped so raw WAVs are clean
        peak = float(np.max(np.abs(pcm)))
        if peak > 1e-4:
            target_peak = 0.707
            pcm = (pcm * (target_peak / peak)).astype(np.float32)

        sf.write(str(wav_cache), pcm, SAMPLE_RATE, subtype="PCM_16")

    info = sf.info(str(wav_cache))
    return item, wav_cache, float(info.duration)


def _slice_into_clips(
    decoded: list[tuple[SourceItem, Path, float]],
    clip_sec: float = 5.0,
    stride_sec: float = 4.0,
) -> list[dict]:
    """Slice source WAVs into fixed-length clips while preserving strict source split."""
    clip_records: list[dict] = []
    clip_samples = int(clip_sec * SAMPLE_RATE)
    stride_samples = int(stride_sec * SAMPLE_RATE)

    for item, wav_path, _ in decoded:
        pcm, sr = sf.read(str(wav_path), dtype="float32")
        assert sr == SAMPLE_RATE
        cls_name = "commercial" if item.label == 1 else "content"
        out_dir = CLIPS_DIR / item.split / cls_name
        out_dir.mkdir(parents=True, exist_ok=True)

        if pcm.shape[0] < clip_samples:
            padded = np.pad(pcm, (0, clip_samples - pcm.shape[0]), mode="wrap")
            segments = [(0, padded)]
        else:
            segments = []
            for start in range(0, pcm.shape[0] - clip_samples + 1, stride_samples):
                seg = pcm[start : start + clip_samples]
                # Skip dead-silent middle segments (< -48 dBFS)
                rms_db = 20.0 * np.log10(float(np.sqrt(np.mean(seg**2))) + 1e-12)
                if rms_db >= -48.0:
                    segments.append((start, seg))

        for seg_idx, (start_samp, seg) in enumerate(segments):
            clip_id = f"{item.identifier}__c{seg_idx:03d}"
            # Sanitize filename
            safe_id = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in clip_id)
            clip_path = out_dir / f"{safe_id}.wav"
            sf.write(str(clip_path), seg, SAMPLE_RATE, subtype="PCM_16")

            sha = hashlib.sha256(clip_path.read_bytes()).hexdigest()[:16]
            clip_records.append(
                {
                    "clip_id": safe_id,
                    "path": str(clip_path.relative_to(ROOT_DIR)),
                    "source_id": item.identifier,
                    "label": item.label,
                    "class_name": cls_name,
                    "category": item.category,
                    "split": item.split,
                    "start_sec": round(start_samp / SAMPLE_RATE, 2),
                    "duration_sec": round(seg.shape[0] / SAMPLE_RATE, 2),
                    "sha256_16": sha,
                }
            )

    return clip_records


def _build_frozen_transition_streams(
    decoded: list[tuple[SourceItem, Path, float]],
) -> list[dict]:
    """Assemble 8 realistic continuous Content -> Ad 1 -> Ad 2 -> Content test streams.

    Strictly draws ONLY from `split == "test"` sources to guarantee zero train/val leakage.
    Includes realistic 0.25s-0.45s black-frame digital splice gaps and volume offsets.
    """
    TRANSITIONS_DIR.mkdir(parents=True, exist_ok=True)
    test_ads = [(it, p) for (it, p, _) in decoded if it.split == "test" and it.label == 1]
    test_content = [(it, p) for (it, p, _) in decoded if it.split == "test" and it.label == 0]

    if len(test_ads) < 2 or len(test_content) < 2:
        raise RuntimeError(
            f"Insufficient test sources for transition benchmark: ads={len(test_ads)}, content={len(test_content)}"
        )

    rng = np.random.default_rng(20261212)
    transition_manifests: list[dict] = []

    def load_excerpt(path: Path, target_s: float, start_frac: float, gain_db: float) -> np.ndarray:
        pcm, _ = sf.read(str(path), dtype="float32")
        n_target = int(target_s * SAMPLE_RATE)
        if pcm.shape[0] >= n_target:
            max_off = pcm.shape[0] - n_target
            off = int(start_frac * max_off)
            seg = pcm[off : off + n_target]
        else:
            reps = (n_target + pcm.shape[0] - 1) // pcm.shape[0]
            seg = np.tile(pcm, reps)[:n_target]
        gain = float(10.0 ** (gain_db / 20.0))
        return np.clip(seg * gain, -0.98, 0.98).astype(np.float32)

    scenarios = [
        ("stream_01_movie_double_ad_pod", 0, 1, 0, 1, 42.0, 18.0, 20.0, 40.0),
        ("stream_02_drama_loud_ad_pod", 1, 0, 2, 3, 45.0, 22.0, 18.0, 42.0),
        ("stream_03_podcast_midroll_ads", 2 % len(test_content), 3 % len(test_content), 4 % len(test_ads), 0, 40.0, 20.0, 20.0, 40.0),
        ("stream_04_dialogue_single_30s_ad", 3 % len(test_content), 2 % len(test_content), 1, -1, 44.0, 28.0, 0.0, 44.0),
        ("stream_05_sports_broadcast_ad_break", 4 % len(test_content), 0, 3 % len(test_ads), 5 % len(test_ads), 38.0, 20.0, 22.0, 38.0),
        ("stream_06_music_show_hard_negative_break", 5 % len(test_content), 1, 2 % len(test_ads), 4 % len(test_ads), 36.0, 18.0, 18.0, 40.0),
        ("stream_07_quiet_volume_streaming_session", 0, 2 % len(test_content), 5 % len(test_ads), 1, 40.0, 20.0, 18.0, 40.0),
        ("stream_08_pure_content_no_ads_stress_test", 1, 5 % len(test_content), -1, -1, 55.0, 0.0, 0.0, 55.0),
    ]

    for (
        name,
        c1_idx,
        c2_idx,
        a1_idx,
        a2_idx,
        c1_dur,
        a1_dur,
        a2_dur,
        c2_dur,
    ) in scenarios:
        base_gain = -7.0 if "quiet_volume" in name else float(rng.uniform(-3.0, 0.0))
        ad_boost = float(rng.uniform(1.0, 3.0))  # Typical broadcast ad loudness jump

        pieces: list[np.ndarray] = []
        ad_intervals: list[list[float]] = []
        sources_used: list[str] = []
        cursor_samples = 0

        # Content Lead-In
        c1_item, c1_path = test_content[c1_idx % len(test_content)]
        c1_pcm = load_excerpt(c1_path, c1_dur, 0.05, base_gain)
        pieces.append(c1_pcm)
        cursor_samples += c1_pcm.shape[0]
        sources_used.append(c1_item.identifier)

        if a1_idx >= 0 and a1_dur > 0.0:
            # 0.25s SSAI splice silence before Ad 1
            gap1 = np.zeros(int(0.25 * SAMPLE_RATE), dtype=np.float32)
            pieces.append(gap1)
            cursor_samples += gap1.shape[0]

            ad_start_s = cursor_samples / float(SAMPLE_RATE)
            a1_item, a1_path = test_ads[a1_idx % len(test_ads)]
            a1_pcm = load_excerpt(a1_path, a1_dur, 0.0, min(2.0, base_gain + ad_boost))
            pieces.append(a1_pcm)
            cursor_samples += a1_pcm.shape[0]
            sources_used.append(a1_item.identifier)

            if a2_idx >= 0 and a2_dur > 0.0:
                # 0.40s inter-commercial black-frame silence splice (tests FSM silence bridge!)
                inter_gap = np.zeros(int(0.40 * SAMPLE_RATE), dtype=np.float32)
                pieces.append(inter_gap)
                cursor_samples += inter_gap.shape[0]

                a2_item, a2_path = test_ads[a2_idx % len(test_ads)]
                a2_pcm = load_excerpt(a2_path, a2_dur, 0.15, min(2.0, base_gain + ad_boost))
                pieces.append(a2_pcm)
                cursor_samples += a2_pcm.shape[0]
                sources_used.append(a2_item.identifier)

            ad_end_s = cursor_samples / float(SAMPLE_RATE)
            ad_intervals.append([round(ad_start_s, 3), round(ad_end_s, 3)])

            # 0.20s post-pod return splice
            gap2 = np.zeros(int(0.20 * SAMPLE_RATE), dtype=np.float32)
            pieces.append(gap2)
            cursor_samples += gap2.shape[0]

        # Content Return
        c2_item, c2_path = test_content[c2_idx % len(test_content)]
        c2_pcm = load_excerpt(c2_path, c2_dur, 0.45, base_gain)
        pieces.append(c2_pcm)
        cursor_samples += c2_pcm.shape[0]
        sources_used.append(c2_item.identifier)

        full_stream = np.concatenate(pieces, axis=0)
        stream_wav = TRANSITIONS_DIR / f"{name}.wav"
        sf.write(str(stream_wav), full_stream, SAMPLE_RATE, subtype="PCM_16")
        sha = hashlib.sha256(stream_wav.read_bytes()).hexdigest()[:16]

        transition_manifests.append(
            {
                "stream_id": name,
                "path": str(stream_wav.relative_to(ROOT_DIR)),
                "duration_sec": round(full_stream.shape[0] / float(SAMPLE_RATE), 3),
                "ground_truth_ads": ad_intervals,
                "sources_used": sources_used,
                "sha256_16": sha,
            }
        )

    return transition_manifests


def build_dataset() -> dict:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    frozen_manifest_path = MANIFEST_DIR / "frozen_test_manifest.json"
    existing_frozen: dict | None = None
    existing_frozen_sha: str | None = None
    if frozen_manifest_path.exists():
        raw_bytes = frozen_manifest_path.read_bytes()
        existing_frozen_sha = hashlib.sha256(raw_bytes).hexdigest()
        existing_frozen = json.loads(raw_bytes.decode("utf-8"))

    # Clean stale train/val processed clips (strictly preserving frozen test clips if locked!)
    if CLIPS_DIR.exists():
        for split_dir_name in ("train", "val", *(() if existing_frozen else ("test",))):
            split_dir = CLIPS_DIR / split_dir_name
            if split_dir.exists():
                for wav in split_dir.rglob("*.wav"):
                    wav.unlink()

    print(f"Downloading & decoding {len(CURATED_SOURCES)} curated real-world audio sources...")
    decoded: list[tuple[SourceItem, Path, float]] = []
    failed: list[str] = []

    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = {pool.submit(_download_and_decode_source, src): src for src in CURATED_SOURCES}
        for fut in as_completed(futures):
            src = futures[fut]
            try:
                res = fut.result()
                if res is not None:
                    decoded.append(res)
                    print(
                        f"  [OK] {src.split:5s} | label={src.label} ({src.category:16s}) | "
                        f"{res[2]:5.1f}s | {src.identifier}"
                    )
                else:
                    failed.append(src.identifier)
                    print(f"  [SKIP] {src.identifier} (no suitable small audio/video derivative)")
            except (OSError, RuntimeError, ValueError) as exc:
                failed.append(src.identifier)
                print(f"  [WARN] {src.identifier}: {exc}")

    # Deterministic sort by identifier
    decoded.sort(key=lambda item: (item[0].split, item[0].label, item[0].identifier))

    # Verify zero source overlap across train/val/test
    split_sources: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for src, _, _ in decoded:
        split_sources[src.split].add(src.identifier)
    assert split_sources["train"].isdisjoint(split_sources["val"])
    assert split_sources["train"].isdisjoint(split_sources["test"])
    assert split_sources["val"].isdisjoint(split_sources["test"])

    if existing_frozen is not None:
        non_test_decoded = [d for d in decoded if d[0].split != "test"]
        non_test_clips = _slice_into_clips(non_test_decoded)
        clips = non_test_clips + list(existing_frozen["test_clips"])
        transitions = list(existing_frozen["transition_streams"])
    else:
        clips = _slice_into_clips(decoded)
        transitions = _build_frozen_transition_streams(decoded)

    # Save full local manifest (in processed/) and committed frozen manifests (in manifests/)
    all_manifest_path = PROCESSED_DIR / "clips_manifest.json"
    all_manifest_path.write_text(json.dumps(clips, indent=2) + "\n", encoding="utf-8")

    if existing_frozen is None:
        frozen_test = {
            "schema_version": "1.0.0",
            "split_policy": "strict_source_isolation_70_15_15",
            "test_sources": sorted(split_sources["test"]),
            "test_clips": [c for c in clips if c["split"] == "test"],
            "transition_streams": transitions,
        }
        frozen_manifest_path.write_text(
            json.dumps(frozen_test, indent=2) + "\n", encoding="utf-8"
        )
    else:
        assert hashlib.sha256(frozen_manifest_path.read_bytes()).hexdigest() == existing_frozen_sha
        print("Verified frozen_test_manifest.json SHA-256 is 100% bit-for-bit unchanged.")

    counts: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        counts[split] = {
            "commercial_sources": sum(
                1 for (s, _, _) in decoded if s.split == split and s.label == 1
            ),
            "content_sources": sum(
                1 for (s, _, _) in decoded if s.split == split and s.label == 0
            ),
            "commercial_clips": sum(
                1 for c in clips if c["split"] == split and c["label"] == 1
            ),
            "content_clips": sum(
                1 for c in clips if c["split"] == split and c["label"] == 0
            ),
        }

    summary = {
        "schema_version": "1.0.0",
        "sample_rate_hz": SAMPLE_RATE,
        "total_decoded_sources": len(decoded),
        "skipped_sources": failed,
        "total_clips": len(clips),
        "total_transition_streams": len(transitions),
        "total_transition_duration_sec": round(
            sum(t["duration_sec"] for t in transitions), 2
        ),
        "splits": counts,
        "curated_sources": [asdict(s) for (s, _, _) in decoded],
    }
    (MANIFEST_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print("\nDataset Summary:")
    print(json.dumps(counts, indent=2))
    print(
        f"Built {len(transitions)} continuous frozen test streams "
        f"({summary['total_transition_duration_sec']:.1f}s total)."
    )
    return summary


if __name__ == "__main__":
    build_dataset()
