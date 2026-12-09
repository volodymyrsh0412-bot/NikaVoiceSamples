# -*- coding: utf-8 -*-
"""Зразки англійських голосів Kokoro-82M (Apache 2.0): один текст кожним голосом."""
import os
import subprocess
import sys

import numpy as np
import soundfile as sf
from kokoro import KPipeline

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
TEXT = ("Hello! This is a voice test. Today is December eighth; it is a little cold outside, but the mood is great. "
        "New message from Helen: call me back, please.")
VOICES = [("af_heart", "жіночий"), ("af_bella", "жіночий"), ("af_nicole", "жіночий"), ("af_sarah", "жіночий"),
          ("af_aoede", "жіночий"), ("af_kore", "жіночий"), ("bf_emma", "жіночий, британський"),
          ("bf_isabella", "жіночий, британський"), ("am_michael", "чоловічий"), ("am_fenrir", "чоловічий"),
          ("am_puck", "чоловічий"), ("am_echo", "чоловічий"), ("bm_george", "чоловічий, британський"),
          ("bm_fable", "чоловічий, британський")]
pipes = {}
n = 0
for vid, kind in VOICES:
    lang = vid[0]
    try:
        if lang not in pipes:
            pipes[lang] = KPipeline(lang_code=lang, repo_id="hexgrad/Kokoro-82M")
        audio = []
        for _, _, a in pipes[lang](TEXT, voice=vid, speed=1.0):
            audio.append(np.asarray(a, dtype=np.float32).reshape(-1))
        n += 1
        base = os.path.join(OUT, "en %02d %s, %s" % (n, kind, vid))
        sf.write(base + ".wav", np.concatenate(audio), 24000)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", base + ".wav", "-b:a", "96k", base + ".mp3"], check=True)
        os.remove(base + ".wav")
        print("готово:", vid, flush=True)
    except Exception as e:  # noqa: BLE001
        print("не вийшло:", vid, e, flush=True)
print("англійських зразків:", n)
