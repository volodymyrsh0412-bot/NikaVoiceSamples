# -*- coding: utf-8 -*-
"""Зразки російських голосів Vosk TTS (Apache 2.0): один текст кожним голосом (0-4: три жіночі й два чоловічі)."""
import os
import subprocess
import sys

from vosk_tts import Model, Synth

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
TEXT = ("Привет! Это проверка голоса. Сегодня восьмое декабря, на улице немного холодно, но настроение отличное. "
        "Новое сообщение от Елены: перезвони мне, пожалуйста.")
model = Model(model_name="vosk-model-tts-ru-0.9-multi")
synth = Synth(model)
n = 0
for sid in range(5):
    try:
        base = os.path.join(OUT, "ru %02d голос %d" % (sid + 1, sid))
        synth.synth(TEXT, base + ".wav", speaker_id=sid)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", base + ".wav", "-b:a", "96k", base + ".mp3"], check=True)
        os.remove(base + ".wav")
        n += 1
        print("готово:", sid, flush=True)
    except Exception as e:  # noqa: BLE001
        print("не вийшло:", sid, e, flush=True)
print("російських зразків:", n)
