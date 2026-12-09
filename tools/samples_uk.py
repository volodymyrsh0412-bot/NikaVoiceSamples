# -*- coding: utf-8 -*-
"""Зразки українських голосів StyleTTS2 (patriotyk/styletts2_ukrainian_multispeaker): один текст кожним голосом."""
import glob
import os
import re
import subprocess
import sys
import unicodedata

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import front, log, model, stressifier  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from ipa_uk import ipa  # noqa: E402

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
TEXT = ("Привіт! Це перевірка голосу. Сьогодні восьмого грудня, на вулиці трохи холодно, але настрій чудовий. "
        "Нове повідомлення від Олени: зателефонуй мені, будь ласка.")
FEMALE = {"Інна", "Анастасія", "Вероніка", "Влада", "Вікторія", "Гаська", "Катерина", "Людмила", "Марина", "Марися",
          "Марта", "Марічка", "Олена", "Поліна", "Слава", "Тетяна"}


def to_vec(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            r = to_vec(v)
            if r is not None:
                return r
        return None
    if isinstance(obj, (list, tuple)):
        for v in obj:
            r = to_vec(v)
            if r is not None:
                return r
        return None
    if hasattr(obj, "detach"):
        return obj.detach().float().cpu().numpy().reshape(-1)
    return None


def save(path_noext, wav, sr=24000):
    sf.write(path_noext + ".wav", wav, sr)
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path_noext + ".wav", "-b:a", "96k", path_noext + ".mp3"],
                       check=True)
        os.remove(path_noext + ".wav")
    except Exception as e:  # noqa: BLE001
        log("mp3 не вийшло, лишаю wav:", e)


m = model()
st = stressifier()
parts = [p for p in re.split(r"(?<=[.!?…])\s+", TEXT) if p.strip()]
toks = [m.tokenizer.encode(ipa(st(front(p)))) for p in parts]
space = snapshot_download("patriotyk/styletts2-ukrainian", repo_type="space", allow_patterns=["voices/*"])
pause = np.zeros(int(24000 * 0.3), dtype=np.float32)
n = 0
for p in sorted(glob.glob(os.path.join(space, "voices", "*.pt"))):
    name = unicodedata.normalize("NFC", os.path.splitext(os.path.basename(p))[0])
    try:
        obj = torch.load(p, map_location="cpu", weights_only=False)
    except TypeError:
        obj = torch.load(p, map_location="cpu")
    vec = to_vec(obj)
    if vec is None or vec.size != 256:
        log("пропущено", name)
        continue
    s = torch.tensor(vec, dtype=torch.float32).reshape(1, 256)
    pieces = []
    with torch.no_grad():
        for t in toks:
            w = m(t, speed=1.0, s_prev=s)
            pieces.append(w.detach().cpu().numpy().reshape(-1).astype(np.float32))
            pieces.append(pause)
    kind = "дитина" if "хлопчик" in name else ("жіночий" if name.split()[0] in FEMALE else "чоловічий")
    n += 1
    save(os.path.join(OUT, "uk %02d %s, %s" % (n, kind, name)), np.concatenate(pieces))
    log("готово:", name)
log("українських зразків:", n)
