import os
import re
import urllib.request
import subprocess

PROBE_DIR = r"e:\Codes\mincrav\moho_boss_cat\_probe"
os.makedirs(PROBE_DIR, exist_ok=True)

# 1. Fetch complete legacy .anme file from lostmarble t=1042 and AUZIYQH-U2dx
urls = [
    "https://lostmarble.net/forum/viewtopic.php?t=1042",
    "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQH-U2dxDYh1yqWnxgCK14Az0xgMIsM07Hayq6TLZ43twWn8jkv38Zje4HT7Z1lNwFVCODnWkyJ0VCIxV9N7093gSy6qnb2Y2W-qaz8MdjmNQW9W8sZbK5m4xtKXXGgFwL_2AfG3fjzG",
]

for idx, u in enumerate(urls):
    req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(req, timeout=12).read().decode("utf-8", errors="ignore")
    m = re.search(r"(application/x-vnd\.lm_mohodoc.*?)</div>", html, re.S)
    if m:
        raw = re.sub(r"<br\s*/?>", "\n", m.group(1))
        raw = re.sub(r"<[^>]+>", "", raw)
        raw = raw.replace("&quot;", '"').replace("&amp;", "&").replace("&#91;", "[").replace("&#93;", "]")
        out_txt = os.path.join(PROBE_DIR, f"forum_{idx}.txt")
        with open(out_txt, "w", encoding="utf-8") as f:
            f.write(raw)
        print(f"Saved forum_{idx}.txt ({len(raw)} chars)")
        print(raw[:1800])
        print("=== TAIL ===")
        print(raw[-1200:])
