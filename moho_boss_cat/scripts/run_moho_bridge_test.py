import os
import json
import subprocess

PROBE_DIR = r"e:\Codes\mincrav\moho_boss_cat\_probe"
moho_exe = r"C:\Program Files\Smith Micro\Moho 13\Moho.exe"
lua_path = os.path.join(PROBE_DIR, "probe.lua").replace("\\", "/")
flag_path = os.path.join(PROBE_DIR, "ran.txt").replace("\\", "/")
saved_proj = os.path.join(PROBE_DIR, "saved_full.mohoproj").replace("\\", "/")

# 1. Test legacy .anme (forum_0.txt) with embedded_script / layer_script after hsv_image ""
base_anme = open(os.path.join(PROBE_DIR, "forum_0.txt"), encoding="utf-8").read()
# Normalize blank lines
base_anme_clean = "\n".join([ln for ln in base_anme.splitlines() if ln.strip() != ""])
# upgrade version 12 -> 14 (Moho 5.4+ where embedded_script was introduced)
for ver in [14, 15, 16]:
    for kw in ["embedded_script", "layer_script"]:
        if os.path.exists(flag_path):
            os.remove(flag_path)
        txt = base_anme_clean.replace("version 12", f"version {ver}", 1)
        txt = txt.replace('hsv_image ""', f'hsv_image ""\n\t{kw} "{lua_path}"', 1)
        anme_file = os.path.join(PROBE_DIR, f"legacy_{ver}_{kw}.anme")
        with open(anme_file, "w", encoding="utf-8") as f:
            f.write(txt)
        out_png = os.path.join(PROBE_DIR, f"legacy_{ver}_{kw}.png")
        log_f = os.path.join(PROBE_DIR, f"legacy_{ver}_{kw}.log")
        subprocess.run([moho_exe, "-r", anme_file, "-f", "png", "-start", "1", "-end", "2", "-o", out_png, "-log", log_f], timeout=25)
        ran = os.path.exists(flag_path)
        print(f"legacy v{ver} {kw}: ran={ran}")
        if ran:
            print("RAN LOG:", open(flag_path, encoding="utf-8").read())
            break
    if os.path.exists(flag_path):
        break

# 2. Also test JSON .mohoproj script keys if not yet triggered
if not os.path.exists(saved_proj):
    for kw in ["layer_script", "script_path", "script", "embedded_script_file"]:
        doc = {
            "mime_type": "application/x-vnd.lm_mohodoc",
            "version": 1030,
            "created_date": "Mon Jun 20 15:28:38 2022",
            "modified_date": "Mon Jun 20 15:28:38 2022",
            "styles": [],
            "layers": [
                {
                    "type": "MeshLayer",
                    "name": "Bootstrap",
                    kw: lua_path
                }
            ]
        }
        p = os.path.join(PROBE_DIR, f"json_{kw}.mohoproj")
        with open(p, "w", encoding="utf-8") as f:
            json.dump(doc, f)
        out_png = os.path.join(PROBE_DIR, f"json_{kw}.png")
        subprocess.run([moho_exe, "-r", p, "-f", "png", "-start", "1", "-end", "2", "-o", out_png], timeout=25)
        if os.path.exists(flag_path):
            print(f"JSON {kw} TRIGGERED! Log:", open(flag_path, encoding="utf-8").read())
            break

if os.path.exists(saved_proj):
    print("SUCCESSFULLY DUMPED NATIVE MOHO 13 FILE:", saved_proj, os.path.getsize(saved_proj))
    content = open(saved_proj, encoding="utf-8", errors="ignore").read()
    print(content[:3500])
else:
    print("saved_proj not created yet; checking rendered legacy png...")
    for fn in sorted(os.listdir(PROBE_DIR)):
        if fn.endswith(".png") or fn.endswith(".log"):
            print(" ", fn, os.path.getsize(os.path.join(PROBE_DIR, fn)))
