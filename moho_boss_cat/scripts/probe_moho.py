import os
import json
import subprocess
from PIL import Image

BASE_DIR = r"e:\Codes\mincrav\moho_boss_cat"
RAW_DIR = os.path.join(BASE_DIR, "assets", "raw")
PROBE_DIR = os.path.join(BASE_DIR, "_probe")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(PROBE_DIR, exist_ok=True)

src_map = {
    "boss_cat_concept.png": r"C:\Users\14564\.gemini\antigravity\brain\aef9cbca-f5de-4494-9cb2-8475c1e5937b\boss_cat_concept_1795799728034.jpg",
    "boss_cat_parts.png": r"C:\Users\14564\.gemini\antigravity\brain\aef9cbca-f5de-4494-9cb2-8475c1e5937b\boss_cat_parts_1795799771900.jpg",
    "boss_cat_faces.png": r"C:\Users\14564\.gemini\antigravity\brain\aef9cbca-f5de-4494-9cb2-8475c1e5937b\boss_cat_faces_1795799810324.jpg",
    "grilled_fish_prop.png": r"C:\Users\14564\.gemini\antigravity\brain\aef9cbca-f5de-4494-9cb2-8475c1e5937b\grilled_fish_prop_1795799737484.jpg",
    "ghibli_veranda_bg.png": r"C:\Users\14564\.gemini\antigravity\brain\aef9cbca-f5de-4494-9cb2-8475c1e5937b\ghibli_veranda_bg_1795799749849.jpg",
}

for dst_name, src_path in src_map.items():
    im = Image.open(src_path).convert("RGBA")
    out_path = os.path.join(RAW_DIR, dst_name)
    im.save(out_path)
    print(f"Saved {dst_name}: {im.size}")

# Create test PNG for probe
dot_path = os.path.join(PROBE_DIR, "dot.png").replace("\\", "/")
Image.new("RGBA", (128, 128), (255, 140, 40, 255)).save(dot_path)

lua_path = os.path.join(PROBE_DIR, "probe.lua").replace("\\", "/")
flag_path = os.path.join(PROBE_DIR, "ran.txt").replace("\\", "/")
saved_proj = os.path.join(PROBE_DIR, "saved_full.mohoproj").replace("\\", "/")

lua_code = f"""function LayerScript(moho)
    local f = io.open("{flag_path}", "r")
    if f then f:close(); return end
    local log = io.open("{flag_path}", "w")
    local function write_log(msg)
        if log then log:write(tostring(msg) .. "\\n"); log:flush() end
    end
    write_log("LayerScript started at frame " .. tostring(moho.frame))

    local ok, err = pcall(function()
        moho.document:SetDimensions(1920, 1080)
        moho.document:SetFps(24)
        moho.document:SetStartFrame(1)
        moho.document:SetEndFrame(72)

        local boneLayer = moho:LayerAsBone(moho:CreateNewLayer(MOHO.LT_BONE, false))
        boneLayer:SetName("CatRig")
        local skel = boneLayer:Skeleton()
        local b0 = skel:AddBone(0)
        b0:SetName("root")
        b0.fAnimPos:SetValue(0, LM.Vector2:new_local(0, -0.3))
        b0.fAnimAngle:SetValue(0, 1.57)
        b0.fLength = 0.4

        local b1 = skel:AddBone(0)
        b1:SetName("head")
        b1.fParent = 0
        b1.fAnimPos:SetValue(0, LM.Vector2:new_local(0.4, 0))
        b1.fAnimAngle:SetValue(0, 0.0)
        b1.fAnimAngle:SetValue(12, 0.35)
        b1.fLength = 0.3
        skel:UpdateBoneMatrix()

        local imgLayer = moho:LayerAsImage(moho:CreateNewLayer(MOHO.LT_IMAGE, false))
        imgLayer:SetName("BodyImg")
        imgLayer:SetSourceImage("{dot_path}")
        moho:PlaceLayerInGroup(imgLayer, boneLayer, true, false)
        imgLayer:SetParentBone(0)

        local swLayer = moho:LayerAsSwitch(moho:CreateNewLayer(MOHO.LT_SWITCH, false))
        swLayer:SetName("FaceSwitch")
        moho:PlaceLayerInGroup(swLayer, boneLayer, true, false)
        swLayer:SetParentBone(1)

        local f1 = moho:LayerAsImage(moho:CreateNewLayer(MOHO.LT_IMAGE, false))
        f1:SetName("glare")
        f1:SetSourceImage("{dot_path}")
        moho:PlaceLayerInGroup(f1, swLayer, true, false)

        local f2 = moho:LayerAsImage(moho:CreateNewLayer(MOHO.LT_IMAGE, false))
        f2:SetName("roar")
        f2:SetSourceImage("{dot_path}")
        moho:PlaceLayerInGroup(f2, swLayer, true, false)

        swLayer:SwitchValues():SetValue(1, "glare")
        swLayer:SwitchValues():SetValue(12, "roar")

        moho:FileSaveAs("{saved_proj}")
        write_log("Saved project successfully!")
    end)
    if not ok then
        write_log("LUA ERROR: " .. tostring(err))
        pcall(function() moho:FileSaveAs("{saved_proj}") end)
    end
    if log then log:close() end
end
"""

with open(lua_path, "w", encoding="utf-8") as f:
    f.write(lua_code)

moho_exe = r"C:\Program Files\Smith Micro\Moho 13\Moho.exe"

for ver in [1020, 1030, 1022]:
    if os.path.exists(flag_path):
        os.remove(flag_path)
    doc = {
        "mime_type": "application/x-vnd.lm_mohodoc",
        "version": ver,
        "created_date": "Mon Jun 20 15:28:38 2022",
        "modified_date": "Mon Jun 20 15:28:38 2022",
        "styles": [],
        "layers": [
            {
                "type": "MeshLayer",
                "name": "Bootstrap",
                "embedded_script": lua_path
            }
        ]
    }
    test_proj = os.path.join(PROBE_DIR, f"test_{ver}.mohoproj")
    with open(test_proj, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)

    out_png = os.path.join(PROBE_DIR, f"out_{ver}.png")
    log_file = os.path.join(PROBE_DIR, f"render_{ver}.log")
    print(f"Testing Moho CLI with version={ver}...")
    res = subprocess.run(
        [moho_exe, "-r", test_proj, "-v", "-f", "png", "-start", "1", "-end", "2", "-o", out_png, "-log", log_file],
        capture_output=True, text=True, timeout=40
    )
    print(f"  rc={res.returncode} stdout={res.stdout.strip()} stderr={res.stderr.strip()}")
    if os.path.exists(log_file):
        print("  render.log:", open(log_file, errors="ignore").read().strip())
    if os.path.exists(flag_path):
        print("  ran.txt:", open(flag_path, errors="ignore").read().strip())
    if os.path.exists(saved_proj):
        print(f"  SUCCESS! {saved_proj} size = {os.path.getsize(saved_proj)}")
        break
