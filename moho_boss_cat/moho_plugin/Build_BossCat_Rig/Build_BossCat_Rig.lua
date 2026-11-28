-- **************************************************
-- Moho 13 Menu Script: Build "Boss Cat" (胖橘老大) Studio Ghibli Rig & Demo Episode
-- Install: In Moho 13, choose Scripts > Install Script... and select the `moho_plugin` folder,
--          or copy `Build_BossCat_Rig.lua` into your Custom Content `Scripts/Menu/` folder.
-- Running this script inside Moho 13 automatically constructs:
--   1. `boss_cat_master_rig.moho`  (Clean Frame-0 Reusable Character Master Rig for long-term series)
--   2. `boss_cat_demo_ep01.moho`   (Full 288-frame / 12s Studio Ghibli 4-beat animated showcase)
-- **************************************************

ScriptName = "HV_BuildBossCatRig"

HV_BuildBossCatRig = {}

function HV_BuildBossCatRig:Name()
    return "Build Boss Cat (胖橘老大) Rig & Demo"
end

function HV_BuildBossCatRig:Version()
    return "1.0"
end

function HV_BuildBossCatRig:Description()
    return "Automatically assembles the Studio Ghibli Boss Cat skeletal rig, 6-state Face SwitchLayer, and 12s demo animation."
end

function HV_BuildBossCatRig:Creator()
    return "Antigravity Animation Pipeline"
end

function HV_BuildBossCatRig:UILabel()
    return "生成胖橘老大角色母版与演示动画 (Boss Cat)"
end

local BASE_DIR = "e:/Codes/mincrav/moho_boss_cat"
local PARTS_DIR = BASE_DIR .. "/assets/parts"

local function px_to_moho(px)
    return px / 540.0
end

local function deg_to_rad(deg)
    return deg * math.pi / 180.0
end

function HV_BuildBossCatRig:Run(moho)
    moho.document:PrepUndo(nil)
    moho.document:SetDirty()

    -- 1. Configure 1080p @ 24fps Studio Ghibli project settings
    moho.document:SetDimensions(1920, 1080)
    moho.document:SetFps(24)
    moho.document:SetStartFrame(1)
    moho.document:SetEndFrame(288)

    -- 2. Background Layer (Sunlit Ghibli Veranda)
    local bgLayer = moho:LayerAsImage(moho:CreateNewLayer(MOHO.LT_IMAGE, false))
    bgLayer:SetName("Veranda_BG")
    bgLayer:SetSourceImage(PARTS_DIR .. "/ghibli_veranda_bg.png")

    -- 3. Master BoneLayer ("BossCat_Rig")
    local rigLayer = moho:LayerAsBone(moho:CreateNewLayer(MOHO.LT_BONE, false))
    rigLayer:SetName("BossCat_Rig")
    local skel = rigLayer:Skeleton()

    local function add_bone(name, parentIdx, x_px, y_px, angle_deg, len_px)
        local b = skel:AddBone(0)
        local id = skel:CountBones() - 1
        b:SetName(name)
        b.fParent = parentIdx
        local v = LM.Vector2:new_local()
        v:Set(px_to_moho(x_px), px_to_moho(y_px))
        b.fAnimPos:SetValue(0, v)
        b.fAnimAngle:SetValue(0, deg_to_rad(angle_deg))
        b.fLength = px_to_moho(len_px)
        b.fStrength = px_to_moho(len_px * 1.15)
        return id, b
    end

    -- Skeletal Hierarchy (11 Bones: Root, Torso, Head, Ears x2, Arms x2, Legs x2, 3-Bone Curved Tail)
    local id_root, b_root   = add_bone("root",   -1,  -120, -240,  90,  60)
    local id_torso, b_torso = add_bone("torso",  id_root, 0,   0,   0, 185)
    local id_head, b_head   = add_bone("head",   id_torso, 185, 0,  0, 145)
    local id_earR, b_earR   = add_bone("ear_R",  id_head,  148, 80,  32, 75)
    local id_earL, b_earL   = add_bone("ear_L",  id_head,  148, -82, -32, 75)
    local id_armR, b_armR   = add_bone("arm_R",  id_torso, 150, 92,  165, 175)
    local id_armL, b_armL   = add_bone("arm_L",  id_torso, 148, -90, -165, 175)
    local id_legR, b_legR   = add_bone("leg_R",  id_root,  -10, 68,  180, 140)
    local id_legL, b_legL   = add_bone("leg_L",  id_root,  -10, -68, -180, 140)
    local id_tail1, b_tail1 = add_bone("tail_1", id_torso,  35, -72, -68,  95)
    local id_tail2, b_tail2 = add_bone("tail_2", id_tail1,  95,   0,   8,  95)
    local id_tail3, b_tail3 = add_bone("tail_3", id_tail2,  95,   0,  10,  90)

    -- Enable subtle spring physics on tail tip for secondary motion when desired
    b_tail3.fBoneDynamics = false
    skel:UpdateBoneMatrix()

    local function add_part_image(layerName, fileName, parentBoneId, tx_px, ty_px, scaleVal)
        local lyr = moho:LayerAsImage(moho:CreateNewLayer(MOHO.LT_IMAGE, false))
        lyr:SetName(layerName)
        lyr:SetSourceImage(PARTS_DIR .. "/" .. fileName)
        moho:PlaceLayerInGroup(lyr, rigLayer, true, false)
        if parentBoneId >= 0 then
            lyr:SetParentBone(parentBoneId)
        end
        local tv = LM.Vector3:new_local()
        tv:Set(px_to_moho(-120 + tx_px), px_to_moho(-155 + ty_px), 0)
        lyr.fTranslation:SetValue(0, tv)
        local sv = LM.Vector3:new_local()
        sv:Set(scaleVal, scaleVal, 1.0)
        lyr.fScale:SetValue(0, sv)
        return lyr
    end

    -- Back-to-Front Part Stack inside BossCat_Rig
    add_part_image("Tail",  "tail.png",  -1,  155, -48, 0.72) -- Flexi-bound to tail_1..tail_3
    add_part_image("Leg_R", "leg_R.png", id_legR, -68, -165, 0.74)
    add_part_image("Leg_L", "leg_L.png", id_legL,  68, -165, 0.74)
    add_part_image("Arm_R", "arm_R.png", id_armR, -92,  -15, 0.78)
    add_part_image("Torso", "torso.png", id_torso,  0,  -15, 0.88)
    add_part_image("Ear_R", "ear_R.png", id_earR, -80,  265, 0.90)
    add_part_image("Ear_L", "ear_L.png", id_earL,  82,  267, 0.90)

    -- 4. 6-State Expression & Lip-Sync SwitchLayer ("Face_Switch")
    local faceSwitch = moho:LayerAsSwitch(moho:CreateNewLayer(MOHO.LT_SWITCH, false))
    faceSwitch:SetName("Face_Switch")
    moho:PlaceLayerInGroup(faceSwitch, rigLayer, true, false)
    faceSwitch:SetParentBone(id_head)
    do
        local fv = LM.Vector3:new_local()
        fv:Set(px_to_moho(-120), px_to_moho(-155 + 175), 0)
        faceSwitch.fTranslation:SetValue(0, fv)
        local fsv = LM.Vector3:new_local()
        fsv:Set(0.76, 0.76, 1.0)
        faceSwitch.fScale:SetValue(0, fsv)
    end

    local faces = {
        "face_glare",
        "face_blink",
        "face_talk",
        "face_roar",
        "face_shock",
        "face_food_love"
    }
    for _, fname in ipairs(faces) do
        local fl = moho:LayerAsImage(moho:CreateNewLayer(MOHO.LT_IMAGE, false))
        fl:SetName(fname)
        fl:SetSourceImage(PARTS_DIR .. "/" .. fname .. ".png")
        moho:PlaceLayerInGroup(fl, faceSwitch, true, false)
    end
    faceSwitch:SwitchValues():SetValue(0, "face_glare")

    -- Front-most Left Arm (3/4 perspective overlap)
    add_part_image("Arm_L", "arm_L.png", id_armL,  90,  -17, 0.78)

    -- 5. Grilled Fish Prop Layer (for Beat 3 food compromise)
    local fishLayer = moho:LayerAsImage(moho:CreateNewLayer(MOHO.LT_IMAGE, false))
    fishLayer:SetName("Grilled_Fish_Prop")
    fishLayer:SetSourceImage(PARTS_DIR .. "/grilled_fish.png")
    do
        local pv = LM.Vector3:new_local()
        pv:Set(2.4, -0.25, 0) -- Offscreen right initially
        fishLayer.fTranslation:SetValue(0, pv)
        local psv = LM.Vector3:new_local()
        psv:Set(0.44, 0.44, 1.0)
        fishLayer.fScale:SetValue(0, psv)
    end

    -- Save clean Frame-0 Master Character Rig for future episodes!
    moho:FileSaveAs(BASE_DIR .. "/boss_cat_master_rig.moho")

    -- 6. Author 288-Frame 4-Beat Character Demo Keyframes
    local function key_angle(bone, frame, base_deg, delta_deg)
        bone.fAnimAngle:SetValue(frame, deg_to_rad(base_deg + delta_deg))
    end

    -- Beat 1 (1..78): Boss bragging & impatient talking
    local talk_frames = {1, 6, 10, 15, 20, 25, 30, 36, 40, 46, 51, 56, 62, 68, 74}
    for idx, fr in ipairs(talk_frames) do
        if fr == 36 then
            faceSwitch:SwitchValues():SetValue(fr, "face_blink")
        elseif idx % 2 == 1 then
            faceSwitch:SwitchValues():SetValue(fr, "face_talk")
        else
            faceSwitch:SwitchValues():SetValue(fr, "face_glare")
        end
        local sway = (idx % 2 == 0) and 4 or -3
        key_angle(b_torso, fr, 0, sway * 0.6)
        key_angle(b_head,  fr, 0, -sway)
        key_angle(b_armR,  fr, 165, (idx % 2 == 0) and -28 or -10)
        key_angle(b_tail1, fr, -68, sway * 2.2)
        key_angle(b_tail2, fr, 8,   sway * 3.0)
    end

    -- Beat 2 (79..156): Startled puff-up -> Airplane ears -> Tail lash -> 3 Boss Claw Swipes!
    faceSwitch:SwitchValues():SetValue(80, "face_shock")
    key_angle(b_earR, 82, 32, 42)
    key_angle(b_earL, 82, -32, -42)
    faceSwitch:SwitchValues():SetValue(90, "face_roar")

    for swipe = 0, 2 do
        local f0 = 92 + swipe * 18
        key_angle(b_armR,  f0,      165, 25)    -- Wind-up
        key_angle(b_armR,  f0 + 5,  165, -115)  -- Rapid boss claw swipe!
        key_angle(b_armR,  f0 + 12, 165, -35)   -- Recover
        key_angle(b_torso, f0 + 5,  0,   9)
        key_angle(b_torso, f0 + 12, 0,  -4)
        key_angle(b_tail1, f0,      -68, -32)
        key_angle(b_tail1, f0 + 9,  -68,  28)
        key_angle(b_tail2, f0,      8,   -38)
        key_angle(b_tail2, f0 + 9,  8,    35)
    end

    -- Beat 3 (157..222): Grilled Fish enters -> Instant Cute Compromise!
    do
        local p_off = LM.Vector3:new_local()
        p_off:Set(2.4, -0.22, 0)
        fishLayer.fTranslation:SetValue(154, p_off)
        local p_in = LM.Vector3:new_local()
        p_in:Set(0.56, -0.20, 0)
        fishLayer.fTranslation:SetValue(168, p_in)
        fishLayer.fTranslation:SetValue(218, p_in)
        fishLayer.fTranslation:SetValue(228, p_off)
    end
    faceSwitch:SwitchValues():SetValue(160, "face_shock")
    faceSwitch:SwitchValues():SetValue(168, "face_food_love")
    key_angle(b_earR, 168, 32, -14)   -- Ears perk straight up!
    key_angle(b_earL, 168, -32, 14)
    key_angle(b_armR, 170, 165, 28)   -- Paws tucked politely over fat belly
    key_angle(b_armL, 170, -165, -28)
    for w = 0, 4 do
        local fw = 170 + w * 10
        local s = (w % 2 == 0) and 1 or -1
        key_angle(b_torso, fw, 0, s * 3)
        key_angle(b_head,  fw, 0, s * 6)
        key_angle(b_tail1, fw, -68, 22 + s * 14)
        key_angle(b_tail2, fw, 8,   s * 24)
    end

    -- Beat 4 (223..288): Danger approaches -> Scowling & Protective Arm Shield!
    faceSwitch:SwitchValues():SetValue(225, "face_roar")
    faceSwitch:SwitchValues():SetValue(242, "face_talk")
    faceSwitch:SwitchValues():SetValue(256, "face_glare")
    key_angle(b_earR, 226, 32, 26)
    key_angle(b_earL, 226, -32, -26)
    key_angle(b_armL, 228, -165, 88)  -- Protective arm extended out!
    key_angle(b_armR, 228, 165, -62)  -- Claw raised on guard!
    key_angle(b_torso, 228, 0, -6)

    -- Save complete animated demo project
    moho:FileSaveAs(BASE_DIR .. "/boss_cat_demo_ep01.moho")
end
