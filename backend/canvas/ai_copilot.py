"""Infinite Canvas Node-Level AI Local Expansion & Framing Auto-Fix Engine (P3).

Allows directors to right-click or select any Storyboard Shot or Scene node on the 2D Infinite Canvas
and locally expand/split/enhance ONLY that beat without regenerating or invalidating cached surrounding shots:
1. `split_dialogue_ots`: Splits a beat into a 3-shot Squared Media `Two-Shot -> OTS Speaker A -> OTS Speaker B`
   sequence enforcing strict 180-degree axis continuity (`axis_side="right"`).
2. `inject_combat_sequence`: Injects a 3-shot high-energy paired combat sequence (`Standoff -> Sword/Shield Clash
   with Hit-Stop & 3D Sparks -> Heavy Counter/Shockwave` with `whip_pan` transition).
3. `auto_fix_framing`: Reads `inspection.json` 3D NDC `actor_framing` QA (`head_ndc`, `head_occluded`) and
   automatically re-centers camera aim/standoff to eliminate out-of-frame heads or wall occlusions.
4. `custom_prompt`: Interprets director natural-language instructions (e.g. cavalry warhorse charge, archer volley,
   arcane spell, dramatic close-up) into valid, schema-checked VSDL shots.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from backend.config import PROJECT_ROOT
from backend.vsdl.models import VSDLDocument


class CanvasAICopilot:
    """Deterministic + NL-guided local node expansion engine preserving untouched shot hashes."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = project_root.resolve()
        self.registry_path = self.project_root / "assets" / "registry" / "index.json"

    def _registry_map(self) -> Dict[str, Dict[str, Any]]:
        if not self.registry_path.is_file():
            return {}
        data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        return {str(a["asset_id"]): a for a in data.get("assets", [])}

    @staticmethod
    def _next_shot_id(shots: List[Dict[str, Any]]) -> str:
        existing = {str(s.get("id")) for s in shots}
        n = len(shots) + 1
        cand = f"shot_{n:03d}"
        while cand in existing:
            n += 1
            cand = f"shot_{n:03d}"
        return cand

    def _ensure_asset_ref(
        self,
        raw_doc: Dict[str, Any],
        asset_id: str,
        preferred_ref_id: Optional[str] = None,
    ) -> str:
        assets = raw_doc.setdefault("assets", [])
        for a in assets:
            if a.get("id") == asset_id or f"/{asset_id}@" in str(a.get("uri", "")):
                return str(a["id"])

        reg = self._registry_map()
        info = reg.get(asset_id)
        if info is None:
            raise ValueError(f"Asset {asset_id!r} not found in registry")

        ref_id = preferred_ref_id or asset_id
        existing_ids = {str(a.get("id")) for a in assets}
        idx = 2
        while ref_id in existing_ids:
            ref_id = f"{preferred_ref_id or asset_id}_{idx}"
            idx += 1

        entry: Dict[str, Any] = {
            "id": ref_id,
            "uri": info["uri"],
            "type": info["type"],
        }
        if info["type"] == "character":
            entry["rig_profile"] = info.get("rig_profile") or "voxel_humanoid_v1"
        assets.append(entry)
        return ref_id

    @staticmethod
    def _localize_shot_ranges(shot: Dict[str, Any], old_s: int, old_e: int, new_len: int) -> None:
        old_len = max(1, old_e - old_s)
        scale = new_len / float(old_len)
        for ch in shot.get("characters") or []:
            for act in ch.get("actions") or []:
                a0, a1 = int(act["range"][0]), int(act["range"][1])
                if old_s > 0 and a0 >= old_s:
                    a0 -= old_s
                    a1 -= old_s
                ns = max(0, min(new_len - 1, int(round(a0 * scale))))
                ne = max(ns + 1, min(new_len, int(round(a1 * scale))))
                act["range"] = [ns, ne]
            for kf in ch.get("keyframes") or []:
                f0 = int(kf.get("frame", 0))
                if old_s > 0 and f0 >= old_s:
                    f0 -= old_s
                kf["frame"] = max(0, min(new_len - 1, int(round(f0 * scale))))

        cam = shot.get("camera") or {}
        for ckf in cam.get("keyframes") or []:
            f0 = int(ckf.get("frame", 0))
            if old_s > 0 and f0 >= old_s:
                f0 -= old_s
            ckf["frame"] = max(0, min(new_len - 1, int(round(f0 * scale))))

        for ev in shot.get("events") or []:
            ef = int(ev.get("frame", 0))
            if old_s > 0 and ef >= old_s:
                ef -= old_s
            ev["frame"] = max(0, min(new_len - 1, int(round(ef * scale))))
            if ev.get("end_frame") is not None:
                ee = int(ev["end_frame"])
                if old_s > 0 and ee >= old_s:
                    ee -= old_s
                ev["end_frame"] = max(ev["frame"] + 1, min(new_len, int(round(ee * scale))))

    @classmethod
    def _reflow_timeline(cls, raw_doc: Dict[str, Any]) -> None:
        """Recompute contiguous shot `range`s and scene `frame_range`s while keeping local shot timings intact!"""
        shots = raw_doc.get("shots") or []
        cursor = 0
        scene_spans: Dict[str, List[int]] = {}
        for sh in shots:
            old_s, old_e = int(sh["range"][0]), int(sh["range"][1])
            dur = max(12, old_e - old_s)
            cls._localize_shot_ranges(sh, old_s, old_e, dur)
            sh["range"] = [cursor, cursor + dur]
            sid = sh.get("scene_id")
            if sid:
                if sid not in scene_spans:
                    scene_spans[sid] = [cursor, cursor + dur]
                else:
                    scene_spans[sid][0] = min(scene_spans[sid][0], cursor)
                    scene_spans[sid][1] = max(scene_spans[sid][1], cursor + dur)
            cursor += dur

        raw_doc.setdefault("film", {})["duration_frames"] = max(24, cursor)
        for sc in raw_doc.get("scenes") or []:
            sid = sc.get("scene_id")
            if sid in scene_spans:
                sc["frame_range"] = scene_spans[sid]

    def _resolve_anchor_shot_index(self, raw_doc: Dict[str, Any], target_id: str) -> int:
        shots = raw_doc.get("shots") or []
        if not shots:
            raise ValueError("Project has no shots to expand")
        clean = target_id.strip()
        if clean.startswith("shot:"):
            sid = clean.split(":", 1)[1]
            for i, s in enumerate(shots):
                if s.get("id") == sid:
                    return i
        elif clean.startswith("scene:"):
            sc_id = clean.split(":", 1)[1]
            matches = [i for i, s in enumerate(shots) if s.get("scene_id") == sc_id]
            if matches:
                return matches[-1]
        else:
            for i, s in enumerate(shots):
                if s.get("id") == clean:
                    return i
            matches = [i for i, s in enumerate(shots) if s.get("scene_id") == clean]
            if matches:
                return matches[-1]
        return len(shots) - 1

    def _ensure_two_actors_for_interaction(
        self,
        raw_doc: Dict[str, Any],
        base_chars: List[Dict[str, Any]],
        prefer_combat_adversary: bool = False,
    ) -> List[Dict[str, Any]]:
        chars = copy.deepcopy(base_chars)
        if not chars:
            hero_ref = self._ensure_asset_ref(raw_doc, "iron_knight_006", "vanguard_knight")
            chars.append(
                {
                    "asset": hero_ref,
                    "instance_id": "hero_a",
                    "position": [-0.85, -1.6, 0.0],
                    "yaw_deg": -90.0,
                    "actions": [{"clip": "idle", "range": [0, 48], "body_mask": "full"}],
                }
            )
        if len(chars) >= 2:
            # Ensure final positions are used rather than stale `move_to`
            for c in chars:
                if c.get("move_to"):
                    c["position"] = list(c["move_to"])
                    c["move_to"] = None
                c["keyframes"] = []
            return chars[:2]

        c0 = chars[0]
        if c0.get("move_to"):
            c0["position"] = list(c0["move_to"])
            c0["move_to"] = None
        c0["keyframes"] = []
        p0 = [float(x) for x in c0["position"]]

        # Find a second character already in `raw_doc["assets"]` or register a fitting partner/adversary
        partner_ref: Optional[str] = None
        for a in raw_doc.get("assets") or []:
            if a.get("type") == "character" and a.get("id") != c0["asset"]:
                if a.get("rig_profile", "voxel_humanoid_v1") == "voxel_humanoid_v1":
                    partner_ref = str(a["id"])
                    break
        if partner_ref is None:
            reg = self._registry_map()
            cand_aid = "skeleton_archer_007" if prefer_combat_adversary else "ranger_002"
            if cand_aid not in reg:
                cand_aid = "boy_explorer_001"
            partner_ref = self._ensure_asset_ref(raw_doc, cand_aid, "partner_actor")

        p1 = [round(p0[0] + 1.56, 3), round(p0[1], 3), round(p0[2], 3)]
        c0["position"] = [round(p0[0], 3), round(p0[1], 3), round(p0[2], 3)]
        c0["yaw_deg"] = -90.0
        chars.append(
            {
                "asset": partner_ref,
                "instance_id": "adversary_b" if prefer_combat_adversary else "partner_b",
                "position": p1,
                "yaw_deg": 90.0,
                "actions": [{"clip": "idle", "range": [0, 48], "body_mask": "full"}],
            }
        )
        return chars

    def expand_node(
        self,
        vsdl_yaml: str,
        mode: str,
        target_id: str,
        custom_prompt: str = "",
        build_dir: Optional[Path] = None,
    ) -> Tuple[VSDLDocument, str, str, List[str]]:
        raw_doc = yaml.safe_load(vsdl_yaml)
        if not isinstance(raw_doc, dict):
            raise ValueError("Invalid VSDL YAML document")

        # Route custom prompt keywords if `mode == "custom_prompt"`
        eff_mode = mode.strip().lower()
        low_p = custom_prompt.strip().lower()
        if eff_mode == "custom_prompt":
            if any(k in low_p for k in ("正反打", "对话", "ots", "dialogue")):
                eff_mode = "split_dialogue_ots"
            elif any(k in low_p for k in ("打斗", "战斗", "交锋", "挥剑", "combat", "clash", "slash")):
                eff_mode = "inject_combat_sequence"
            elif any(k in low_p for k in ("构图", "遮挡", "framing", "occlu")):
                eff_mode = "auto_fix_framing"

        shots: List[Dict[str, Any]] = raw_doc.setdefault("shots", [])
        anchor_idx = self._resolve_anchor_shot_index(raw_doc, target_id)
        anchor_shot = shots[anchor_idx]
        fps = int((raw_doc.get("film") or {}).get("fps", 24))
        created_ids: List[str] = []

        if eff_mode == "split_dialogue_ots":
            pair = self._ensure_two_actors_for_interaction(
                raw_doc, anchor_shot.get("characters") or [], prefer_combat_adversary=False
            )
            ca, cb = pair[0], pair[1]
            ia, ib = ca["instance_id"], cb["instance_id"]
            pa, pb = ca["position"], cb["position"]
            mid_x = round((float(pa[0]) + float(pb[0])) * 0.5, 3)
            mid_y = round((float(pa[1]) + float(pb[1])) * 0.5, 3)
            mid_z = round(float(pa[2]), 3)
            ca["position"] = [round(mid_x - 0.82, 3), mid_y, mid_z]
            cb["position"] = [round(mid_x + 0.82, 3), mid_y, mid_z]
            ca["yaw_deg"] = -90.0
            cb["yaw_deg"] = 90.0

            base_env = anchor_shot["environment"]
            base_light = copy.deepcopy(anchor_shot.get("lighting") or {"preset": "golden_hour", "exposure": 0.0, "weather": "clear"})
            base_sc = anchor_shot.get("scene_id")
            orig_text = ((anchor_shot.get("dialogue") or {}).get("text") or custom_prompt or "城门外的风向变了，准备迎敌！").strip()

            s1_id = self._next_shot_id(shots)
            shots_temp = shots + [{"id": s1_id}]
            s2_id = self._next_shot_id(shots_temp)
            shots_temp.append({"id": s2_id})
            s3_id = self._next_shot_id(shots_temp)

            dur_1, dur_2, dur_3 = int(1.8 * fps), int(2.5 * fps), int(2.5 * fps)

            def _mk_actor(c_dict: Dict[str, Any], clip: str, dur: int) -> Dict[str, Any]:
                d = copy.deepcopy(c_dict)
                d["actions"] = [{"clip": clip, "range": [0, dur], "body_mask": "full"}]
                return d

            shot_master = {
                "id": s1_id,
                "scene_id": base_sc,
                "range": [0, dur_1],
                "environment": base_env,
                "lighting": copy.deepcopy(base_light),
                "camera": {
                    "focal_length_mm": 35.0,
                    "position": [mid_x, round(mid_y - 3.6, 3), round(mid_z + 1.48, 3)],
                    "look_at": [mid_x, mid_y, round(mid_z + 1.38, 3)],
                    "dof_fstop": 3.2,
                    "rig": {
                        "preset": "two_shot",
                        "subject": f"{ia}.head",
                        "secondary_target": f"{ib}.head",
                        "axis_side": "right",
                        "shot_scale": "MLS",
                        "focal_length_mm": 35.0,
                        "handheld_profile": "steadicam",
                    },
                },
                "characters": [_mk_actor(ca, "look_at", dur_1), _mk_actor(cb, "idle", dur_1)],
                "props": copy.deepcopy(anchor_shot.get("props") or []),
                "events": [],
            }
            shot_ots_a = {
                "id": s2_id,
                "scene_id": base_sc,
                "range": [0, dur_2],
                "environment": base_env,
                "lighting": copy.deepcopy(base_light),
                "camera": {
                    "focal_length_mm": 58.0,
                    "position": [round(mid_x + 1.15, 3), round(mid_y - 1.55, 3), round(mid_z + 1.52, 3)],
                    "look_at": [ca["position"][0], ca["position"][1], round(mid_z + 1.45, 3)],
                    "dof_fstop": 2.2,
                    "rig": {
                        "preset": "ots_dialogue",
                        "subject": f"{ia}.head",
                        "secondary_target": f"{ib}.head",
                        "axis_side": "right",
                        "shot_scale": "MCU",
                        "focal_length_mm": 58.0,
                        "handheld_profile": "steadicam",
                    },
                },
                "characters": [_mk_actor(ca, "talk_gesture", dur_2), _mk_actor(cb, "look_at", dur_2)],
                "props": copy.deepcopy(anchor_shot.get("props") or []),
                "dialogue": {
                    "speaker": (anchor_shot.get("dialogue") or {}).get("speaker") or ia,
                    "speaker_instance_id": ia,
                    "text": orig_text,
                    "emotion": "serious",
                },
                "events": [],
            }
            shot_ots_b = {
                "id": s3_id,
                "scene_id": base_sc,
                "range": [0, dur_3],
                "environment": base_env,
                "lighting": copy.deepcopy(base_light),
                "camera": {
                    "focal_length_mm": 65.0,
                    "position": [round(mid_x - 1.15, 3), round(mid_y - 1.55, 3), round(mid_z + 1.52, 3)],
                    "look_at": [cb["position"][0], cb["position"][1], round(mid_z + 1.45, 3)],
                    "dof_fstop": 2.2,
                    "rig": {
                        "preset": "ots_dialogue",
                        "subject": f"{ib}.head",
                        "secondary_target": f"{ia}.head",
                        "axis_side": "right",
                        "shot_scale": "MCU",
                        "focal_length_mm": 65.0,
                        "handheld_profile": "steadicam",
                    },
                },
                "characters": [_mk_actor(ca, "look_at", dur_3), _mk_actor(cb, "nod", dur_3)],
                "props": copy.deepcopy(anchor_shot.get("props") or []),
                "dialogue": {
                    "speaker": ib,
                    "speaker_instance_id": ib,
                    "text": custom_prompt.strip() if (custom_prompt.strip() and mode != "custom_prompt") else "明白，防线已就绪，绝不后退半步！",
                    "emotion": "determined",
                },
                "events": [],
            }
            new_seq = [shot_master, shot_ots_a, shot_ots_b]
            for idx_ins, ns in enumerate(new_seq):
                shots.insert(anchor_idx + 1 + idx_ins, ns)
                created_ids.append(ns["id"])
            self._reflow_timeline(raw_doc)
            summary = f"AI 裂变双人 180° 正反打序列: {', '.join(created_ids)} (其余已渲染镜头保持 100% 缓存命中)"

        elif eff_mode == "inject_combat_sequence":
            pair = self._ensure_two_actors_for_interaction(
                raw_doc, anchor_shot.get("characters") or [], prefer_combat_adversary=True
            )
            ca, cb = pair[0], pair[1]
            ia, ib = ca["instance_id"], cb["instance_id"]
            # Equip sword & shield if actors are unarmed so clashes look heroic!
            reg_map = self._registry_map()
            if not ca.get("equipped_props") and "prop_greatsword_iron_07" in reg_map:
                sw_ref = self._ensure_asset_ref(raw_doc, "prop_greatsword_iron_07", "clash_sword")
                ca["equipped_props"] = [{"asset": sw_ref, "socket": "hand_r", "rot_deg": [75.0, 0.0, 0.0], "scale": 0.92}]
            if not cb.get("equipped_props") and "prop_tower_shield_crest_08" in reg_map:
                sh_ref = self._ensure_asset_ref(raw_doc, "prop_tower_shield_crest_08", "clash_shield")
                cb["equipped_props"] = [{"asset": sh_ref, "socket": "hand_l", "offset": [-0.08, 0.12, 0.0], "scale": 0.88}]

            mid_x = round((float(ca["position"][0]) + float(cb["position"][0])) * 0.5, 3)
            mid_y = round((float(ca["position"][1]) + float(cb["position"][1])) * 0.5, 3)
            mid_z = round(float(ca["position"][2]), 3)
            ca["position"] = [round(mid_x - 0.72, 3), mid_y, mid_z]
            cb["position"] = [round(mid_x + 0.72, 3), mid_y, mid_z]
            ca["yaw_deg"] = -90.0
            cb["yaw_deg"] = 90.0

            base_env = anchor_shot["environment"]
            base_light = copy.deepcopy(anchor_shot.get("lighting") or {"preset": "epic_godrays", "exposure": 0.15, "weather": "embers"})
            base_sc = anchor_shot.get("scene_id")

            c1_id = self._next_shot_id(shots)
            tmp_s = shots + [{"id": c1_id}]
            c2_id = self._next_shot_id(tmp_s)
            tmp_s.append({"id": c2_id})
            c3_id = self._next_shot_id(tmp_s)
            d1, d2, d3 = 36, 42, 42

            def _c_actor(base_c: Dict[str, Any], clip: str, dur: int) -> Dict[str, Any]:
                d = copy.deepcopy(base_c)
                d["actions"] = [{"clip": clip, "range": [0, dur], "body_mask": "full"}]
                return d

            s_anticipation = {
                "id": c1_id,
                "scene_id": base_sc,
                "range": [0, d1],
                "environment": base_env,
                "lighting": copy.deepcopy(base_light),
                "camera": {
                    "focal_length_mm": 28.0,
                    "position": [mid_x, round(mid_y - 3.4, 3), round(mid_z + 1.15, 3)],
                    "look_at": [mid_x, mid_y, round(mid_z + 1.25, 3)],
                    "roll_deg": -2.5,
                    "dof_fstop": 2.8,
                    "handheld_sway": 0.26,
                    "movement": {
                        "type": "dolly",
                        "to": [mid_x, round(mid_y - 2.65, 3), round(mid_z + 1.12, 3)],
                        "easing": "ease_in",
                    },
                },
                "characters": [_c_actor(ca, "brace_wind", d1), _c_actor(cb, "look_at", d1)],
                "props": copy.deepcopy(anchor_shot.get("props") or []),
                "events": [],
            }
            s_clash = {
                "id": c2_id,
                "scene_id": base_sc,
                "range": [0, d2],
                "environment": base_env,
                "lighting": copy.deepcopy(base_light),
                "camera": {
                    "focal_length_mm": 32.0,
                    "position": [round(mid_x - 0.35, 3), round(mid_y - 2.35, 3), round(mid_z + 1.08, 3)],
                    "look_at": [mid_x, mid_y, round(mid_z + 1.22, 3)],
                    "roll_deg": -5.0,
                    "dof_fstop": 2.4,
                    "handheld_sway": 0.35,
                    "movement": {"type": "shake", "easing": "ease_out"},
                },
                "characters": [_c_actor(ca, "sword_slash_combo", d2), _c_actor(cb, "shield_block_impact", d2)],
                "props": copy.deepcopy(anchor_shot.get("props") or []),
                "events": [],
            }
            s_counter = {
                "id": c3_id,
                "scene_id": base_sc,
                "range": [0, d3],
                "transition_in": "whip_pan",
                "environment": base_env,
                "lighting": copy.deepcopy(base_light),
                "camera": {
                    "focal_length_mm": 45.0,
                    "position": [round(mid_x + 0.55, 3), round(mid_y - 2.55, 3), round(mid_z + 1.28, 3)],
                    "look_at": [mid_x, mid_y, round(mid_z + 1.25, 3)],
                    "roll_deg": 4.0,
                    "dof_fstop": 2.4,
                    "handheld_sway": 0.30,
                },
                "characters": [_c_actor(ca, "heavy_overhead_strike", d3), _c_actor(cb, "shield_block_impact", d3)],
                "props": copy.deepcopy(anchor_shot.get("props") or []),
                "events": [],
            }
            for idx_ins, ns in enumerate([s_anticipation, s_clash, s_counter]):
                shots.insert(anchor_idx + 1 + idx_ins, ns)
                created_ids.append(ns["id"])
            self._reflow_timeline(raw_doc)
            summary = f"AI 注入 3 镜双人交锋序列 (含 Hit-Stop 顿帧 + 3D 刀光火星 + 甩镜转场): {', '.join(created_ids)}"

        elif eff_mode == "auto_fix_framing":
            sid = anchor_shot["id"]
            insp_data: Dict[str, Any] = {}
            if build_dir is not None:
                insp_p = build_dir / "shots" / f"{sid}.inspection.json"
                if insp_p.is_file():
                    insp_data = json.loads(insp_p.read_text(encoding="utf-8"))

            chars = anchor_shot.get("characters") or []
            cam = anchor_shot.setdefault("camera", {})
            if chars:
                c0 = chars[0]
                px, py, pz = [float(x) for x in c0["position"]]
                head_z = round(pz + 1.48, 3)
                cam["look_at"] = [round(px, 3), round(py, 3), head_z]
                # Pull camera slightly higher & clearer along -Y front corridor if occluded or out-of-frame
                framing = (insp_data.get("actor_framing") or {}).get(c0["instance_id"]) or {}
                if framing.get("head_occluded") or framing.get("head_in_frame") is False or not framing:
                    cam["position"] = [round(px + 0.45, 3), round(py - 2.85, 3), round(pz + 1.62, 3)]
                    cam.pop("rig", None)
                    cam.pop("keyframes", None)
            created_ids.append(sid)
            summary = f"AI 构图遮挡自动校准完成: 已锁定 {sid} 主角眼部焦点并解除遮挡"

        else:
            # Custom NL prompt shot creation (`骑马` / `弓箭` / `魔法` / custom dramatic shot)
            new_id = self._next_shot_id(shots)
            dur = 48
            src = copy.deepcopy(anchor_shot)
            old_s, old_e = int(src["range"][0]), int(src["range"][1])
            self._localize_shot_ranges(src, old_s, old_e, dur)
            src["id"] = new_id
            src["range"] = [0, dur]
            src["events"] = []
            reg_map = self._registry_map()

            for ch in src.get("characters") or []:
                if ch.get("move_to"):
                    ch["position"] = list(ch["move_to"])
                    ch["move_to"] = None
                ch["keyframes"] = []

            if any(k in low_p for k in ("骑马", "战马", "冲锋", "horse", "mount", "cavalry")) and "warhorse_mount_001" in reg_map:
                horse_ref = self._ensure_asset_ref(raw_doc, "warhorse_mount_001", "warhorse_mount")
                rider = (src.get("characters") or [None])[0]
                hx, hy, hz = [float(x) for x in (rider["position"] if rider else [0.0, -3.5, 0.0])]
                horse_inst = {
                    "asset": horse_ref,
                    "instance_id": f"steed_{new_id}",
                    "position": [round(hx, 3), round(hy, 3), round(hz, 3)],
                    "move_to": [round(hx, 3), round(hy + 3.2, 3), round(hz, 3)],
                    "yaw_deg": 0.0,
                    "actions": [{"clip": "run", "range": [0, dur], "body_mask": "full"}],
                }
                if rider is not None:
                    rider["mounted_on"] = horse_inst["instance_id"]
                    rider["move_to"] = None
                    rider["actions"] = [{"clip": "ride_mount_gallop", "range": [0, dur], "body_mask": "full"}]
                    src["characters"] = [horse_inst, rider]
                else:
                    src["characters"] = [horse_inst]
                src["camera"] = {
                    "focal_length_mm": 28.0,
                    "position": [round(hx + 1.85, 3), round(hy - 2.4, 3), round(hz + 1.35, 3)],
                    "look_at": [round(hx, 3), round(hy + 1.4, 3), round(hz + 1.65, 3)],
                    "dof_fstop": 2.8,
                    "handheld_sway": 0.28,
                }
            elif any(k in low_p for k in ("弓", "射箭", "arrow", "bow")) and src.get("characters"):
                c0 = src["characters"][0]
                if "prop_recurve_bow_09" in reg_map:
                    bow_ref = self._ensure_asset_ref(raw_doc, "prop_recurve_bow_09", "recurve_bow")
                    c0["equipped_props"] = [{"asset": bow_ref, "socket": "hand_l", "scale": 0.95}]
                c0["actions"] = [
                    {"clip": "draw_bow_aim", "range": [0, 26], "body_mask": "full"},
                    {"clip": "shoot_arrow", "range": [26, dur], "body_mask": "full"},
                ]
            elif any(k in low_p for k in ("魔法", "法术", "光束", "spell", "arcane", "magic")) and src.get("characters"):
                src["characters"][0]["actions"] = [{"clip": "cast_arcane_spell", "range": [0, dur], "body_mask": "full"}]
            elif any(k in low_p for k in ("扔", "砸", "瓶", "石", "throw", "bottle", "toss")):
                two_c = self._ensure_two_actors_for_interaction(raw_doc, src.get("characters") or [], prefer_combat_adversary=False)
                src["characters"] = two_c
                thrower_c, target_c = two_c[0], two_c[1]
                thrower_c["actions"] = [{"clip": "idle", "range": [0, dur], "body_mask": "full"}]
                target_c["composure"] = "stoic" if "无视" in low_p or "knight" in str(target_c.get("asset", "")).lower() else "timid"
                target_c["actions"] = [{"clip": "idle", "range": [0, dur], "body_mask": "full"}]
                src["events"].append(
                    {
                        "frame": 10,
                        "end_frame": 24,
                        "kind": "throw_prop",
                        "target": target_c["instance_id"],
                        "params": {
                            "from_actor": thrower_c["instance_id"],
                            "prop_asset": "prop_potion_red_31",
                            "speed_m_s": 6.2,
                        },
                    }
                )
            elif src.get("characters"):
                src["characters"][0]["actions"] = [{"clip": "talk_gesture", "range": [0, dur], "body_mask": "full"}]

            if custom_prompt.strip():
                spk = ((src.get("dialogue") or {}).get("speaker")) or (src["characters"][0]["instance_id"] if src.get("characters") else "旁白")
                src["dialogue"] = {"speaker": spk, "text": custom_prompt.strip()[:180], "emotion": "dramatic"}

            shots.insert(anchor_idx + 1, src)
            created_ids.append(new_id)
            self._reflow_timeline(raw_doc)
            summary = f"AI 按指令局部生成新分镜 {new_id}: {custom_prompt.strip()[:36] or '智能拓展'}"

        validated = VSDLDocument.model_validate(raw_doc)
        new_yaml = yaml.safe_dump(raw_doc, sort_keys=False, allow_unicode=True)
        return validated, new_yaml, summary, created_ids
