"""Blender 5.3 EEVEE Next NPR Cel-Shader, Inverted-Hull Ink Outline & Ghibli Stage Lighting.

100% pure Python stdlib + runtime `bpy` — safe inside isolated Blender 5.3!
All created/upgraded materials mark `mat["vas_ao_upgraded"] = True` and
`mat["vas_npr_material"] = True` so `director_rig.upgrade_scene_raytracing_and_ao_shaders`
never injects realistic PBR bump/AO darkening onto stylized 2D/cel surfaces.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union


def _norm_rgba(col: Sequence[float]) -> Tuple[float, float, float, float]:
    vals = [float(x) for x in col]
    if len(vals) == 3:
        return (vals[0], vals[1], vals[2], 1.0)
    return (vals[0], vals[1], vals[2], vals[3])


def _multiply_rgba_socket(
    nt: Any,
    color_socket: Any,
    tint_rgba: Tuple[float, float, float, float],
) -> Any:
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1.0
    nt.links.new(color_socket, mix.inputs[6])
    mix.inputs[7].default_value = tint_rgba
    return mix.outputs[2]


def apply_ghibli_cel_shader(
    bpy_mod: Any,
    target: Any,
    base_tex_or_rgba: Union[Tuple[float, ...], str, Path, Callable[[Any], Any], Any] = (0.90, 0.54, 0.24, 1.0),
    shadow_tint: Tuple[float, float, float, float] = (0.66, 0.48, 0.40, 1.0),
    highlight_tint: Tuple[float, float, float, float] = (1.06, 1.00, 0.90, 1.0),
    rim_strength: float = 0.18,
    shadow_threshold: float = 0.36,
    mat_name: Optional[str] = None,
    use_alpha: bool = False,
) -> Any:
    """Build or upgrade a Blender Material into a warm Ghibli 3-band Cel Shader.

    `target` may be a `bpy.types.Material` or a `bpy.types.Object` (mesh).
    `base_tex_or_rgba` may be an RGBA tuple, an image file path, a `bpy.types.Image`,
    or a builder callable `fn(node_tree) -> color_socket | (color_socket, alpha_socket)`.
    """
    is_material = hasattr(target, "node_tree") and not hasattr(target, "data")
    if is_material:
        mat = target
    else:
        name = mat_name or f"{getattr(target, 'name', 'NPR')}_GhibliCel"
        mat = bpy_mod.data.materials.new(name=name)
        mat.use_nodes = True

    mat.use_nodes = True
    mat["vas_ao_upgraded"] = True
    mat["vas_npr_material"] = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)

    # 1. Resolve Base Color (and optional Alpha) socket
    base_socket: Any = None
    alpha_socket: Any = None
    if callable(base_tex_or_rgba):
        built = base_tex_or_rgba(nt)
        if isinstance(built, tuple) and len(built) == 2:
            base_socket, alpha_socket = built
        else:
            base_socket = built
    elif isinstance(base_tex_or_rgba, (str, Path)):
        img_p = Path(base_tex_or_rgba)
        img = bpy_mod.data.images.load(str(img_p), check_existing=True)
        try:
            img.pack()
        except Exception:
            pass
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.location = (-600, 220)
        base_socket = tex.outputs["Color"]
        if use_alpha:
            alpha_socket = tex.outputs["Alpha"]
    elif hasattr(base_tex_or_rgba, "pixels") and hasattr(base_tex_or_rgba, "size"):
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = base_tex_or_rgba
        tex.location = (-600, 220)
        base_socket = tex.outputs["Color"]
        if use_alpha:
            alpha_socket = tex.outputs["Alpha"]
    elif hasattr(base_tex_or_rgba, "node") and hasattr(base_tex_or_rgba, "type"):
        base_socket = base_tex_or_rgba
    else:
        rgb_node = nt.nodes.new("ShaderNodeRGB")
        rgb_node.outputs[0].default_value = _norm_rgba(base_tex_or_rgba)  # type: ignore[arg-type]
        rgb_node.location = (-600, 220)
        base_socket = rgb_node.outputs[0]

    # 2. Sample scene lighting into cel bands via Diffuse -> ShaderToRGB
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    diff.inputs["Roughness"].default_value = 0.0
    diff.location = (-600, -120)

    s2rgb = nt.nodes.new("ShaderNodeShaderToRGB")
    s2rgb.location = (-400, -120)
    nt.links.new(diff.outputs["BSDF"], s2rgb.inputs["Shader"])

    bw = nt.nodes.new("ShaderNodeRGBToBW")
    bw.location = (-220, -120)
    nt.links.new(s2rgb.outputs["Color"], bw.inputs["Color"])

    # Shadow / Midtone ramp (tight smooth band avoids jagged shadow stair-stepping on organic limbs)
    shadow_ramp = nt.nodes.new("ShaderNodeValToRGB")
    shadow_ramp.location = (-20, -60)
    shadow_ramp.color_ramp.interpolation = "LINEAR"
    shadow_ramp.color_ramp.elements[0].position = max(0.02, shadow_threshold - 0.03)
    shadow_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    shadow_ramp.color_ramp.elements[1].position = min(0.95, shadow_threshold + 0.03)
    shadow_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(bw.outputs["Val"], shadow_ramp.inputs["Fac"])

    # Highlight ramp (warm sunlit crest)
    hi_ramp = nt.nodes.new("ShaderNodeValToRGB")
    hi_ramp.location = (-20, -280)
    hi_ramp.color_ramp.interpolation = "LINEAR"
    hi_ramp.color_ramp.elements[0].position = 0.76
    hi_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    hi_ramp.color_ramp.elements[1].position = 0.84
    hi_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(bw.outputs["Val"], hi_ramp.inputs["Fac"])

    shadow_col = _multiply_rgba_socket(nt, base_socket, _norm_rgba(shadow_tint))
    hi_col = _multiply_rgba_socket(nt, base_socket, _norm_rgba(highlight_tint))

    mix_sh = nt.nodes.new("ShaderNodeMix")
    mix_sh.data_type = "RGBA"
    mix_sh.blend_type = "MIX"
    mix_sh.location = (240, 80)
    nt.links.new(shadow_ramp.outputs["Color"], mix_sh.inputs[0])
    nt.links.new(shadow_col, mix_sh.inputs[6])
    nt.links.new(base_socket, mix_sh.inputs[7])

    mix_hi = nt.nodes.new("ShaderNodeMix")
    mix_hi.data_type = "RGBA"
    mix_hi.blend_type = "MIX"
    mix_hi.location = (440, 80)
    nt.links.new(hi_ramp.outputs["Color"], mix_hi.inputs[0])
    nt.links.new(mix_sh.outputs[2], mix_hi.inputs[6])
    nt.links.new(hi_col, mix_hi.inputs[7])

    final_color_socket = mix_hi.outputs[2]

    # 3. Optional crisp anime/Ghibli rim sheen
    if rim_strength > 1e-3:
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.25
        lw.location = (-20, 320)

        rim_ramp = nt.nodes.new("ShaderNodeValToRGB")
        rim_ramp.location = (180, 320)
        rim_ramp.color_ramp.elements[0].position = 0.72
        rim_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        rim_ramp.color_ramp.elements[1].position = 0.80
        rim_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(lw.outputs["Facing"], rim_ramp.inputs["Fac"])

        mix_rim = nt.nodes.new("ShaderNodeMix")
        mix_rim.data_type = "RGBA"
        mix_rim.blend_type = "ADD"
        mix_rim.location = (600, 140)
        # Gate rim strength via ramp output * scalar
        rim_mul = nt.nodes.new("ShaderNodeMath")
        rim_mul.operation = "MULTIPLY"
        rim_mul.inputs[1].default_value = float(rim_strength)
        nt.links.new(rim_ramp.outputs["Color"], rim_mul.inputs[0])
        nt.links.new(rim_mul.outputs["Value"], mix_rim.inputs[0])
        nt.links.new(final_color_socket, mix_rim.inputs[6])
        mix_rim.inputs[7].default_value = (1.0, 0.96, 0.86, 1.0)
        final_color_socket = mix_rim.outputs[2]

    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 1.0
    emis.location = (680, 0)
    nt.links.new(final_color_socket, emis.inputs["Color"])

    if alpha_socket is not None:
        if hasattr(mat, "surface_render_method"):
            try:
                mat.surface_render_method = "BLENDED"
            except Exception:
                pass
        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        mix_a = nt.nodes.new("ShaderNodeMixShader")
        nt.links.new(alpha_socket, mix_a.inputs["Fac"])
        nt.links.new(transp.outputs["BSDF"], mix_a.inputs[1])
        nt.links.new(emis.outputs["Emission"], mix_a.inputs[2])
        nt.links.new(mix_a.outputs["Shader"], out.inputs["Surface"])
    else:
        nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])

    if not is_material and hasattr(target, "data") and target.data is not None:
        if len(target.data.materials) == 0:
            target.data.materials.append(mat)
        else:
            target.data.materials[0] = mat

    return mat


def _get_or_create_outline_material(
    bpy_mod: Any,
    ink_rgba: Tuple[float, float, float, float],
    name: str = "NPR_InkOutline",
) -> Any:
    mat = bpy_mod.data.materials.get(name)
    if mat is None:
        mat = bpy_mod.data.materials.new(name=name)
    mat.use_nodes = True
    mat.use_backface_culling = True
    if hasattr(mat, "use_backface_culling_shadow"):
        try:
            mat.use_backface_culling_shadow = True
        except Exception:
            pass
    if hasattr(mat, "surface_render_method"):
        try:
            mat.surface_render_method = "DITHERED"
        except Exception:
            pass
    mat["vas_ao_upgraded"] = True
    mat["vas_npr_material"] = True
    mat["vas_npr_outline"] = True

    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Color"].default_value = _norm_rgba(ink_rgba)
    emis.inputs["Strength"].default_value = 1.0
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    lpath = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    # Never cast shadows from the inverted-hull outline shell onto the inner character!
    nt.links.new(lpath.outputs["Is Shadow Ray"], mix.inputs["Fac"])
    nt.links.new(emis.outputs["Emission"], mix.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def attach_silhouette_ink_outline(
    bpy_mod: Any,
    mesh_obj: Any,
    ink_rgba: Tuple[float, float, float, float] = (0.18, 0.10, 0.06, 1.0),
    thickness: float = 0.0085,
) -> Any:
    """Attach Inverted-Hull Backface-Culled Silhouette Outline so internal limbs remain seamless."""
    if mesh_obj is None or getattr(mesh_obj, "type", None) != "MESH" or mesh_obj.data is None:
        return None

    outline_mat = _get_or_create_outline_material(bpy_mod, ink_rgba)
    mat_slots = mesh_obj.data.materials
    outline_slot_idx = -1
    for idx, existing_m in enumerate(mat_slots):
        if existing_m is not None and existing_m.get("vas_npr_outline"):
            outline_slot_idx = idx
            break
    if outline_slot_idx < 0:
        if len(mat_slots) == 0:
            # Ensure slot 0 is a valid base material before appending outline slot 1
            apply_ghibli_cel_shader(bpy_mod, mesh_obj)
        mat_slots.append(outline_mat)
        outline_slot_idx = len(mat_slots) - 1

    mod = mesh_obj.modifiers.get("NPR_SilhouetteOutline")
    if mod is None:
        mod = mesh_obj.modifiers.new(name="NPR_SilhouetteOutline", type="SOLIDIFY")
    mod.thickness = -abs(float(thickness))
    mod.offset = 1.0
    mod.use_flip_normals = True
    mod.use_even_offset = False
    mod.use_rim = False
    mod.material_offset = outline_slot_idx
    mesh_obj["npr_outline_base_thickness"] = abs(float(thickness))
    return mod


def select_eevee_engine(scene: Any) -> str:
    """Select EEVEE across Blender 4.x (`BLENDER_EEVEE_NEXT`) and Blender 5.x (`BLENDER_EEVEE`)."""
    for candidate in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            scene.render.engine = candidate
            return candidate
        except (AttributeError, RuntimeError, TypeError):
            continue
    return str(scene.render.engine)


def configure_npr_color_management(
    bpy_mod: Any,
    scene: Any,
    style_profile: str = "ghibli_cel_2d",
    exposure: float = 0.0,
) -> None:
    """Configure crisp, vibrant Standard color management for 2D/2.5D/Cel styles."""
    if style_profile not in ("ghibli_cel_2d", "anime_modern_cel", "hybrid_25d_storybook"):
        return
    try:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = float(exposure)
    except Exception:
        pass
    if hasattr(scene, "eevee"):
        ee = scene.eevee
        for attr, val in (
            ("use_shadows", True),
            ("use_volumetric_shadows", False),
            ("use_fast_gi", False),
            ("taa_render_samples", 16),
        ):
            if hasattr(ee, attr):
                try:
                    setattr(ee, attr, val)
                except Exception:
                    pass


def setup_ghibli_stage_lighting(
    bpy_mod: Any,
    scene: Any,
    preset_id: str = "daylight_clear",
    cam_pos: Tuple[float, float, float] = (0.0, -4.5, 1.25),
    look_at: Tuple[float, float, float] = (0.0, 0.0, 0.9),
) -> Dict[str, Any]:
    """Configure warm luminous sun + soft ambient world for 2.5D watercolor stages (zero murky fog)."""
    from mathutils import Vector  # type: ignore[import-not-found]

    palette: Dict[str, Tuple[Tuple[float, float, float], float, Tuple[float, float, float, float], float]] = {
        "golden_hour": ((1.0, 0.84, 0.62), 3.4, (0.96, 0.86, 0.72, 1.0), 0.42),
        "night_rain": ((0.64, 0.78, 1.0), 2.4, (0.18, 0.24, 0.36, 1.0), 0.32),
        "interior_lantern": ((1.0, 0.82, 0.60), 2.8, (0.36, 0.28, 0.24, 1.0), 0.34),
    }
    sun_col, sun_e, world_col, world_e = palette.get(
        preset_id,
        ((1.0, 0.96, 0.88), 3.2, (0.94, 0.95, 0.98, 1.0), 0.45),
    )

    if scene.world is None:
        scene.world = bpy_mod.data.worlds.new(f"World_NPR_{preset_id}")
    nt = scene.world.node_tree
    if nt is not None:
        nt.nodes.clear()
        out_w = nt.nodes.new("ShaderNodeOutputWorld")
        bg = nt.nodes.new("ShaderNodeBackground")
        bg.inputs["Color"].default_value = world_col
        bg.inputs["Strength"].default_value = world_e
        nt.links.new(bg.outputs["Background"], out_w.inputs["Surface"])

    # Clean upper front-left key sun so character cel-shading splits crisply & casts floor shadow
    sun_data = bpy_mod.data.lights.new("NPR_GhibliSun", type="SUN")
    sun_data.energy = sun_e
    sun_data.color = sun_col
    sun_data.angle = math.radians(4.5)
    sun_obj = bpy_mod.data.objects.new("NPR_GhibliSun", sun_data)
    sun_dir = Vector((0.55, 0.45, -0.70)).normalized()
    sun_obj.rotation_euler = sun_dir.to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(sun_obj)

    # Gentle warm bounce fill from opposite front side so shadow side retains rich Ghibli warmth
    fill_data = bpy_mod.data.lights.new("NPR_SoftFill", type="AREA")
    fill_data.energy = 18.0
    fill_data.color = (1.0, 0.94, 0.86)
    fill_data.size = 4.0
    if hasattr(fill_data, "use_shadow"):
        fill_data.use_shadow = False
    fill_obj = bpy_mod.data.objects.new("NPR_SoftFill", fill_data)
    fill_obj.location = (2.6, -3.2, 1.8)
    aim_v = Vector(look_at) - fill_obj.location
    fill_obj.rotation_euler = aim_v.to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(fill_obj)

    return {"mode": "ghibli_stage_25d", "preset": preset_id, "sun_energy": sun_e}


def _find_first_material_image(mat: Any) -> Any:
    if mat is None or not getattr(mat, "use_nodes", False) or mat.node_tree is None:
        return None
    for n in mat.node_tree.nodes:
        if getattr(n, "type", "") == "TEX_IMAGE" and getattr(n, "image", None) is not None:
            return n.image
    return None


def classify_vrm_material_role(mat_name: str) -> str:
    low = (mat_name or "").lower()
    if any(k in low for k in ("highlight", "eyeextra", "eyeline", "eyelash", "facebrow", "brow", "mouth", "eyeiris", "eyewhite", "eye")):
        return "eye_unlit"
    if any(k in low for k in ("face_00_skin", "face_skin", "faceskin")):
        return "face_skin"
    if "skin" in low or "body" in low:
        return "skin"
    if "hair" in low:
        return "hair"
    return "cloth"


def apply_anime_cel_v2_material(
    bpy_mod: Any,
    mat: Any,
    role: Optional[str] = None,
) -> Any:
    """Upgrade an imported VRM/GLB material to mature shonen Anime Cel v2 shading.

    Preserves existing painted anime textures (eyes, hair strands, clothing folds, skin) while replacing
    plastic PBR shading with crisp 2-tone warm/cool anime cel bands, hair angel-ring speculars, and
    luminous unlit anime eyes. 100% pure stdlib + runtime `bpy`.
    """
    if mat is None:
        return None
    mat.use_nodes = True
    img = _find_first_material_image(mat)
    if img is not None:
        try:
            img.pack()
        except Exception:
            pass
    eff_role = role or classify_vrm_material_role(mat.name)

    if eff_role == "eye_unlit":
        mat["vas_ao_upgraded"] = True
        mat["vas_npr_material"] = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emis = nt.nodes.new("ShaderNodeEmission")
        emis.inputs["Strength"].default_value = 1.05
        if img is not None:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = img
            nt.links.new(tex.outputs["Color"], emis.inputs["Color"])
            use_alpha = any(k in mat.name.lower() for k in ("eyelash", "eyeline", "brow", "highlight", "extra"))
            if use_alpha:
                if hasattr(mat, "surface_render_method"):
                    try:
                        mat.surface_render_method = "DITHERED"
                    except Exception:
                        pass
                transp = nt.nodes.new("ShaderNodeBsdfTransparent")
                mix_a = nt.nodes.new("ShaderNodeMixShader")
                nt.links.new(tex.outputs["Alpha"], mix_a.inputs["Fac"])
                nt.links.new(transp.outputs["BSDF"], mix_a.inputs[1])
                nt.links.new(emis.outputs["Emission"], mix_a.inputs[2])
                nt.links.new(mix_a.outputs["Shader"], out.inputs["Surface"])
            else:
                nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
        else:
            emis.inputs["Color"].default_value = (0.95, 0.95, 0.98, 1.0)
            nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
        return mat

    # Role-specific anime shadow & rim tuning (warm skin shadows, cool blue-violet cloth/hair shadows)
    if eff_role == "face_skin":
        sh_tint = (0.86, 0.72, 0.72, 1.0)
        hi_tint = (1.05, 1.02, 0.98, 1.0)
        rim_s = 0.22
        thresh = 0.36
    elif eff_role == "skin":
        sh_tint = (0.82, 0.68, 0.70, 1.0)
        hi_tint = (1.05, 1.02, 0.96, 1.0)
        rim_s = 0.20
        thresh = 0.38
    elif eff_role == "hair":
        sh_tint = (0.56, 0.60, 0.78, 1.0)
        hi_tint = (1.28, 1.24, 1.32, 1.0)
        rim_s = 0.34
        thresh = 0.42
    else:
        sh_tint = (0.52, 0.56, 0.76, 1.0)
        hi_tint = (1.12, 1.08, 0.98, 1.0)
        rim_s = 0.28
        thresh = 0.40

    use_alpha_hair = eff_role == "hair"
    base_src: Any = img if img is not None else (0.22, 0.24, 0.30, 1.0)
    return apply_ghibli_cel_shader(
        bpy_mod,
        mat,
        base_tex_or_rgba=base_src,
        shadow_tint=sh_tint,
        highlight_tint=hi_tint,
        rim_strength=rim_s,
        shadow_threshold=thresh,
        use_alpha=use_alpha_hair,
    )


def apply_anime_face_normal_transfer(
    bpy_mod: Any,
    face_obj: Any,
    arm_obj: Optional[Any] = None,
    head_bone_name: str = "head",
    target_collection: Optional[Any] = None,
) -> Optional[Any]:
    """Attach radial spherical Normal Transfer (`DATA_TRANSFER`) to an anime Face mesh.

    Eliminates jagged 3D nose/cheek shadows and produces razor-clean Naruto/Guilty-Gear cel face splits!
    """
    import bmesh  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]

    if face_obj is None or getattr(face_obj, "type", None) != "MESH" or face_obj.data is None:
        return None
    if face_obj.modifiers.get("AnimeFaceNormalTransfer") is not None:
        return face_obj.modifiers["AnimeFaceNormalTransfer"]

    # Compute center of face bounding box in object space
    bb = [Vector(c) for c in face_obj.bound_box]
    center = sum(bb, Vector((0.0, 0.0, 0.0))) / float(max(1, len(bb)))
    # Shift slightly forward/down to match anime cheekbone sphere curvature
    center.y -= 0.015
    radius = max(0.11, max(face_obj.dimensions) * 0.62)

    proxy_mesh = bpy_mod.data.meshes.new(f"{face_obj.name}_NormalSphereMesh")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=radius)
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(proxy_mesh)
    bm.free()

    proxy_obj = bpy_mod.data.objects.new(f"{face_obj.name}_NormalSphere", proxy_mesh)
    proxy_obj.location = center
    proxy_obj.hide_render = True
    proxy_obj.hide_viewport = True
    proxy_obj["semantic_role"] = "normal_transfer_proxy"

    col = target_collection or bpy_mod.context.scene.collection
    col.objects.link(proxy_obj)
    if arm_obj is not None and head_bone_name in arm_obj.data.bones:
        b_ref = arm_obj.data.bones[head_bone_name]
        proxy_obj.parent = arm_obj
        proxy_obj.parent_type = "BONE"
        proxy_obj.parent_bone = head_bone_name
        proxy_obj.matrix_parent_inverse = b_ref.matrix_local.to_3x3().inverted().to_4x4()
        # Offset relative to head bone head_local
        proxy_obj.location = center - b_ref.head_local
    else:
        proxy_obj.parent = face_obj

    mod = face_obj.modifiers.new(name="AnimeFaceNormalTransfer", type="DATA_TRANSFER")
    mod.object = proxy_obj
    mod.use_loop_data = True
    mod.data_types_loops = {"CUSTOM_NORMAL"}
    mod.loop_mapping = "POLYINTERP_NEAREST"
    mod.mix_factor = 0.88
    return mod


def attach_anime_lineart_rig(
    bpy_mod: Any,
    scene: Any,
    target_objects: Sequence[Any],
    cam_obj: Any,
    ink_rgba: Tuple[float, float, float, float] = (0.06, 0.05, 0.09, 1.0),
    line_radius: float = 0.0042,
    crease_deg: float = 135.0,
    name: str = "Anime_GPv3_LineArt",
) -> Optional[Any]:
    """Attach Blender 5.3 Grease Pencil v3 `LINEART` rig for crisp inner+outer hand-inked anime lines."""
    valid_objs = [o for o in target_objects if o is not None and getattr(o, "type", None) == "MESH"]
    if not valid_objs or cam_obj is None:
        return None
    if not hasattr(bpy_mod.data, "grease_pencils"):
        return None

    col_name = f"{name}_Targets"
    la_col = bpy_mod.data.collections.get(col_name)
    if la_col is None:
        la_col = bpy_mod.data.collections.new(col_name)
        scene.collection.children.link(la_col)
    for o in valid_objs:
        if o.name not in la_col.objects:
            la_col.objects.link(o)

    gp_data = bpy_mod.data.grease_pencils.new(name)
    layer = gp_data.layers.new("Lines")
    layer.frames.new(1)
    gp_mat = bpy_mod.data.materials.new(f"{name}_InkMat")
    bpy_mod.data.materials.create_gpencil_data(gp_mat)
    gp_mat.grease_pencil.color = _norm_rgba(ink_rgba)
    gp_data.materials.append(gp_mat)

    gp_obj = bpy_mod.data.objects.new(name, gp_data)
    gp_obj["semantic_role"] = "anime_lineart"
    scene.collection.objects.link(gp_obj)

    mod = gp_obj.modifiers.new("AnimeLineArt", type="LINEART")
    mod.source_type = "COLLECTION"
    mod.source_collection = la_col
    mod.source_camera = cam_obj
    mod.target_layer = "Lines"
    mod.target_material = gp_mat
    mod.use_contour = True
    mod.use_crease = True
    mod.use_material = False
    mod.use_crease_on_smooth = False
    mod.use_crease_on_sharp = True
    mod.crease_threshold = math.radians(max(145.0, float(crease_deg)))
    mod.radius = min(0.0024, float(line_radius))
    return gp_obj


# Reusable Japanese Anime "Photography" (Compositing) Preset Rack
ANIME_PHOTOGRAPHY_PRESETS: Dict[str, Dict[str, Any]] = {
    "shonen_sakuga": {
        "bloom_threshold": 0.84,
        "bloom_strength": 0.30,
        "bloom_size": 0.65,
        "para_diffusion_strength": 0.14,
        "lift_rgba": (0.96, 0.98, 1.04, 1.0),
        "gamma_rgba": (1.00, 1.00, 1.00, 1.0),
        "gain_rgba": (1.05, 1.01, 0.95, 1.0),
        "dispersion": 0.004,
        "vignette_strength": 0.16,
    },
    "dark_epic_him": {
        "bloom_threshold": 0.72,
        "bloom_strength": 0.38,
        "bloom_size": 0.74,
        "para_diffusion_strength": 0.18,
        "lift_rgba": (0.92, 0.95, 1.06, 1.0),
        "gamma_rgba": (0.97, 0.98, 1.01, 1.0),
        "gain_rgba": (1.06, 0.99, 0.96, 1.0),
        "dispersion": 0.006,
        "vignette_strength": 0.26,
    },
    "ghibli_warm": {
        "bloom_threshold": 0.90,
        "bloom_strength": 0.22,
        "bloom_size": 0.60,
        "para_diffusion_strength": 0.10,
        "lift_rgba": (0.99, 0.99, 1.01, 1.0),
        "gamma_rgba": (1.01, 1.00, 0.98, 1.0),
        "gain_rgba": (1.04, 1.02, 0.95, 1.0),
        "dispersion": 0.0,
        "vignette_strength": 0.08,
    },
    "makoto_shinkai_sky": {
        "bloom_threshold": 0.78,
        "bloom_strength": 0.36,
        "bloom_size": 0.76,
        "para_diffusion_strength": 0.20,
        "lift_rgba": (0.95, 0.99, 1.06, 1.0),
        "gamma_rgba": (1.01, 1.01, 1.02, 1.0),
        "gain_rgba": (1.07, 1.03, 0.97, 1.0),
        "dispersion": 0.003,
        "vignette_strength": 0.12,
    },
}


def setup_anime_camera_dof(
    bpy_mod: Any,
    cam_obj: Any,
    focus_target_pos: Sequence[float],
    *,
    photography_preset: str = "shonen_sakuga",
    fstop_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Enable automatic cinematic anime bokeh Depth-of-Field focused on the active speaker/hero."""
    if cam_obj is None or getattr(cam_obj, "data", None) is None:
        return {"enabled": False}
    cam_loc = cam_obj.location
    dx = float(focus_target_pos[0]) - float(cam_loc[0])
    dy = float(focus_target_pos[1]) - float(cam_loc[1])
    dz = float(focus_target_pos[2]) - float(cam_loc[2])
    dist = max(0.35, math.sqrt(dx * dx + dy * dy + dz * dz))

    if fstop_override is not None and fstop_override > 0.5:
        fstop = float(fstop_override)
    elif dist < 2.4:
        fstop = 2.0  # Intimate anime portrait bokeh
    elif dist < 5.5:
        fstop = 3.5  # Medium shot gentle background separation
    else:
        fstop = 6.3  # Wide establishing shot keeps background readable

    if photography_preset == "dark_epic_him":
        fstop = max(1.6, fstop * 0.88)

    dof = cam_obj.data.dof
    dof.use_dof = True
    dof.focus_distance = round(dist, 3)
    dof.aperture_fstop = round(fstop, 2)
    if hasattr(dof, "aperture_blades"):
        dof.aperture_blades = 6
    if hasattr(dof, "aperture_ratio"):
        dof.aperture_ratio = 1.0
    return {"enabled": True, "focus_distance_m": round(dist, 3), "fstop": round(fstop, 2)}


def setup_anime_compositor(
    bpy_mod: Any,
    scene: Any,
    style_profile: str = "anime_modern_cel",
    bloom_threshold: Optional[float] = None,
    bloom_strength: Optional[float] = None,
    photography_preset: str = "",
) -> Optional[Any]:
    """Configure Blender 5.3 CompositorNodeTree with full Japanese anime 'Photography' rack.

    Stages (reusable across ALL 3D Voxel, 3D VRM Anime, and 2.5D shots):
    1. Primary Specular Bloom + Secondary Soft Para-Diffusion Glow
    2. Theatrical Warm/Cool Lift-Gamma-Gain Color Grading
    3. Subtle Edge Optical Chromatic Dispersion (preset-driven)
    4. Soft Film Vignette framing
    """
    eff_preset = (photography_preset or "").strip().lower()
    if not eff_preset:
        if style_profile == "ghibli_cel_2d":
            eff_preset = "ghibli_warm"
        elif style_profile == "anime_modern_cel":
            eff_preset = "shonen_sakuga"
        else:
            return None
    spec = ANIME_PHOTOGRAPHY_PRESETS.get(eff_preset, ANIME_PHOTOGRAPHY_PRESETS["shonen_sakuga"])
    eff_thresh = float(bloom_threshold) if bloom_threshold is not None else float(spec["bloom_threshold"])
    eff_strength = float(bloom_strength) if bloom_strength is not None else float(spec["bloom_strength"])

    try:
        ng = bpy_mod.data.node_groups.new(f"AnimePhoto_{eff_preset}", "CompositorNodeTree")
        ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        rl = ng.nodes.new("CompositorNodeRLayers")
        out = ng.nodes.new("NodeGroupOutput")
        cur_socket = rl.outputs["Image"]

        # Stage 1A: Primary Specular Bloom
        gl = ng.nodes.new("CompositorNodeGlare")
        for type_cand in ("Bloom", "Fog Glow"):
            try:
                gl.inputs["Type"].default_value = type_cand
                break
            except Exception:
                continue
        for k, v in (("Threshold", eff_thresh), ("Strength", eff_strength), ("Size", float(spec["bloom_size"]))):
            if k in gl.inputs:
                try:
                    gl.inputs[k].default_value = v
                except Exception:
                    pass
        ng.links.new(cur_socket, gl.inputs["Image"])
        cur_socket = gl.outputs["Image"]

        # Stage 1B: Secondary Soft Para-Diffusion (Japanese anime "Para" soft-focus glow)
        para_str = float(spec.get("para_diffusion_strength", 0.0))
        if para_str > 0.01:
            try:
                gl2 = ng.nodes.new("CompositorNodeGlare")
                for type_cand in ("Fog Glow", "Bloom"):
                    try:
                        gl2.inputs["Type"].default_value = type_cand
                        break
                    except Exception:
                        continue
                for k, v in (("Threshold", max(0.35, eff_thresh - 0.30)), ("Strength", para_str), ("Size", 0.85)):
                    if k in gl2.inputs:
                        try:
                            gl2.inputs[k].default_value = v
                        except Exception:
                            pass
                ng.links.new(cur_socket, gl2.inputs["Image"])
                cur_socket = gl2.outputs["Image"]
            except Exception:
                pass

        # Stage 2: Theatrical Anime Lift / Gamma / Gain Color Grade
        cb = ng.nodes.new("CompositorNodeColorBalance")
        if "Type" in cb.inputs:
            try:
                cb.inputs["Type"].default_value = "Lift/Gamma/Gain"
            except Exception:
                pass
        if len(cb.inputs) >= 9:
            try:
                cb.inputs[4].default_value = spec["lift_rgba"]
                cb.inputs[6].default_value = spec["gamma_rgba"]
                cb.inputs[8].default_value = spec["gain_rgba"]
            except Exception:
                pass
        ng.links.new(cur_socket, cb.inputs["Image"])
        cur_socket = cb.outputs["Image"]

        # Stage 3: Subtle Edge Chromatic Dispersion (optical anime camera lens character)
        disp = float(spec.get("dispersion", 0.0))
        if disp > 0.0005:
            try:
                ld = ng.nodes.new("CompositorNodeLensdist")
                for k, v in (("Dispersion", disp), ("Distortion", 0.0), ("Fit", True)):
                    if k in ld.inputs:
                        try:
                            ld.inputs[k].default_value = v
                        except Exception:
                            pass
                ng.links.new(cur_socket, ld.inputs["Image"])
                cur_socket = ld.outputs["Image"]
            except Exception:
                pass

        # Stage 4: Soft Optical Edge Vignette
        vig_str = float(spec.get("vignette_strength", 0.0))
        if vig_str > 0.01:
            try:
                mask = ng.nodes.new("CompositorNodeEllipseMask")
                for attr, val in (("width", 0.82), ("height", 0.82)):
                    if hasattr(mask, attr):
                        setattr(mask, attr, val)
                blur = ng.nodes.new("CompositorNodeBlur")
                for k, v in (("Size", (220, 220)), ("Relative", False)):
                    if k in blur.inputs:
                        try:
                            blur.inputs[k].default_value = v
                        except Exception:
                            pass
                if hasattr(blur, "size_x"):
                    blur.size_x = 220
                    blur.size_y = 220
                mix = ng.nodes.new("ShaderNodeMix")
                mix.data_type = "RGBA"
                mix.blend_type = "MULTIPLY"
                mix.inputs[0].default_value = vig_str
                ng.links.new(mask.outputs[0], blur.inputs[0])
                ng.links.new(cur_socket, mix.inputs[6])
                ng.links.new(blur.outputs[0], mix.inputs[7])
                cur_socket = mix.outputs[2]
            except Exception:
                pass

        ng.links.new(cur_socket, out.inputs["Image"])
        scene.compositing_node_group = ng
        return ng
    except Exception:
        return None


def setup_anime_cinema_lighting(
    bpy_mod: Any,
    scene: Any,
    preset_id: str = "golden_hour",
    cam_pos: Tuple[float, float, float] = (0.0, -3.5, 1.35),
    look_at: Tuple[float, float, float] = (0.0, 0.0, 1.25),
) -> Dict[str, Any]:
    """Configure dramatic 3-point theatrical anime lighting (angled key sun + cool sky fill + warm rim)."""
    from mathutils import Vector  # type: ignore[import-not-found]

    palettes = {
        "golden_hour": ((1.0, 0.80, 0.54), 3.8, (0.58, 0.72, 0.98, 1.0), 0.55, (1.0, 0.86, 0.52), 2.4),
        "daylight_clear": ((1.0, 0.96, 0.88), 3.6, (0.64, 0.82, 1.0, 1.0), 0.60, (1.0, 0.95, 0.85), 2.0),
        "night_rain": ((0.62, 0.78, 1.0), 2.8, (0.14, 0.22, 0.38, 1.0), 0.42, (0.72, 0.88, 1.0), 2.8),
        "epic_godrays": ((1.0, 0.76, 0.46), 4.2, (0.48, 0.62, 0.92, 1.0), 0.50, (1.0, 0.82, 0.44), 3.0),
    }
    key_col, key_e, world_col, world_e, rim_col, rim_e = palettes.get(preset_id, palettes["golden_hour"])

    if scene.world is None:
        scene.world = bpy_mod.data.worlds.new(f"World_Anime_{preset_id}")
    nt = scene.world.node_tree
    if nt is not None:
        nt.nodes.clear()
        out_w = nt.nodes.new("ShaderNodeOutputWorld")
        bg = nt.nodes.new("ShaderNodeBackground")
        bg.inputs["Color"].default_value = world_col
        bg.inputs["Strength"].default_value = world_e
        nt.links.new(bg.outputs["Background"], out_w.inputs["Surface"])

    # 1. Crisp dramatic side-front Key Sun (creates iconic 60/40 anime cel shadow split!)
    sun_d = bpy_mod.data.lights.new("Anime_KeySun", type="SUN")
    sun_d.energy = key_e
    sun_d.color = key_col
    sun_d.angle = math.radians(1.8)
    sun_o = bpy_mod.data.objects.new("Anime_KeySun", sun_d)
    sun_o.rotation_euler = Vector((0.68, 0.42, -0.60)).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(sun_o)

    # 2. Dramatic Back-Rim Sun (makes anime hair & shoulders glow against forest shadows!)
    rim_d = bpy_mod.data.lights.new("Anime_RimSun", type="SUN")
    rim_d.energy = rim_e
    rim_d.color = rim_col
    rim_d.angle = math.radians(3.0)
    if hasattr(rim_d, "use_shadow"):
        rim_d.use_shadow = False
    rim_o = bpy_mod.data.objects.new("Anime_RimSun", rim_d)
    rim_o.rotation_euler = Vector((-0.55, -0.75, -0.36)).normalized().to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(rim_o)

    return {"mode": "anime_cinema_3d", "preset": preset_id, "key_energy": key_e, "rim_energy": rim_e}

