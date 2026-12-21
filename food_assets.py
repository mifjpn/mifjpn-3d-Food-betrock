from pathlib import Path
import numpy as np
from PIL import Image

from food_solver import fbm_2d, height_to_normal_dx, save_pbr_triplet, write_json_nobom

FOOD_SPECS = [
    ("apple",                  "apple",                 "round_fruit",  (0.84, 0.16, 0.14), (0.24, 0.58, 0.18),   0,   0,  54, 101),
    ("golden_apple",           "apple_golden",          "round_fruit",  (0.96, 0.78, 0.18), (0.86, 0.62, 0.14), 235,  45,  32, 131),
    ("enchanted_golden_apple", "apple_golden",          "round_fruit",  (0.98, 0.82, 0.28), (0.78, 0.44, 0.94), 240, 135,  26, 157),
    ("bread",                  "bread",                 "loaf",         (0.78, 0.52, 0.22), (0.92, 0.76, 0.44),   0,   0, 182, 181),
    ("cooked_beef",            "beef_cooked",           "steak_slab",   (0.46, 0.22, 0.12), (0.64, 0.34, 0.18),   0,   0,  86, 211),
    ("cooked_porkchop",        "porkchop_cooked",       "steak_slab",   (0.78, 0.54, 0.34), (0.90, 0.72, 0.52),   0,   0,  88, 239),
    ("cooked_chicken",         "chicken_cooked",        "roast_leg",    (0.76, 0.46, 0.20), (0.92, 0.86, 0.74),   0,   0,  82, 269),
    ("cooked_mutton",          "mutton_cooked",         "steak_slab",   (0.56, 0.26, 0.16), (0.84, 0.68, 0.56),   0,   0,  90, 293),
    ("carrot",                 "carrot",                "taper_root",   (0.94, 0.46, 0.10), (0.22, 0.64, 0.18),   0,   0, 138, 317),
    ("golden_carrot",          "carrot_golden",         "taper_root",   (0.96, 0.76, 0.16), (0.48, 0.86, 0.32), 235,  55,  34, 349),
    ("baked_potato",           "potato_baked",          "loaf",         (0.72, 0.48, 0.22), (0.96, 0.86, 0.48),   0,   0, 164, 379),
    ("melon_slice",            "melon",                 "wedge",        (0.90, 0.22, 0.24), (0.24, 0.66, 0.20),   0,   0,  64, 409),
    ("mushroom_stew",          "mushroom_stew",         "stew_bowl",    (0.44, 0.26, 0.13), (0.76, 0.54, 0.36),   0,   0,  74, 439),
    ("sweet_berries",          "sweet_berries",         "berry_cluster",(0.80, 0.12, 0.18), (0.18, 0.54, 0.20),   0,  22,  58, 467),
    ("glow_berries",           "glow_berries",          "berry_cluster",(0.98, 0.72, 0.16), (0.30, 0.72, 0.24),   0, 225,  44, 499),
    ("pumpkin_pie",            "pumpkin_pie",           "wedge",        (0.84, 0.46, 0.14), (0.74, 0.52, 0.26),   0,   0, 152, 523),
]

def synthesize_food_2d_pbr(profile: str, c_main, c_acc, metal_val: int, em_val: int, rough_val: int, seed: int, res: int = 128):
    ux = np.linspace(-1.0, 1.0, res, dtype=np.float32)
    vy = np.linspace(-1.0, 1.0, res, dtype=np.float32)
    yy, xx = np.meshgrid(vy, ux, indexing="ij")

    jit_x = (fbm_2d(xx * 9.0 + 2.0, yy * 9.0, octaves=4, seed=seed) - 0.5) * 0.045
    jit_y = (fbm_2d(xx * 9.0, yy * 9.0 + 4.0, octaves=4, seed=seed + 13) - 0.5) * 0.045
    px, py = xx + jit_x, yy + jit_y

    tex_n = fbm_2d(px * 16.0 + 5.0, py * 16.0 + 5.0, octaves=5, seed=seed + 31)
    fine_n = fbm_2d(px * 38.0, py * 38.0, octaves=3, seed=seed + 59)
    cm = np.array(c_main, dtype=np.float32)
    ca = np.array(c_acc, dtype=np.float32)

    rgb = np.zeros((res, res, 3), dtype=np.float32)
    mask = np.zeros((res, res), dtype=bool)
    height = np.zeros((res, res), dtype=np.float32)
    metal = np.zeros((res, res), dtype=np.uint8)
    emissive = np.zeros((res, res), dtype=np.uint8)
    rough = np.full((res, res), rough_val, dtype=np.uint8)

    if profile == "round_fruit":
        ay = py - 0.10 + 0.12 * np.exp(-((px / 0.28) ** 2))
        d = (px / 0.62) ** 2 + (ay / 0.58) ** 2
        in_body = d <= 1.0
        dome = np.sqrt(np.clip(1.0 - d, 0.0, 1.0))
        in_stem = (np.abs(px - 0.03) <= 0.048) & (py >= -0.78) & (py <= -0.38)
        lx, ly = px - 0.22, py + 0.60
        lr = ((lx * 0.8 - ly * 0.6) / 0.22) ** 2 + ((lx * 0.6 + ly * 0.8) / 0.10) ** 2
        in_leaf = lr <= 1.0
        mask = in_body | in_stem | in_leaf

        spec = np.exp(-(((px + 0.24) ** 2 + (py + 0.12) ** 2)) / 0.045) * 0.55
        b_col = cm * (0.58 + 0.52 * dome[..., None] + 0.16 * (tex_n[..., None] - 0.5)) + spec[..., None]
        rgb = np.where(in_body[..., None], np.clip(b_col, 0.0, 1.0), rgb)
        rgb = np.where(in_stem[..., None], np.array([0.36, 0.22, 0.11], np.float32), rgb)
        rgb = np.where(in_leaf[..., None], ca * (0.75 + 0.35 * tex_n[..., None]), rgb)
        height = np.where(in_body, 0.32 + dome * 0.60 + fine_n * 0.05, np.where(in_leaf, 0.55, np.where(in_stem, 0.48, 0.0)))
        metal = np.where(in_body, metal_val, 0).astype(np.uint8)
        emissive = np.where(in_body, em_val, 0).astype(np.uint8)

    elif profile == "loaf":
        rx = px * 0.82 + py * 0.57
        ry = -px * 0.57 + py * 0.82
        d = (np.abs(rx) / 0.74) ** 2.5 + (np.abs(ry) / 0.44) ** 2.5
        in_body = d <= 1.0
        dome = np.sqrt(np.clip(1.0 - np.minimum(d, 1.0), 0.0, 1.0))
        scores = np.exp(-((np.sin(rx * 13.5 + 0.4)) ** 2) / 0.08) * ((np.abs(ry) < 0.26) & (np.abs(rx) < 0.52)).astype(np.float32)
        mask = in_body
        b_col = cm * (0.62 + 0.48 * dome[..., None] + 0.22 * (tex_n[..., None] - 0.5))
        b_col = b_col * (1.0 - scores[..., None] * 0.45) + ca * (scores[..., None] * 0.65)
        rgb = np.where(in_body[..., None], np.clip(b_col, 0.0, 1.0), rgb)
        height = np.where(in_body, 0.35 + dome * 0.52 - scores * 0.14 + fine_n * 0.10, 0.0)

    elif profile == "steak_slab":
        rx = px * 0.78 - py * 0.62
        ry = px * 0.62 + py * 0.78
        d = (np.abs(rx) / 0.70) ** 2.8 + (np.abs(ry + 0.08 * np.sin(rx * 3.5)) / 0.48) ** 2.6
        in_body = d <= 1.0
        rim = (d > 0.70) & in_body
        dome = np.sqrt(np.clip(1.0 - np.minimum(d, 1.0), 0.0, 1.0))
        grill = np.clip(np.sin((rx + ry) * 18.0), 0.0, 1.0) ** 4.0
        glaze = np.exp(-(((px + 0.18) ** 2 + (py + 0.16) ** 2)) / 0.08) * 0.32
        mask = in_body
        b_col = cm * (0.66 + 0.45 * dome[..., None] + 0.26 * (tex_n[..., None] - 0.5))
        b_col = np.where(rim[..., None], ca * (0.72 + 0.35 * tex_n[..., None]), b_col)
        b_col = b_col * (1.0 - grill[..., None] * 0.42) + glaze[..., None]
        rgb = np.where(in_body[..., None], np.clip(b_col, 0.0, 1.0), rgb)
        height = np.where(in_body, 0.38 + dome * 0.46 - grill * 0.10 + fine_n * 0.09, 0.0)

    elif profile == "roast_leg":
        rx = px * 0.72 + py * 0.69
        ry = -px * 0.69 + py * 0.72
        d_meat = ((rx + 0.18) / 0.50) ** 2 + (ry / 0.38) ** 2
        in_meat = d_meat <= 1.0
        in_bone = (rx >= 0.20) & (rx <= 0.72) & (np.abs(ry) <= 0.11 + 0.06 * np.maximum(rx - 0.55, 0.0) * 6.0)
        mask = in_meat | in_bone
        dome = np.sqrt(np.clip(1.0 - np.minimum(d_meat, 1.0), 0.0, 1.0))
        glaze = np.exp(-(((px + 0.20) ** 2 + (py + 0.15) ** 2)) / 0.06) * 0.38
        m_col = cm * (0.64 + 0.48 * dome[..., None] + 0.22 * (tex_n[..., None] - 0.5)) + glaze[..., None]
        rgb = np.where(in_bone[..., None], ca * (0.80 + 0.22 * fine_n[..., None]), rgb)
        rgb = np.where(in_meat[..., None], np.clip(m_col, 0.0, 1.0), rgb)
        height = np.where(in_meat, 0.40 + dome * 0.52 + fine_n * 0.06, np.where(in_bone, 0.48, 0.0))

    elif profile == "taper_root":
        rx = px * 0.707 - py * 0.707
        ry = px * 0.707 + py * 0.707
        t = (rx + 0.62) / 1.10
        half_w = 0.06 + 0.22 * np.clip(t, 0.0, 1.0) ** 0.85
        in_root = (t >= 0.0) & (t <= 1.0) & (np.abs(ry) <= half_w)
        cyl = np.sqrt(np.clip(1.0 - (ry / np.maximum(half_w, 1e-4)) ** 2, 0.0, 1.0))
        rings = 0.5 + 0.5 * np.sin(rx * 36.0)
        in_leaf = (t > 0.94) & (t <= 1.32) & (np.abs(ry) <= 0.28 * (1.35 - t) * 2.4)
        mask = in_root | in_leaf
        r_col = cm * (0.62 + 0.48 * cyl[..., None]) * (0.88 + 0.18 * rings[..., None])
        rgb = np.where(in_leaf[..., None], ca * (0.72 + 0.35 * tex_n[..., None]), rgb)
        rgb = np.where(in_root[..., None], np.clip(r_col, 0.0, 1.0), rgb)
        height = np.where(in_root, 0.36 + cyl * 0.52 + rings * 0.06, np.where(in_leaf, 0.44, 0.0))
        metal = np.where(in_root, metal_val, 0).astype(np.uint8)
        emissive = np.where(in_root, em_val, 0).astype(np.uint8)

    elif profile == "wedge":
        rad = np.sqrt(px * px + (py + 0.18) ** 2)
        in_arc = (rad <= 0.78) & (py >= -0.22 - 0.22 * px)
        in_rind = in_arc & (rad >= 0.64)
        in_flesh = in_arc & (~in_rind)
        seeds = (fine_n > 0.74) & (rad < 0.52) & in_flesh
        mask = in_arc
        dome = np.clip(1.0 - rad / 0.82, 0.0, 1.0)
        f_col = cm * (0.72 + 0.36 * dome[..., None] + 0.20 * (tex_n[..., None] - 0.5))
        if seed == 409:
            f_col = np.where(seeds[..., None], np.array([0.12, 0.09, 0.07], np.float32), f_col)
        rgb = np.where(in_rind[..., None], ca * (0.74 + 0.34 * tex_n[..., None]), rgb)
        rgb = np.where(in_flesh[..., None], np.clip(f_col, 0.0, 1.0), rgb)
        height = np.where(in_rind, 0.62, np.where(in_flesh, 0.45 + dome * 0.35 + fine_n * 0.07, 0.0))

    elif profile == "stew_bowl":
        d_bowl = (px / 0.72) ** 2 + ((py - 0.18) / 0.48) ** 2
        in_bowl = (d_bowl <= 1.0) & (py >= -0.10)
        d_top = (px / 0.64) ** 2 + ((py + 0.06) / 0.26) ** 2
        in_stew = d_top <= 1.0
        in_rim = ((px / 0.70) ** 2 + ((py + 0.06) / 0.30) ** 2 <= 1.0) & (~in_stew)
        mask = in_bowl | in_rim | in_stew
        cyl = np.sqrt(np.clip(1.0 - (px / 0.72) ** 2, 0.0, 1.0))
        wood = cm * (0.62 + 0.48 * cyl[..., None] + 0.20 * (tex_n[..., None] - 0.5))
        chunks = tex_n > 0.58
        stew_c = ca * (0.78 + 0.32 * tex_n[..., None])
        stew_c = np.where(chunks[..., None], np.array([0.84, 0.32, 0.24], np.float32), stew_c)
        rgb = np.where((in_bowl | in_rim)[..., None], np.clip(wood, 0.0, 1.0), rgb)
        rgb = np.where(in_stew[..., None], np.clip(stew_c, 0.0, 1.0), rgb)
        height = np.where(in_stew, 0.62 + fine_n * 0.06, np.where(in_rim, 0.78, np.where(in_bowl, 0.35 + cyl * 0.45, 0.0)))
        rough = np.where(in_stew, 28, 178).astype(np.uint8)

    else:
        centers = [(-0.24, 0.16, 0.30), (0.24, 0.18, 0.29), (0.0, -0.14, 0.31)]
        in_b = np.zeros((res, res), dtype=bool)
        b_dome = np.zeros((res, res), dtype=np.float32)
        for bx, by, br in centers:
            bd = ((px - bx) / br) ** 2 + ((py - by) / br) ** 2
            here = bd <= 1.0
            in_b = in_b | here
            b_dome = np.maximum(b_dome, np.where(here, np.sqrt(np.clip(1.0 - bd, 0.0, 1.0)), 0.0))
        in_leaf = ((px / 0.48) ** 2 + ((py + 0.50) / 0.20) ** 2 <= 1.0) & (~in_b)
        mask = in_b | in_leaf
        spec = np.power(b_dome, 4.0) * 0.45
        rgb = np.where(in_leaf[..., None], ca * (0.72 + 0.36 * tex_n[..., None]), rgb)
        rgb = np.where(in_b[..., None], np.clip(cm * (0.58 + 0.52 * b_dome[..., None]) + spec[..., None], 0.0, 1.0), rgb)
        height = np.where(in_b, 0.36 + b_dome * 0.58, np.where(in_leaf, 0.48, 0.0))
        emissive = np.where(in_b, em_val, 0).astype(np.uint8)

    alpha = np.where(mask, 255, 0).astype(np.uint8)
    rgba = np.concatenate([np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), alpha[..., None]], axis=-1)
    norm = height_to_normal_dx(height, strength=3.8)
    mer = np.stack([metal, emissive, rough, np.full((res, res), 255, dtype=np.uint8)], axis=-1)
    return rgba, norm, mer

def synthesize_3d_food_atlas_pbr(out_dir: Path, stem: str, c_main, c_acc, metal_val: int, em_val: int, rough_val: int, seed: int):
    s = 64
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), np.linspace(0.0, 1.0, s, endpoint=False, dtype=np.float32), indexing="ij")
    n1 = fbm_2d(xx * 16.0, yy * 16.0, octaves=4, seed=seed)
    n2 = fbm_2d(xx * 32.0 + 3.1, yy * 32.0, octaves=3, seed=seed + 23)

    cm = np.array(c_main, dtype=np.float32)
    ca = np.array(c_acc, dtype=np.float32)

    tl = (xx < 0.5) & (yy < 0.5)
    tr = (xx >= 0.5) & (yy < 0.5)
    bl = (xx < 0.5) & (yy >= 0.5)
    br = (xx >= 0.5) & (yy >= 0.5)

    rgb = np.zeros((s, s, 3), dtype=np.float32)
    rgb = np.where(tl[..., None], np.clip(cm * (0.74 + 0.42 * n1[..., None]), 0.0, 1.0), rgb)
    rgb = np.where(tr[..., None], np.clip(ca * (0.72 + 0.44 * n1[..., None]), 0.0, 1.0), rgb)
    rgb = np.where(bl[..., None], np.clip((cm * 0.65 + ca * 0.35) * (0.80 + 0.35 * n2[..., None]), 0.0, 1.0), rgb)
    rgb = np.where(br[..., None], np.clip(cm * (0.55 + 0.35 * n2[..., None]), 0.0, 1.0), rgb)

    h = np.where(tl, 0.55 + 0.30 * n1, np.where(tr, 0.50 + 0.28 * n2, np.where(bl, 0.60 + 0.22 * n2, 0.45 + 0.25 * n1)))
    m = np.where(tl | bl, metal_val, 0).astype(np.uint8)
    e = np.where(tl | bl, em_val, 0).astype(np.uint8)
    r = np.where(tl | bl, rough_val, min(220, rough_val + 55)).astype(np.uint8)

    rgba = np.concatenate([np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8), np.full((s, s, 1), 255, dtype=np.uint8)], axis=-1)
    norm = height_to_normal_dx(h, strength=3.5)
    mer = np.stack([m, e, r, np.full((s, s), 255, dtype=np.uint8)], axis=-1)
    save_pbr_triplet(out_dir, stem, rgba, norm, mer)

def build_3d_food_geometries_and_attachables(pack_root: Path):
    models_dir = pack_root / "models" / "entity"
    att_dir = pack_root / "attachables"
    ent_tex_dir = pack_root / "textures" / "entity" / "mifjpn_food"

    geos = {
        "round_fruit": {
            "id": "geometry.mifjpn.food_round_fruit",
            "cubes_main": [
                {"origin": [-2.6, 0.2, -2.6], "size": [5.2, 5.0, 5.2], "uv": [0, 0]},
                {"origin": [-2.1, 5.0, -2.1], "size": [4.2, 0.6, 4.2], "uv": [0, 0]}
            ],
            "cubes_acc": [
                {"origin": [-0.35, 5.3, -0.35], "size": [0.7, 1.5, 0.7], "uv": [32, 32]},
                {"origin": [0.2, 5.8, -0.8], "size": [2.1, 0.4, 1.4], "uv": [32, 0]}
            ]
        },
        "loaf": {
            "id": "geometry.mifjpn.food_loaf",
            "cubes_main": [
                {"origin": [-2.4, 0.0, -4.1], "size": [4.8, 3.2, 8.2], "uv": [0, 0]},
                {"origin": [-2.0, 3.0, -3.5], "size": [4.0, 0.8, 7.0], "uv": [0, 32]}
            ],
            "cubes_acc": []
        },
        "steak_slab": {
            "id": "geometry.mifjpn.food_steak_slab",
            "cubes_main": [
                {"origin": [-3.1, 0.2, -3.8], "size": [6.2, 1.9, 7.6], "uv": [0, 0]},
                {"origin": [-2.3, 1.9, -2.9], "size": [4.6, 0.45, 5.8], "uv": [0, 32]}
            ],
            "cubes_acc": [
                {"origin": [1.4, 0.35, -1.2], "size": [2.0, 1.6, 2.4], "uv": [32, 0]}
            ]
        },
        "roast_leg": {
            "id": "geometry.mifjpn.food_roast_leg",
            "cubes_main": [
                {"origin": [-2.3, 0.4, -3.6], "size": [4.6, 3.8, 5.4], "uv": [0, 0]}
            ],
            "cubes_acc": [
                {"origin": [-0.75, 1.5, 1.6], "size": [1.5, 1.5, 3.6], "uv": [32, 0]},
                {"origin": [-1.25, 1.25, 4.9], "size": [2.5, 2.0, 1.3], "uv": [32, 0]}
            ]
        },
        "taper_root": {
            "id": "geometry.mifjpn.food_taper_root",
            "cubes_main": [
                {"origin": [-1.5, 0.2, -3.8], "size": [3.0, 2.8, 3.6], "uv": [0, 0]},
                {"origin": [-1.1, 0.55, -0.3], "size": [2.2, 2.1, 2.8], "uv": [0, 0]},
                {"origin": [-0.65, 0.9, 2.4], "size": [1.3, 1.3, 2.2], "uv": [0, 32]}
            ],
            "cubes_acc": [
                {"origin": [-1.8, 0.6, -5.4], "size": [3.6, 2.0, 1.7], "uv": [32, 0]}
            ]
        },
        "wedge": {
            "id": "geometry.mifjpn.food_wedge",
            "cubes_main": [
                {"origin": [-1.6, 0.5, -3.4], "size": [3.2, 2.8, 6.2], "uv": [0, 0]},
                {"origin": [-1.3, 3.1, -2.4], "size": [2.6, 1.1, 4.4], "uv": [0, 32]}
            ],
            "cubes_acc": [
                {"origin": [-1.75, 0.0, -3.6], "size": [3.5, 1.1, 6.6], "uv": [32, 0]}
            ]
        },
        "stew_bowl": {
            "id": "geometry.mifjpn.food_stew_bowl",
            "cubes_main": [
                {"origin": [-2.7, 2.3, -2.7], "size": [5.4, 0.8, 5.4], "uv": [0, 32]}
            ],
            "cubes_acc": [
                {"origin": [-2.4, 0.0, -2.4], "size": [4.8, 0.8, 4.8], "uv": [0, 0]},
                {"origin": [-3.3, 0.7, -3.3], "size": [6.6, 2.5, 6.6], "uv": [0, 0]}
            ]
        },
        "berry_cluster": {
            "id": "geometry.mifjpn.food_berry_cluster",
            "cubes_main": [
                {"origin": [-2.2, 0.2, -1.6], "size": [2.5, 2.5, 2.5], "uv": [0, 0]},
                {"origin": [0.1, 0.3, -1.4], "size": [2.4, 2.4, 2.4], "uv": [0, 0]},
                {"origin": [-1.1, 1.4, 0.2], "size": [2.5, 2.5, 2.5], "uv": [0, 32]}
            ],
            "cubes_acc": [
                {"origin": [-2.0, 3.4, -1.2], "size": [4.0, 0.6, 3.2], "uv": [32, 0]}
            ]
        }
    }

    for key, g in geos.items():
        bones = [
            {"name": "root_item", "pivot": [0, 0, 0], "binding": "q.item_slot_to_bone_name(c.item_slot)"},
            {
                "name": "food_body",
                "parent": "root_item",
                "pivot": [0.08, 2.0, -0.06],
                "rotation": [2.5, -3.5, 1.8],
                "cubes": g["cubes_main"]
            }
        ]
        if g["cubes_acc"]:
            bones.append({
                "name": "food_garnish",
                "parent": "food_body",
                "pivot": [-0.05, 3.2, 0.05],
                "rotation": [-1.8, 4.2, -1.5],
                "cubes": g["cubes_acc"]
            })

        write_json_nobom(models_dir / f"mifjpn_food_{key}.geo.json", {
            "format_version": "1.12.0",
            "minecraft:geometry": [{
                "description": {
                    "identifier": g["id"],
                    "texture_width": 64,
                    "texture_height": 64,
                    "visible_bounds_width": 2,
                    "visible_bounds_height": 2,
                    "visible_bounds_offset": [0, 0.25, 0]
                },
                "bones": bones
            }]
        })

    write_json_nobom(pack_root / "animations" / "mifjpn_food_3d.animation.json", {
        "format_version": "1.8.0",
        "animations": {
            "animation.mifjpn.food.first_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [1.8, -2.4, -1.6],
                        "rotation": [14.0, -24.0, -6.0],
                        "scale": 0.85
                    }
                }
            },
            "animation.mifjpn.food.third_person": {
                "loop": True,
                "bones": {
                    "root_item": {
                        "position": [0.0, 1.4, -1.6],
                        "rotation": [72.0, 4.0, 0.0],
                        "scale": 0.76
                    }
                }
            },
            "animation.mifjpn.food.eat_motion": {
                "loop": True,
                "bones": {
                    "food_body": {
                        "position": [
                            "-1.6",
                            "1.2 + math.sin(q.life_time * 920.0) * 0.85",
                            "-0.8"
                        ],
                        "rotation": [
                            "math.sin(q.life_time * 920.0) * 14.0",
                            "8.0",
                            "math.cos(q.life_time * 460.0) * 5.0"
                        ]
                    }
                }
            }
        }
    })

    for item_id, item_stem, prof, cm, ca, mv, ev, rv, seed in FOOD_SPECS:
        atlas_stem = f"food3d_{item_id}"
        synthesize_3d_food_atlas_pbr(ent_tex_dir, atlas_stem, cm, ca, mv, ev, rv, seed + 600)

        mat_enc = "entity_alphatest_glint" if item_id == "enchanted_golden_apple" else "entity_alphatest"
        write_json_nobom(att_dir / f"{item_id}.attachable.json", {
            "format_version": "1.10.0",
            "minecraft:attachable": {
                "description": {
                    "identifier": f"minecraft:{item_id}",
                    "materials": {
                        "default": mat_enc,
                        "enchanted": "entity_alphatest_glint"
                    },
                    "textures": {
                        "default": f"textures/entity/mifjpn_food/{atlas_stem}",
                        "enchanted": "textures/misc/enchanted_item_glint"
                    },
                    "geometry": {
                        "default": geos[prof]["id"]
                    },
                    "animations": {
                        "fp_hold": "animation.mifjpn.food.first_person",
                        "tp_hold": "animation.mifjpn.food.third_person",
                        "eat": "animation.mifjpn.food.eat_motion"
                    },
                    "scripts": {
                        "animate": [
                            {"fp_hold": "c.is_first_person"},
                            {"tp_hold": "!c.is_first_person"},
                            {"eat": "q.is_using_item"}
                        ]
                    },
                    "render_controllers": ["controller.render.default"]
                }
            }
        })

def build_all_food_items_and_icon(pack_root: Path):
    items_dir = pack_root / "textures" / "items"
    done_stems = set()
    for item_id, item_stem, prof, cm, ca, mv, ev, rv, seed in FOOD_SPECS:
        if item_stem in done_stems:
            continue
        done_stems.add(item_stem)
        rgba, norm, mer = synthesize_food_2d_pbr(prof, cm, ca, mv, ev, rv, seed, res=128)
        save_pbr_triplet(items_dir, item_stem, rgba, norm, mer)

    res = 128
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, res, dtype=np.float32), np.linspace(-1.0, 1.0, res, dtype=np.float32), indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)
    bg = (
        np.array([0.11, 0.07, 0.05], np.float32) * (1.0 - np.clip(r * 0.58, 0.0, 0.72))[..., None]
        + np.array([0.46, 0.24, 0.10], np.float32) * np.exp(-(r ** 2) * 2.3)[..., None] * 0.65
    )
    border = ((np.abs(xx) > 0.92) | (np.abs(yy) > 0.92)) & ((np.abs(xx) < 0.97) & (np.abs(yy) < 0.97))
    bg = np.where(border[..., None], np.array([0.92, 0.70, 0.26], np.float32), bg)
    canvas = bg.copy()

    for fname, sz, ox, oy in [
        ("bread.png",        74,  2, 38),
        ("beef_cooked.png",  76, 50, 38),
        ("apple_golden.png", 84, 22, 12),
    ]:
        im = Image.open(items_dir / fname).convert("RGBA").resize((sz, sz), Image.Resampling.LANCZOS)
        sp = np.array(im, dtype=np.float32) / 255.0
        sub = canvas[oy:oy + sz, ox:ox + sz]
        a = sp[..., 3:4]
        canvas[oy:oy + sz, ox:ox + sz] = sub * (1.0 - a) + sp[..., :3] * a

    u8 = np.concatenate([np.clip(np.rint(np.clip(canvas, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8), np.full((res, res, 1), 255, dtype=np.uint8)], axis=-1)
    Image.fromarray(u8, mode="RGBA").save(pack_root / "pack_icon.png", format="PNG", compress_level=5)
