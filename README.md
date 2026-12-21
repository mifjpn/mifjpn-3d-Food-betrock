# Mifjpn 3D Food PBR — Bedrock Edition

![Bedrock](https://img.shields.io/badge/Bedrock_Edition-26.0%2B-0078D4?style=flat-square)
![Engine](https://img.shields.io/badge/min__engine__version-1.26.0-1f6feb?style=flat-square)
![Attachables](https://img.shields.io/badge/3D_Attachables-16_Food_Items-ea580c?style=flat-square)
![Pipeline](https://img.shields.io/badge/RenderDragon-Vibrant_Visuals_PBR-8957e5?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-2ea043?style=flat-square)

Procedural **3D Attachable Handheld Food Geometries, Eating Kinematics & 128x128 Culinary PBR Overlay (`Mifjpn-3D-Food-Bedrock.mcpack`)** engineered for **Minecraft Bedrock Edition 26.0+** (`min_engine_version: 1.26.0`, RenderDragon / Vibrant Visuals).

外部画像や第三者モデルを使用せず、統合版ネイティブの 3D Attachable 食料ジオメトリ全16種（食事中の噛み取りモーション付き）と、焼き目・肉汁グレーズ・24K金リンゴ反射・グロウベリー発光を備えた 128x128 PBR テクスチャ（`_normal` / `_mer`）を `NumPy` + `Pillow` から自動合成する立体食料 PBR パック（MITライセンス）です。

---

## Key Features / 技術仕様

* **16 Native Bedrock 3D Attachable Foods & Active Eating Motion (`attachables/` + `models/entity/*.geo.json`)**
  * Full 3D first-person & third-person handheld meshes across 8 organic micro-jittered culinary profiles, coupled with `q.is_using_item` biting oscillation:
    * `apple`, `golden_apple`, `enchanted_golden_apple`, `bread`, `cooked_beef`, `cooked_porkchop`, `cooked_chicken`, `cooked_mutton`, `carrot`, `golden_carrot`, `baked_potato`, `melon_slice`, `mushroom_stew`, `sweet_berries`, `glow_berries`, and `pumpkin_pie`.
* **128x128 Culinary Glaze, Forged Gold & Bioluminescent PBR (`_normal` + `_mer` + `.texture_set.json`)**
  * DirectX (`-Y`) relief normals for scored artisan bread crusts, seared grill marks, turned stew bowls (`R=28` liquid surface), metallic golden apples/carrots (`M=235..240`), and radiant glow berries (`E=225`).

---

## Architecture / モジュール構成

| Path | Description |
| :--- | :--- |
| **`Mifjpn-3D-Food-Bedrock.mcpack`** | Compiled Bedrock 26.0+ 3D attachable & 128x PBR food overlay |
| `Mifjpn-3D-Food-Bedrock/` | Unpacked 3D `.geo.json`, 16 attachables, eating animations, PBR textures & `pack_icon.png` |
| `food_solver.py` | Noise perturbation, Gaussian kernel & DirectX (`-Y`) normal/MER serializer |
| `food_assets.py` | 8-profile 3D food `.geo.json` builder, 16 attachables, 3D PBR UV atlases, 128x item PBR & `pack_icon.png` |
| `build_food_bedrock.py` | Clean build & `.mcpack` packager |

---

## Installation & Load Order / 導入と推奨ロード順

Import `Mifjpn-3D-Food-Bedrock.mcpack` into Minecraft Bedrock Edition 26.0+ and place it **above** your base texture pack in **Active Resource Packs**:
（`.mcpack` を開くと、統合版へのインポートができます。リソースパック画面でベーステクスチャより**上**に配置してください）

1. **[`Mifjpn-PT-Clouds-Refurbish-Bedrock-Shader.mcpack`](https://github.com/mifjpn/mifjpn-pt-clouds-refurbish-addon)** *(or Clouds / Standard PT shader)*
2. **`Mifjpn-3D-Food-Bedrock.mcpack`** — *3D attachable handheld foods & 128x culinary PBR*
3. **[`Mifjpn-3D-Exp-Bedrock.mcpack`](https://github.com/mifjpn/mifjpn-3D-Exp-bedrock)** *(3D polyhedral experience crystals & Lissajous orbital PBR)*
4. **[`Mifjpn-3D-Bottles-Bedrock.mcpack`](https://github.com/mifjpn/Mifjpn-3D-bottols-bedrock)** *(3D attachable flasks & 128x refractive PBR bottles)*
5. **[`Mifjpn-Bow-Arrow-Bedrock.mcpack`](https://github.com/mifjpn/Mifjpn-Bow-Arrow-betrock)** *(128x 3D-relief bow & arrow PBR overlay)*
6. **[`Mifjpn-Fire3D-Bedrock.mcpack`](https://github.com/mifjpn/Mifjpn-Fire3D-bedrock)** *(3D-relief fire & campfire PBR overlay)*
7. **[`Mifjpn-x128-FastLeaves.mcpack`](https://github.com/mifjpn/Mifjpn-x128-bedrock-texture)** *(Optional opaque foliage overlay)*
8. **[`Mifjpn-x128-Texture.mcpack`](https://github.com/mifjpn/Mifjpn-x128-bedrock-texture)** *(Base 128x128 PBR material pack)*

---

## License

MIT License
