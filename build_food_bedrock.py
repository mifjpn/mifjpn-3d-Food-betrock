import uuid
import time
import shutil
import zipfile
from pathlib import Path

from food_solver import write_json_nobom
from food_assets import (
    build_3d_food_geometries_and_attachables,
    build_all_food_items_and_icon,
)

BASE_DIR = Path.cwd()
PACK_DIR = BASE_DIR / "Mifjpn-3D-Food-Bedrock"
MCPACK_PATH = BASE_DIR / "Mifjpn-3D-Food-Bedrock.mcpack"

def package_mcpack(src_dir: Path, mcpack_path: Path):
    if mcpack_path.exists():
        mcpack_path.unlink()
    with zipfile.ZipFile(mcpack_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(src_dir.rglob("*")):
            if fp.is_file():
                zf.write(fp, fp.relative_to(src_dir).as_posix())

def main():
    t0 = time.perf_counter()
    if PACK_DIR.exists():
        shutil.rmtree(PACK_DIR)
    PACK_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Generating 3D Bedrock Attachable food geometries (16 items), eating animations & 3D PBR UV atlases...")
    build_3d_food_geometries_and_attachables(PACK_DIR)

    print("[2/3] Synthesizing 128x PBR food item textures (_normal / _mer) & feast pack_icon.png...")
    build_all_food_items_and_icon(PACK_DIR)

    print("[3/3] Writing manifest.json (min_engine_version: [1, 26, 0]) & packaging Mifjpn-3D-Food-Bedrock.mcpack...")
    write_json_nobom(PACK_DIR / "manifest.json", {
        "format_version": 2,
        "header": {
            "name": "Mifjpn 3D Food PBR (Bedrock)",
            "description": "3D Attachable Handheld Foods, Animated Eating Motion & 128x Glaze/Gold PBR Textures for Bedrock 26.0+",
            "uuid": str(uuid.uuid5(uuid.NAMESPACE_DNS, "mifjpn.3d.food.bedrock.pbr.header.v1")),
            "version": [1, 0, 0],
            "min_engine_version": [1, 26, 0]
        },
        "modules": [{
            "type": "resources",
            "uuid": str(uuid.uuid5(uuid.NAMESPACE_DNS, "mifjpn.3d.food.bedrock.pbr.module.v1")),
            "version": [1, 0, 0]
        }],
        "capabilities": ["pbr"]
    })

    package_mcpack(PACK_DIR, MCPACK_PATH)
    elapsed = time.perf_counter() - t0
    print(f"[OK] Built {PACK_DIR.name} in {elapsed:.2f}s -> {MCPACK_PATH.name} ({MCPACK_PATH.stat().st_size / 1024:.1f} KB)")

if __name__ == "__main__":
    main()
