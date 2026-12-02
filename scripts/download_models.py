#!/usr/bin/env python3
"""
Download quantized Unlimited-SVG-Flash models from the public Google Drive folder
and verify SHA-256 integrity checksums.

Usage:
  python scripts/download_models.py --preset recommended --out-dir models
  python scripts/download_models.py --preset max-quality --out-dir models
  python scripts/download_models.py --preset ultra-light --out-dir models
  python scripts/download_models.py --all --out-dir models
"""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

FOLDER_ID = "1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh"
FOLDER_URL = f"https://drive.google.com/drive/folders/{FOLDER_ID}"

# Direct Google Drive file IDs (populated as files are published)
FILE_IDS = {
    "SHA256SUMS.txt": "11TjtP30Zi9JQtywRpS9m4rXBHm1aoIqu",
    "llama.cpp-unlimited-svg-6gb-chunked-sam.patch": "1qRAn4twaYFoQCkn4F1fMNwjU4Pi0qdCv",
    "Unlimited-SVG.imatrix": "1FMaXHMD0BDYVIV221WqRwVkiKtAVosLH",
    "mmproj-Unlimited-SVG-Q8_0.gguf": "1mAsUW9tqFlIy3LM056nP9aVTncgTmp9i",
    "Unlimited-SVG-Q4_K_M.gguf": "1ZLnXOYK4dLZaP5Tg20T76JEOotiyBlyP",
    "Unlimited-SVG-Q5_K_M.gguf": "",
    "Unlimited-SVG-IQ4_XS.gguf": "",
    "mmproj-Unlimited-SVG-BF16.gguf": "",
    "Unlimited-SVG-Q6_K.gguf": "",
    "Unlimited-SVG-Q8_0.gguf": "",
    "Unlimited-SVG-Q3_K_M.gguf": "",
}

SHA256_MAP = {
    "mmproj-Unlimited-SVG-Q8_0.gguf": "16e1f59ac61e92fce6176a7cfbfe441432a7366166096b6db7a648ae235ff8e1",
    "mmproj-Unlimited-SVG-BF16.gguf": "b2dbddb377e0da59512e471fa47851b0da8a4e684be088a2079146b2527831d8",
    "Unlimited-SVG-Q4_K_M.gguf": "d03987db3187d1ccfd7dfe4da7b8520b976783c3c16db1fadb9f22cbc409dada",
    "Unlimited-SVG-Q5_K_M.gguf": "9f0fac8babd1f08ef6fec50e78f5d7d3d1dbc40f2f38f2de2a354eab5d20cfd9",
    "Unlimited-SVG-IQ4_XS.gguf": "3e49d3d8281a114bc556c04a47ab4c2b564b4d727d04b4e4b52f8b81e570e53e",
    "Unlimited-SVG-Q6_K.gguf": "24b4dffd1f8dd222e9fd72219a04f630ee8a5b76bcce8928f4b63094dff5c563a",
    "Unlimited-SVG-Q8_0.gguf": "4cc65d2cf5c55fb7447047c0a7e8e4048dc4122b2f37bbb3fe9200a62f7aa2d0",
    "Unlimited-SVG-Q3_K_M.gguf": "d9b5e2e3185f0c9b25e1c619ae8e79d01d03686f1d45922c0ee131a1ad629c2",
    "Unlimited-SVG.imatrix": "8691e582b6eccb40cc487e4e7fc5ff5c646c71af754b7b15504be1e198cb0a85",
    "llama.cpp-unlimited-svg-6gb-chunked-sam.patch": "abe09368e881a1036deedd6618231536d652cba3e357d1503295c185bbb8dcf8",
}

PRESETS = {
    "recommended": ["mmproj-Unlimited-SVG-Q8_0.gguf", "Unlimited-SVG-Q4_K_M.gguf"],
    "max-quality": ["mmproj-Unlimited-SVG-Q8_0.gguf", "Unlimited-SVG-Q5_K_M.gguf"],
    "ultra-light": ["mmproj-Unlimited-SVG-Q8_0.gguf", "Unlimited-SVG-IQ4_XS.gguf"],
    "all": list(FILE_IDS.keys()),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_gdown():
    try:
        import gdown  # noqa: F401
        return True
    except ImportError:
        print("gdown is required. Install it with: pip install gdown", file=sys.stderr)
        return False


def main():
    ap = argparse.ArgumentParser(description="Download Unlimited-SVG-Flash quantized GGUF models from Google Drive")
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="recommended")
    ap.add_argument("--files", nargs="+", default=None, help="Specific filenames to download")
    ap.add_argument("--out-dir", default="models", help="Destination directory")
    ap.add_argument("--skip-verify", action="store_true", help="Skip SHA-256 verification")
    args = ap.parse_args()

    if not ensure_gdown():
        sys.exit(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = args.files if args.files else PRESETS[args.preset]

    missing_ids = [f for f in targets if not FILE_IDS.get(f)]
    if missing_ids:
        print(f"Downloading full Google Drive folder ({FOLDER_URL}) via gdown...", flush=True)
        subprocess.run([sys.executable, "-m", "gdown", "--folder", FOLDER_URL, "-O", str(out_dir)], check=True)
    else:
        for fname in targets:
            dst = out_dir / fname
            if dst.exists() and not args.skip_verify and SHA256_MAP.get(fname):
                if sha256_file(dst) == SHA256_MAP[fname]:
                    print(f"[OK] Already downloaded & verified: {dst}")
                    continue
            fid = FILE_IDS[fname]
            print(f"[Downloading] {fname} (id={fid}) -> {dst}", flush=True)
            subprocess.run([sys.executable, "-m", "gdown", "--id", fid, "-O", str(dst)], check=True)

    if not args.skip_verify:
        for fname in targets:
            dst = out_dir / fname
            expected = SHA256_MAP.get(fname)
            if dst.exists() and expected:
                actual = sha256_file(dst)
                if actual != expected:
                    raise SystemExit(f"[FAIL] SHA-256 mismatch for {dst}: got {actual}, expected {expected}")
                print(f"[VERIFIED] {fname}")


if __name__ == "__main__":
    main()
