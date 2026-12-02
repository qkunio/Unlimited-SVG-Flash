#!/usr/bin/env python3
"""
Download the quantized Unlimited-SVG-Flash 6GB checkpoint package from Google Drive
and verify SHA-256 integrity checksums.

Usage:
  python scripts/download_models.py --out-dir models          # Core 6GB checkpoint (Q4_K_M + mmproj-Q8_0)
  python scripts/download_models.py --all --out-dir models    # Include imatrix, C++ patch & SHA256SUMS.txt
"""
import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

FOLDER_ID = "1-SvjbP7sp56D1H_qwLgMlRBkWSnDledh"
FOLDER_URL = f"https://drive.google.com/drive/folders/{FOLDER_ID}"

FILE_IDS = {
    "Unlimited-SVG-Q4_K_M.gguf": "1ZLnXOYK4dLZaP5Tg20T76JEOotiyBlyP",
    "mmproj-Unlimited-SVG-Q8_0.gguf": "1mAsUW9tqFlIy3LM056nP9aVTncgTmp9i",
    "Unlimited-SVG.imatrix": "1FMaXHMD0BDYVIV221WqRwVkiKtAVosLH",
    "llama.cpp-unlimited-svg-6gb-chunked-sam.patch": "1qRAn4twaYFoQCkn4F1fMNwjU4Pi0qdCv",
    "SHA256SUMS.txt": "11TjtP30Zi9JQtywRpS9m4rXBHm1aoIqu",
}

SHA256_MAP = {
    "Unlimited-SVG-Q4_K_M.gguf": "d03987db3187d1ccfd7dfe4da7b8520b976783c3c16db1fadb9f22cbc409dada",
    "mmproj-Unlimited-SVG-Q8_0.gguf": "16e1f59ac61e92fce6176a7cfbfe441432a7366166096b6db7a648ae235ff8e1",
    "Unlimited-SVG.imatrix": "8691e582b6eccb40cc487e4e7fc5ff5c646c71af754b7b15504be1e198cb0a85",
    "llama.cpp-unlimited-svg-6gb-chunked-sam.patch": "abe09368e881a1036deedd6618231536d652cba3e357d1503295c185bbb8dcf8",
}

PRESETS = {
    "recommended": ["mmproj-Unlimited-SVG-Q8_0.gguf", "Unlimited-SVG-Q4_K_M.gguf"],
    "all": list(FILE_IDS.keys()),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_gdown() -> bool:
    try:
        import gdown  # noqa: F401
        return True
    except ImportError:
        print("gdown is required. Install it with: pip install gdown", file=sys.stderr)
        return False


def main():
    ap = argparse.ArgumentParser(description="Download Unlimited-SVG-Flash 6GB checkpoint from Google Drive")
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="recommended")
    ap.add_argument("--all", action="store_true", help="Download all files (weights, imatrix, patch, checksums)")
    ap.add_argument("--files", nargs="+", default=None, help="Specific filenames to download")
    ap.add_argument("--out-dir", default="models", help="Destination directory")
    ap.add_argument("--skip-verify", action="store_true", help="Skip SHA-256 verification")
    args = ap.parse_args()

    if not ensure_gdown():
        sys.exit(1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = args.files if args.files else PRESETS["all" if args.all else args.preset]

    for fname in targets:
        if fname not in FILE_IDS:
            raise SystemExit(f"Unknown file '{fname}'. Valid files: {list(FILE_IDS.keys())}")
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
