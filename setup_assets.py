"""Fetch the authors' model artifacts and the small reproducible pilot subset."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
YOLOP_REVISION = "8d8f68df318c71f01d6f813c024df646c7d1978f"
YOLOP_ARCHIVE = f"https://codeload.github.com/hustvl/YOLOP/zip/{YOLOP_REVISION}"
YOLOX_ASSET = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx"
YOLOX_SOURCE = "https://codeload.github.com/Megvii-BaseDetection/YOLOX/zip/refs/tags/0.1.1rc0"
JAAD_CLIPS = "https://data.nvision2.eecs.yorku.ca/JAAD_dataset/data/JAAD_clips.zip"
JAAD_REVISION = "d2feeac998366e47ecc54e5533c8a3fa61141dda"
JAAD_ANNOTATIONS = f"https://codeload.github.com/ykotseruba/JAAD/zip/{JAAD_REVISION}"
YOLOP_SAMPLE = f"https://raw.githubusercontent.com/hustvl/YOLOP/{YOLOP_REVISION}/inference/videos/1.mp4"
KITTI_CLIP = ("https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/"
              "2011_09_26_drive_0001/2011_09_26_drive_0001_sync.zip")
YOLOP_MEMBERS = {
    "weights/yolop-640-640.onnx": "yolop-640-640.onnx",
    "weights/yolop-320-320.onnx": "yolop-320-320.onnx",
    "inference/videos/1.mp4": "yolop-upstream.mp4",
    "LICENSE": "YOLOP-LICENSE.txt",
}


def download(url, destination):
    if destination.is_file() and destination.stat().st_size:
        return
    temporary = destination.with_suffix(destination.suffix + ".download")
    try:
        with urlopen(Request(url, headers={"User-Agent": "UCS671-EdgeVision"}), timeout=30) as response:
            with temporary.open("wb") as target:
                shutil.copyfileobj(response, target)
            size = response.headers.get("Content-Length")
            if size is not None and temporary.stat().st_size != int(size):
                raise IOError(f"Incomplete download for {destination.name}")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def install_models():
    member_names = {member: name for member, name in YOLOP_MEMBERS.items() if not name.endswith(".mp4")}
    required = [ASSETS / name for name in member_names.values()]
    if any(not item.is_file() for item in required):
        with tempfile.TemporaryDirectory(dir=ASSETS) as folder:
            path = Path(folder) / "yolop.zip"
            download(YOLOP_ARCHIVE, path)
            with ZipFile(path) as archive:
                for suffix, filename in member_names.items():
                    member = next(name for name in archive.namelist() if name.endswith("/" + suffix))
                    (ASSETS / filename).write_bytes(archive.read(member))
    download(YOLOX_ASSET, ASSETS / "yolox_nano.onnx")
    license_path = ASSETS / "YOLOX-LICENSE.txt"
    if not license_path.is_file():
        with tempfile.TemporaryDirectory(dir=ASSETS) as folder:
            path = Path(folder) / "yolox.zip"
            download(YOLOX_SOURCE, path)
            with ZipFile(path) as archive:
                member = next(name for name in archive.namelist()
                              if name.count("/") == 1 and name.endswith("/LICENSE"))
                license_path.write_bytes(archive.read(member))


def install_author_sample():
    target = ASSETS / "yolop-upstream.mp4"
    if target.is_file():
        return
    try:
        download(YOLOP_SAMPLE, target)
    except (OSError, TimeoutError):
        print("Direct sample download unavailable. Trying the pinned source archive.", flush=True)
        with tempfile.TemporaryDirectory(dir=ASSETS) as folder:
            path = Path(folder) / "yolop.zip"
            download(YOLOP_ARCHIVE, path)
            with ZipFile(path) as archive:
                member = next(name for name in archive.namelist()
                              if name.endswith("/inference/videos/1.mp4"))
                target.write_bytes(archive.read(member))


def install_jaad(ids):
    from remotezip import RemoteZip

    missing = [f"video_{number:04}.mp4" for number in ids
               if not (ASSETS / f"video_{number:04}.mp4").is_file()]
    if not missing:
        return
    with RemoteZip(JAAD_CLIPS, timeout=20) as archive:
        for filename in missing:
            with archive.open(f"JAAD_clips/{filename}") as source:
                temporary = ASSETS / (filename + ".download")
                try:
                    with temporary.open("wb") as target:
                        shutil.copyfileobj(source, target)
                    temporary.replace(ASSETS / filename)
                finally:
                    temporary.unlink(missing_ok=True)
            print(f"Acquired {filename}", flush=True)


def install_kitti():
    import cv2
    import numpy as np
    from remotezip import RemoteZip

    from edgevision.media import PreviewWriter

    destination = ASSETS / "kitti-0001.mp4"
    if destination.is_file():
        return
    temporary = ASSETS / "kitti-0001.download.mp4"
    try:
        with RemoteZip(KITTI_CLIP, timeout=25) as archive:
            frames = sorted(name for name in archive.namelist() if "/image_02/data/" in name
                            and name.endswith(".png"))[:100]
            if len(frames) < 60:
                raise ValueError("The selected KITTI sequence yielded fewer than 60 front-camera frames.")
            with PreviewWriter(temporary) as writer:
                for index, name in enumerate(frames):
                    image = cv2.imdecode(np.frombuffer(archive.read(name), dtype=np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        raise ValueError(f"Could not decode KITTI frame {name}.")
                    writer.write(image, index / 10, 10)
                    if index % 20 == 0:
                        print(f"KITTI {index}/{len(frames)} frames", flush=True)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def verify_assets(required=()):
    expected = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
    installed = 0
    for filename, record in expected.items():
        path = ASSETS / filename
        if not path.is_file():
            if filename in required:
                raise FileNotFoundError(f"Missing required asset {filename}.")
            print(f"Not installed: {filename}", flush=True)
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != record["bytes"] or digest != record["sha256"]:
            raise ValueError(f"{filename} differs from the pinned asset. Move it aside and reacquire it.")
        installed += 1
    print(f"Verified {installed} installed assets against the pinned manifest.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", action="store_true")
    parser.add_argument("--jaad", nargs="+", type=int, metavar="CLIP_ID")
    parser.add_argument("--kitti", action="store_true")
    parser.add_argument("--annotations", action="store_true")
    parser.add_argument("--upstream-sample", action="store_true", help="Acquire the YOLOP author footage")
    parser.add_argument("--verify", "--manifest-only", action="store_true", help="Verify installed assets")
    args = parser.parse_args()
    ASSETS.mkdir(exist_ok=True)
    required = set()
    models = args.models or not any((args.jaad, args.kitti, args.annotations, args.upstream_sample, args.verify))
    if models:
        install_models()
    if models or args.verify:
        required.update(("yolop-640-640.onnx", "yolox_nano.onnx"))
    if args.annotations:
        download(JAAD_ANNOTATIONS, ASSETS / "jaad-annotations.zip")
    if args.jaad:
        install_jaad(args.jaad)
    if args.kitti:
        install_kitti()
    if args.upstream_sample:
        install_author_sample()
        required.add("yolop-upstream.mp4")
    verify_assets(required)


if __name__ == "__main__":
    main()
