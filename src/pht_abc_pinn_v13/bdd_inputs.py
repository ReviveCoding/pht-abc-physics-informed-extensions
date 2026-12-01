"""Prepare a compact, private annotation cache from the frozen BDD100K inputs."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

CATEGORIES = {
    0: "person",
    1: "bike",
    2: "car",
    3: "motor",
    5: "bus",
    7: "truck",
    9: "traffic light",
}
INPUT_HASHES = {
    "annotations": "c835be652f0c002897be51e74deedd16a1dcee0b7230f19c0456fba772f694af",
    "development": "83473be0032a79fdf6a56f1c50f353fd261e6bcd44a5a8c30cfc3448b7bb4724",
    "test": "b60709753b499d5d345670a8b78a5bd8e02e857079a0c65db40cbb8d7b95c386",
    "training": "0c638ff047dd0dbb1128fb4cc14090197a8a75bb10e5679849365315627843e7",
}


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(annotations, manifests, output):
    paths = {
        "annotations": annotations,
        "development": manifests / "secondHalf_val_images.txt",
        "test": manifests / "secondHalf_test_images.txt",
        "training": manifests / "firstHalf_train_images.txt",
    }
    digests = {key: sha(path) for key, path in paths.items()}
    if digests != INPUT_HASHES:
        raise ValueError("Annotation or partition digest differs from the frozen input")
    parts = {
        key: set(path.read_text().splitlines())
        for key, path in paths.items()
        if key != "annotations"
    }
    names = parts["test"] | parts["development"]
    if (
        len(names) != 5000
        or len(parts["test"]) != 2500
        or len(parts["development"]) != 2500
        or names & parts["training"]
    ):
        raise ValueError("Invalid image partitions")
    mapping = {v: k for k, v in CATEGORIES.items()}
    images = {}
    for frame in json.loads(annotations.read_bytes()):
        name = frame["name"]
        if name not in names:
            continue
        if name in images:
            raise ValueError("Duplicate annotation entry")
        boxes = []
        for obj in frame.get("labels", []):
            if obj["category"] in mapping and "box2d" in obj:
                box = obj["box2d"]
                boxes.append(
                    [
                        mapping[obj["category"]],
                        *[box[k] for k in ("x1", "y1", "x2", "y2")],
                        int(obj.get("attributes", {}).get("crowd", False)),
                    ]
                )
        images[name] = boxes
    if images.keys() != names:
        raise ValueError("Missing image annotations")
    payload = {
        "sha256": digests,
        "development": sorted(parts["development"]),
        "test": sorted(parts["test"]),
        "boxes": images,
    }
    with gzip.GzipFile(str(output), "wb", mtime=0) as stream:
        stream.write(
            json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    for arg in ("annotations", "manifests", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    prepare(args.annotations, args.manifests, args.output)
