"""Stage a storage-only overlay on a frozen MonST3R source and asset tree."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


EXPECTED = {
    "dust3r/inference.py": "232992553c9b32e70d674d558ddbde7967fdd323b75019cac550258c9281388e",
    "dust3r/cloud_opt/optimizer.py": "a761b1b0012fb0ad3ea851fbcfc873a01d0fd99f64f0123214597bf635edc21e",
}
EDITS = {
    "dust3r/inference.py": [
        ("from dust3r.utils.device import to_cpu, collate_with_cat",
         "from dust3r.utils.device import to_cpu, collate_with_cat\nfrom dust3r.monst3r_host_storage import PairOutputs"),
        ("    for i in tqdm.trange(0, len(pairs), batch_size, disable=not verbose):",
         "    if pairs and not multiple_shapes:\n        result = PairOutputs(len(pairs), collate_with_cat)\n\n"
         "    for i in tqdm.trange(0, len(pairs), batch_size, disable=not verbose):"),
        ("    result = collate_with_cat(result, lists=multiple_shapes)",
         "    result = result.finish() if isinstance(result, PairOutputs) else collate_with_cat(result, lists=multiple_shapes)"),
    ],
    "dust3r/cloud_opt/optimizer.py": [
        ("        pair_imgs = [np.stack(self.imgs)[self._ei], np.stack(self.imgs)[self._ej]]",
         "        from dust3r.monst3r_host_storage import flow_image_batches\n"
         "        pair_imgs = flow_image_batches(self.imgs, self._ei, self._ej)"),
        ("    params = torch.stack(list(params)).float().detach()",
         "    from dust3r.monst3r_host_storage import stack_for_parameter_stack\n"
         "    params = stack_for_parameter_stack(params).float().detach()"),
    ],
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def overlay_tree(original, destination, replacement):
    destination.mkdir()
    for item in original.iterdir():
        if item.name not in replacement:
            (destination / item.name).symlink_to(item, target_is_directory=item.is_dir())
    for name, value in replacement.items():
        dst = destination / name
        if isinstance(value, dict):
            overlay_tree(original / name, dst, value)
        else:
            dst.write_bytes(value)


def stage(assets, dest, helper):
    assets = assets.resolve()
    dest = dest.absolute()
    source = assets / "sources/monst3r"
    helper_data = helper.read_bytes()
    patched = {}
    for name, checksum in EXPECTED.items():
        data = (source / name).read_bytes()
        if sha(data) != checksum:
            raise ValueError(f"Unexpected upstream source for {name}")
        text = data.decode()
        for old, new in EDITS[name]:
            if text.count(old) != 1:
                raise ValueError(f"Expected a unique source edit in {name}")
            text = text.replace(old, new)
        patched[name] = text.encode()
    overlay = {"sources": {"monst3r": {"dust3r": {
        "monst3r_host_storage.py": helper_data,
        "inference.py": patched["dust3r/inference.py"],
        "cloud_opt": {"optimizer.py": patched["dust3r/cloud_opt/optimizer.py"]},
    }}}}
    files = {name: sha(data) for name, data in patched.items()}
    files["dust3r/monst3r_host_storage.py"] = sha(helper_data)
    manifest = {"upstream_sha256": EXPECTED, "overlay_sha256": files}
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with tempfile.TemporaryDirectory(prefix=".monst3r-stage-", dir=dest.parent) as tmp:
            tree = Path(tmp) / "assets"
            overlay_tree(assets, tree, overlay)
            (tree / "host_storage_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            os.rename(tree, dest)
    if json.loads((dest / "host_storage_manifest.json").read_text()) != manifest:
        raise ValueError("Conflicting existing MonST3R host overlay")
    for name, checksum in files.items():
        if sha((dest / "sources/monst3r" / name).read_bytes()) != checksum:
            raise ValueError(f"Staged source mismatch for {name}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("assets", type=Path)
    parser.add_argument("destination", type=Path)
    opts = parser.parse_args()
    print(json.dumps(stage(opts.assets, opts.destination, Path(__file__).with_name("monst3r_host_storage.py"))))
