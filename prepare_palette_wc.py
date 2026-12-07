"""Export the 600-character linear and GELU speaker maps for the Palette editor."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from irodori_tts.palette_io import file_sha256, fingerprint
from irodori_tts.palette_speaker_codes import WC_FORMAT


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def prepare(workspace):
    run = workspace / "outputs/speaker_inversion/031_wc600_scratch"
    groups = read(run / "groups.json")
    cfg = read(run / "config.json")
    dataset = read(workspace / "data/speaker_inversion/dataset_v1/cache.json")
    joint = read(run / "joint/results.json")
    state_path = run / "transfer/trainer_last.pt"
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    if (
        cfg["dataset_manifest_sha256"] != dataset["training_manifest_sha256"]
        or state["identity"] != fingerprint([cfg, groups, "transfer", joint])
        or state["sampler"]["updates"] != [1000] * len(groups["transfer"])
    ):
        raise ValueError("Transfer checkpoint does not match the run or speaker order")
    names = groups["joint"] + groups["transfer"]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate speaker in the joint and transfer banks")
    labels = {r["name"]: r["label"] for r in read(run / "synthesis.json")["samples"]}
    characters = []
    for name in names:
        source, _, speaker = name.split(":", 2)
        label = labels.get(name, speaker)
        if "：" not in label:
            label = f"{source} · {label}"
        characters.append((label, name))
    folder = run / "webui"
    folder.mkdir(exist_ok=True)
    transfer_sha = file_sha256(state_path)
    for i, (mode, label) in enumerate((("linear", "線形"), ("gelu", "非線形GELU"))):
        path = run / "joint" / f"best_{mode}.safetensors"
        joint_sha = file_sha256(path)
        bank = state["banks"][i]
        with safe_open(path, framework="pt") as f:
            if (
                joint_sha != joint[mode]["sha256"]
                or f.metadata()["mode"] != mode
                or f.metadata()["names_sha256"] != fingerprint(groups["joint"])
                or not all(torch.equal(bank[k], f.get_tensor(k)) for k in ("up", "skip", "down"))
            ):
                raise ValueError(f"Incompatible {mode} speaker maps")
            new_codes = torch.stack([bank[f"codes.{j}"] for j in range(len(groups["transfer"]))])
            codes = torch.cat([f.get_tensor("C"), new_codes])
        h = codes @ bank["up"]
        weights = {
            "activations": 2 * F.gelu(h) if mode == "gelu" else h,
            "skip_tokens": torch.einsum("br,trd->btd", codes, bank["skip"]).contiguous(),
            "down": bank["down"],
        }
        out = folder / f"031_WC600_{label}.palette.safetensors"
        tmp = out.with_suffix(".tmp")
        save_file(
            weights,
            tmp,
            metadata={
                "format": WC_FORMAT,
                "mode": mode,
                "joint_characters": str(len(groups["joint"])),
                "characters": json.dumps(characters, ensure_ascii=False),
                "model": json.dumps({"features": cfg["hidden_dim"]}),
                "base_sha256": dataset["identity"]["assets"]["base"]["sha256"],
                "joint_sha256": joint_sha,
                "transfer_sha256": transfer_sha,
            },
        )
        tmp.replace(out)
        print(f"{out}: {len(names)} speakers")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parent)
    prepare(p.parse_args().workspace)
