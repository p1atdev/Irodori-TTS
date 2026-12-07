"""Bundle the 024 fixed-W Top-32 SAE and compatible character codes for the WebUI."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from irodori_tts.palette_io import file_sha256, fingerprint, read_jsonl
from irodori_tts.palette_speaker_codes import FORMAT


def read(path):
    return json.loads(path.read_text())


def prepare(workspace):
    runs = workspace / "outputs/speaker_inversion"
    run = runs / "024_fixedW_sae_scale"
    old = runs / "019_code256_256char"
    sae = run / "sae600/best.safetensors"
    bank = run / "input600/codes.safetensors"
    fixed = run / "fixed/last.safetensors"
    joint = old / "joint/best.safetensors"
    dataset = read(workspace / "data/speaker_inversion/dataset_v1/cache.json")
    weights_hash = file_sha256(sae)
    with safe_open(sae, framework="pt") as f:
        meta = f.metadata()
    with safe_open(bank, framework="pt") as f:
        if f.metadata()["fixed_factors_sha256"] != file_sha256(fixed):
            raise ValueError("Input code bank was prepared with different factors")
    if (
        weights_hash != read(sae.parent / "results.json")["best_sha256"]
        or meta["bank_sha256"] != file_sha256(bank)
        or meta["parameter_mode"] != "eval"
    ):
        raise ValueError("SAE checkpoint or training code bank does not match")
    weights = load_file(sae)
    train = read_jsonl(bank.parent / "train.jsonl")
    all_rows = read_jsonl(bank.parent / "characters.jsonl")
    if train != [row for row in all_rows if row["sae_split"] == "train"]:
        raise ValueError("Training manifest does not match the speaker code bank")
    with safe_open(sae.parent / "codes.safetensors", framework="pt") as f:
        if f.metadata() != {"row_order": "input_bank_index", "best_sha256": weights_hash}:
            raise ValueError("Training activations do not match the selected SAE")
        weights["train_activations"] = f.get_tensor("codes")[[row["index"] for row in train]]
    characters, codes = [], []
    basis = load_file(joint)["W"]
    joint_hash = file_sha256(joint)
    labels = {r["name"]: r["label"] for r in read(old / "synthesis.json")["samples"]}
    for path in (old / "transfer/best.safetensors", fixed, joint):
        info = read(path.parent / "run.json")
        with safe_open(path, framework="pt") as f:
            if (
                f.metadata()["run"] != fingerprint(info)
                or info["dataset_manifest_sha256"] != dataset["training_manifest_sha256"]
                or (path != joint and info["frozen_basis_sha256"] != joint_hash)
                or not torch.equal(f.get_tensor("W"), basis)
            ):
                raise ValueError(f"Incompatible speaker-code checkpoint: {path}")
            c = f.get_tensor("C")
        rows = info["characters"]
        if [r["index"] for r in rows] != list(range(len(c))):
            raise ValueError(f"Character mapping does not match {path}")
        for r in rows:
            key = r["character_group"]
            label = labels.get(key, key.split(":", 2)[2])
            if "：" not in label:
                label = f"{r['source']} · {label}"
            characters.append((label, key))
        codes.append(c)
    if len({key for _, key in characters}) != len(characters):
        raise ValueError("Duplicate character in speaker code banks")
    path = run / "webui/024_C256_600_SAE1024_k32_best.palette.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    save_file(
        {**weights, "C": torch.cat(codes), "W": basis},
        temp,
        metadata={
            "format": FORMAT,
            "model": meta["model"],
            "characters": json.dumps(characters, ensure_ascii=False),
            "sampling_population": str(len(train)),
            "step": meta["step"],
            "sae_sha256": weights_hash,
            "basis_checkpoint_sha256": joint_hash,
            "base_sha256": dataset["identity"]["assets"]["base"]["sha256"],
        },
    )
    temp.replace(path)
    print(f"{len(characters)} characters: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parent)
    prepare(parser.parse_args().workspace)
