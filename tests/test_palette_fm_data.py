import json

import pytest
import torch
from safetensors.torch import save_file

from irodori_tts.palette_training import PaletteDataset


def test_fm_pairs_match_features_and_leave_global_pointer_untouched(tmp_path):
    root = tmp_path
    (root / "features.json").write_text('{"old_pointer": true}')
    references = []
    pseudos = []
    for index, name in enumerate(("a", "b")):
        save_file({"tokens": torch.full((4, 16), float(index))}, str(root / f"{name}.safetensors"))
        references.append(
            {"sample_id": name, "split": "train", "feature_path": f"{name}.safetensors"}
        )
        for target in range(2):
            path = f"{name}_{target}.safetensors"
            save_file(
                {
                    "x0": torch.full((2 + index, 4), float(index + target * 10)),
                    "text_state": torch.ones(2 + index, 16),
                    "duration_features": torch.ones(14),
                },
                str(root / path),
            )
            pseudos.append({"reference_id": name, "split": "train", "pseudo_path": path})
    (root / "features_index.jsonl").write_text("\n".join(map(json.dumps, references)))
    (root / "pseudo_index.jsonl").write_text("\n".join(map(json.dumps, pseudos)))
    pointer = root / "four_token_features.json"
    pointer.write_text(
        json.dumps(
            {
                "complete": True,
                "index": "features_index.jsonl",
                "settings": {"reference_key": "shared"},
            }
        )
    )
    (root / "pseudo.json").write_text(
        json.dumps(
            {
                "complete": True,
                "key": "pseudo_key",
                "index": "pseudo_index.jsonl",
                "settings": {"references": "shared"},
            }
        )
    )
    dataset = PaletteDataset(root, "sae", "train", fm=True, feature_pointer=pointer)
    assert len(dataset) == 2 and dataset.duration_pseudo_key == "pseudo_key"
    batch = dataset.batch([0, 1], "cpu")
    assert batch["tokens"].shape == (2, 4, 16)
    assert batch["x0"].shape == (2, 3, 4)
    assert batch["latent_mask"].tolist() == [[True, True, False], [True, True, True]]
    assert batch["text_mask"].tolist() == [[True, True, False], [True, True, True]]
    assert (batch["x0"][0] == 0).all() and (batch["x0"][1] == 1).all()
    assert json.loads((root / "features.json").read_text()) == {"old_pointer": True}
    wrong = json.loads(pointer.read_text())
    wrong["settings"]["reference_key"] = "different"
    pointer.write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="different references"):
        PaletteDataset(root, "sae", "train", fm=True, feature_pointer=pointer)
