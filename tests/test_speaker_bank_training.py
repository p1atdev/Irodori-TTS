import copy
import io
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from irodori_tts.palette_io import atomic_json, file_sha256, write_jsonl
from irodori_tts.speaker_bank_training import (
    CharacterSampler,
    SpeakerBank,
    SpeakerDataset,
    collate_conditions,
    speaker_losses,
)


def test_shared_initialization_and_inactive_adam_state_never_move():
    bank = SpeakerBank(3, tokens=8, dim=4, seed=2)
    assert torch.equal(bank.embeddings[0], bank.embeddings[1])
    assert not torch.equal(bank.initial[0], bank.initial[1])
    optimizer = torch.optim.AdamW(bank.parameters(), lr=0.01, weight_decay=0.1)
    bank([0, 1], dtype=torch.float32).square().sum().backward()
    optimizer.step()
    before = bank.embeddings[0].detach().clone()
    state = copy.deepcopy(optimizer.state[bank.embeddings[0]])
    optimizer.zero_grad(set_to_none=True)
    bank([1, 1], dtype=torch.float32).square().sum().backward()
    assert bank.embeddings[0].grad is None and bank.embeddings[2].grad is None
    optimizer.step()
    assert torch.equal(before, bank.embeddings[0])
    assert torch.equal(bank.initial, bank.embeddings[2])
    assert all(torch.equal(v, optimizer.state[bank.embeddings[0]][k]) for k, v in state.items())


def test_sampler_balances_rounds_and_draws_only_training_utterances():
    training = [[10 * c + i for i in range(3)] for c in range(5)]
    sampler = CharacterSampler(training, 123)
    batch_sizes = []
    while min(sampler.updates) < 3:
        chosen, indices, speakers = sampler.next(3, 4, 3)
        assert len(set(chosen)) == len(chosen)
        assert all(
            index in training[speaker] for index, speaker in zip(indices, speakers, strict=True)
        )
        batch_sizes.append(len(chosen))
        for c in chosen:
            sampler.updates[c] += 1
        assert max(sampler.updates) - min(sampler.updates) <= 1
    assert sampler.updates == [3] * 5
    assert batch_sizes == [3, 2, 3, 2, 3, 2]


def test_optimizer_sampler_and_noise_resume_exactly():
    def setup():
        bank = SpeakerBank(5, tokens=2, dim=3, seed=4)
        optimizer = torch.optim.AdamW(bank.parameters(), lr=0.01)
        sampler = CharacterSampler([[i * 5 + j for j in range(5)] for i in range(5)], 11)
        return bank, optimizer, sampler, torch.Generator().manual_seed(22)

    def advance(parts, steps):
        bank, optimizer, sampler, generator = parts
        for _ in range(steps):
            chosen, indices, speakers = sampler.next(3, 2, 10)
            target = torch.tensor(indices)[:, None, None] * 0.01 + torch.randn(
                len(indices), 2, 3, generator=generator
            )
            optimizer.zero_grad(set_to_none=True)
            (bank(speakers, dtype=torch.float32) - target).square().mean().backward()
            optimizer.step()
            for c in chosen:
                sampler.updates[c] += 1

    expected, interrupted = setup(), setup()
    advance(expected, 9)
    advance(interrupted, 3)
    bank, opt, sampler, rng = interrupted
    buffer = io.BytesIO()
    torch.save(
        {
            "bank": bank.state_dict(),
            "optimizer": opt.state_dict(),
            "sampler": sampler.state_dict(),
            "rng": rng.get_state(),
        },
        buffer,
    )
    buffer.seek(0)
    checkpoint = torch.load(buffer, weights_only=True)
    restored = setup()
    restored[0].load_state_dict(checkpoint["bank"])
    restored[1].load_state_dict(checkpoint["optimizer"])
    restored[2].load_state_dict(checkpoint["sampler"])
    restored[3].set_state(checkpoint["rng"])
    advance(restored, 6)
    assert torch.equal(expected[0].snapshot(), restored[0].snapshot())
    assert expected[2].state_dict() == restored[2].state_dict()
    assert torch.equal(expected[3].get_state(), restored[3].get_state())


def conditions(length=3, caption=False):
    return {
        "x0": torch.zeros(length, 32),
        "text": torch.zeros(2, 4),
        "text_mask": torch.tensor([True, True]),
        "caption": torch.ones(1, 4) if caption else torch.zeros(1, 4),
        "caption_mask": torch.tensor([caption]),
        "has_caption": torch.tensor(caption),
        "duration_features": torch.zeros(3),
        "log_frames": torch.tensor(1.0),
    }


def test_padding_preserves_absent_caption_and_does_not_weight_long_utterances_more():
    batch = collate_conditions([conditions(2), conditions(5, True)], "cpu", torch.float32)
    assert batch["caption_mask"].tolist() == [[False], [True]]
    assert batch["has_caption"].tolist() == [False, True]
    assert batch["x0_mask"].sum(1).tolist() == [2, 5]

    class FrozenTeacher(torch.nn.Module):
        device, dtype = torch.device("cpu"), torch.float32

        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(()), requires_grad=False)

        def forward_with_encoded_conditions(
            self, xt, t, text, tm, speaker, sm, caption, cm, latent_mask
        ):
            return torch.ones_like(xt) * speaker.mean((1, 2))[:, None, None] * self.scale

        def predict_duration_log_frames(self, **kwargs):
            assert kwargs["has_caption"].tolist() == [False, True]
            assert kwargs["detach_condition"] is False
            return kwargs["speaker_state"].mean((1, 2)) * self.scale

    base = FrozenTeacher()
    speaker = torch.ones(2, 8, 4, requires_grad=True)
    metrics = speaker_losses(
        base,
        batch,
        speaker,
        {"duration_huber_delta": 0.1, "duration_weight": 0.1},
        noise=torch.zeros_like(batch["x0"]),
        t=torch.full((2,), 0.5),
    )
    assert metrics["fm_mse"].tolist() == [1.0, 1.0]
    metrics["loss"].sum().backward()
    assert speaker.grad is not None and speaker.grad.abs().sum() > 0
    assert base.scale.grad is None


def make_dataset(root):
    rows = []
    for character in range(2):
        for i, split in enumerate(("train", "validation", "test")):
            name = f"{character}_{i}"
            lp, cp = root / f"{name}.pt", root / f"{name}.safetensors"
            tensors = conditions(caption=bool(character))
            torch.save(tensors.pop("x0"), lp)
            save_file(tensors, str(cp))
            rows.append(
                {
                    "sample_id": name,
                    "character_group": str(character),
                    "speaker_id": str(character),
                    "source": "fixture",
                    "text": name,
                    "caption": "caption" if character else "",
                    "latent_path": str(lp),
                    "condition_path": str(cp),
                    "num_frames": 3,
                    "latent_sha256": file_sha256(lp),
                    "condition_sha256": file_sha256(cp),
                    "utterance_split": split,
                    "sae_split": "train" if character == 0 else "test",
                }
            )
    write_jsonl(root / "training_manifest.jsonl", rows)
    atomic_json(
        root / "cache.json",
        {
            "complete": True,
            "training_manifest_sha256": file_sha256(root / "training_manifest.jsonl"),
        },
    )
    atomic_json(root / "verification.json", {"verified": True})
    return rows


def test_dataset_selects_characters_preserves_splits_and_checks_cache_hash(tmp_path):
    rows = make_dataset(tmp_path)
    dataset = SpeakerDataset(tmp_path, characters=["1"], cache_mib=0)
    assert dataset.names == ["1"]
    assert dataset.characters[0]["sae_split"] == "test"
    assert dataset.splits == {"train": [[0]], "validation": [[1]], "test": [[2]]}
    base = SimpleNamespace(
        cfg=SimpleNamespace(latent_patch_size=1), device="cpu", dtype=torch.float32
    )
    assert dataset.batch([0], base)["caption_mask"].tolist() == [[True]]
    assert not dataset.cache
    with pytest.raises(ValueError, match="Unknown characters"):
        SpeakerDataset(tmp_path, characters=["missing"])
    with open(rows[0]["latent_path"], "ab") as handle:
        handle.write(b"corruption")
    with pytest.raises(ValueError, match="Cache hash mismatch"):
        SpeakerDataset(tmp_path).tensors(0, 1)
