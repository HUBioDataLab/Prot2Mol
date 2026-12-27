import math
from types import SimpleNamespace

import pytest
import torch

from prot2mol.rewards.internal import InternalRewardModelActivityScorer


class FakeInternalRewardModel(torch.nn.Module):
    def __init__(
        self,
        *,
        representation="selfies",
        protein_representation="sequence",
        ranking_loss_weight=0.5,
    ):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.config = SimpleNamespace(
            molecule_input_representation=representation,
            protein_input_representation=protein_representation,
            ranking_loss_weight=ranking_loss_weight,
        )
        self.calls = []

    def score_pairs(self, *, protein_sequences, molecule_sequences):
        self.calls.append((list(protein_sequences), list(molecule_sequences)))
        probabilities = [0.1 * len(value) for value in molecule_sequences]
        # Deliberately unbounded, the way the real ranking head is.
        ranking = [len(value) - 4.0 for value in molecule_sequences]
        return SimpleNamespace(
            activity_probability=torch.tensor(probabilities),
            ranking_score=torch.tensor(ranking),
        )


def test_internal_reward_scorer_batches_selfies_and_freezes_model():
    model = FakeInternalRewardModel()
    scorer = InternalRewardModelActivityScorer(model, batch_size=2)

    probabilities = scorer(
        ["AAAA", "BBBB", "CCCC"],
        ["[C]", "[O][O]", "[N]"],
    )

    assert scorer.protein_representation == "sequence"
    assert scorer.molecule_representation == "selfies"
    assert scorer.reward_head == "activity_probability"
    assert probabilities.tolist() == pytest.approx([0.3, 0.6, 0.3])
    assert model.calls == [
        (["AAAA", "BBBB"], ["[C]", "[O][O]"]),
        (["CCCC"], ["[N]"]),
    ]
    assert scorer.last_diagnostics()["activity_probability"].tolist() == (
        pytest.approx([0.3, 0.6, 0.3])
    )
    assert model.training is False
    assert all(not parameter.requires_grad for parameter in model.parameters())


def test_ranking_head_squashes_the_unbounded_score():
    model = FakeInternalRewardModel()
    scorer = InternalRewardModelActivityScorer(
        model, batch_size=8, reward_head="ranking"
    )

    rewards = scorer(["AAAA", "BBBB"], ["[C]", "[O][O]"])

    raw = [3.0 - 4.0, 6.0 - 4.0]
    assert rewards.tolist() == pytest.approx(
        [1.0 / (1.0 + math.exp(-value)) for value in raw]
    )
    assert ((rewards >= 0.0) & (rewards <= 1.0)).all()
    diagnostics = scorer.last_diagnostics()
    # The raw score is kept so saturation is visible, not just the squashed value.
    assert diagnostics["ranking_score"].tolist() == pytest.approx(raw)
    assert diagnostics["activity_probability"].tolist() == pytest.approx([0.3, 0.6])
    assert diagnostics["reward_model_score"].tolist() == pytest.approx(
        rewards.tolist()
    )


def test_ranking_temperature_scales_before_the_sigmoid():
    model = FakeInternalRewardModel()
    hot = InternalRewardModelActivityScorer(
        model, reward_head="ranking", ranking_temperature=2.0
    )
    rewards = hot(["AAAA"], ["[O][O]"])
    assert rewards.tolist() == pytest.approx([1.0 / (1.0 + math.exp(-2.0 / 2.0))])


def test_ranking_order_is_preserved_and_no_centre_is_applied():
    """GRPO standardises inside the group, so the scorer must not re-centre."""

    model = FakeInternalRewardModel()
    scorer = InternalRewardModelActivityScorer(model, reward_head="ranking")
    molecules = ["[C]", "[O][O]", "[N][N][N]"]
    rewards = scorer(["AAAA"] * 3, molecules)
    raw = scorer.last_diagnostics()["ranking_score"]
    assert torch.equal(rewards.argsort(), raw.argsort())
    assert rewards.mean().item() != pytest.approx(0.0, abs=1e-6)


def test_protein_representation_comes_from_the_checkpoint():
    plain = InternalRewardModelActivityScorer(FakeInternalRewardModel())
    assert plain.protein_representation == "sequence"

    saprot = InternalRewardModelActivityScorer(
        FakeInternalRewardModel(protein_representation="structure_aware")
    )
    assert saprot.protein_representation == "structure_aware"

    with pytest.raises(ValueError, match="unknown protein input"):
        InternalRewardModelActivityScorer(
            FakeInternalRewardModel(protein_representation="pdb")
        )


def test_ranking_head_requires_a_ranking_trained_checkpoint():
    with pytest.raises(ValueError, match="nonzero ranking_loss_weight"):
        InternalRewardModelActivityScorer(
            FakeInternalRewardModel(ranking_loss_weight=0.0),
            reward_head="ranking",
        )


def test_internal_reward_scorer_validates_contract():
    with pytest.raises(ValueError, match="SMILES or SELFIES"):
        InternalRewardModelActivityScorer(
            FakeInternalRewardModel(representation="inchi")
        )
    with pytest.raises(ValueError, match="batch_size"):
        InternalRewardModelActivityScorer(FakeInternalRewardModel(), batch_size=0)
    with pytest.raises(ValueError, match="reward head"):
        InternalRewardModelActivityScorer(
            FakeInternalRewardModel(), reward_head="cosine"
        )
    with pytest.raises(ValueError, match="ranking_temperature"):
        InternalRewardModelActivityScorer(
            FakeInternalRewardModel(), ranking_temperature=0.0
        )

    scorer = InternalRewardModelActivityScorer(FakeInternalRewardModel())
    with pytest.raises(ValueError, match="must align"):
        scorer(["AAAA"], [])
    assert scorer([], []).numel() == 0


def test_internal_reward_loader_disables_training_only_contrastive_loss(
    tmp_path,
    monkeypatch,
):
    captured = {}

    def fake_load_reward_model(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return FakeInternalRewardModel()

    monkeypatch.setattr(
        "RewardModel.reward_model.model.load_reward_model",
        fake_load_reward_model,
    )

    scorer = InternalRewardModelActivityScorer.from_pretrained(
        tmp_path / "checkpoint",
        device=torch.device("cpu"),
        batch_size=4,
        reward_head="ranking",
        ranking_temperature=1.5,
    )

    assert scorer.batch_size == 4
    assert scorer.reward_head == "ranking"
    assert scorer.ranking_temperature == 1.5
    assert captured["kwargs"]["strict"] is True
    assert captured["kwargs"]["config_overrides"] == {
        "freeze_protein_encoder": True,
        "freeze_molecule_encoder": True,
        "contrastive_loss_weight": 0.0,
    }


@pytest.mark.parametrize("probability", [float("nan"), -0.1, 1.1])
def test_internal_reward_scorer_rejects_invalid_probabilities(probability):
    class InvalidModel(FakeInternalRewardModel):
        def score_pairs(self, *, protein_sequences, molecule_sequences):
            return SimpleNamespace(
                activity_probability=torch.full(
                    (len(protein_sequences),),
                    probability,
                ),
                ranking_score=torch.zeros(len(protein_sequences)),
            )

    scorer = InternalRewardModelActivityScorer(InvalidModel())
    with pytest.raises(ValueError, match=r"finite rewards in \[0, 1\]"):
        scorer(["AAAA"], ["[C]"])


def test_ranking_head_rejects_a_non_finite_score():
    class InvalidModel(FakeInternalRewardModel):
        def score_pairs(self, *, protein_sequences, molecule_sequences):
            return SimpleNamespace(
                activity_probability=torch.zeros(len(protein_sequences)),
                ranking_score=torch.full(
                    (len(protein_sequences),), float("nan")
                ),
            )

    scorer = InternalRewardModelActivityScorer(InvalidModel(), reward_head="ranking")
    with pytest.raises(ValueError, match="non-finite ranking score"):
        scorer(["AAAA"], ["[C]"])
