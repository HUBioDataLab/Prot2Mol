"""Frozen activity scorer backed by Prot2Mol's standalone RewardModel."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Sequence

import torch
import torch.nn as nn

RewardHead = Literal["ranking", "activity_probability"]
_VALID_REWARD_HEADS: frozenset[str] = frozenset({"ranking", "activity_probability"})


class InternalRewardModelActivityScorer(nn.Module):
    """Expose a saved RewardModel's scalar reward in batches.

    Two heads are available. ``activity_probability`` returns the binary
    classification probability directly. ``ranking`` squashes the listwise
    ranking score through a sigmoid, because the ranking head is unbounded
    while GRPO requires a reward in [0, 1]. No centring is applied: GRPO
    standardises rewards within each group, which removes any constant
    offset on its own.
    """

    def __init__(
        self,
        reward_model: nn.Module,
        *,
        batch_size: int = 8,
        reward_head: RewardHead = "activity_probability",
        ranking_temperature: float = 1.0,
    ):
        super().__init__()
        if batch_size < 1:
            raise ValueError("Internal reward batch_size must be positive")
        if reward_head not in _VALID_REWARD_HEADS:
            raise ValueError(
                "Internal reward head must be one of "
                f"{sorted(_VALID_REWARD_HEADS)}; got {reward_head!r}"
            )
        if not ranking_temperature > 0.0:
            raise ValueError("ranking_temperature must be positive")
        config = getattr(reward_model, "config", None)
        representation = getattr(config, "molecule_input_representation", None)
        if representation not in {"smiles", "selfies"}:
            raise ValueError(
                "Internal RewardModel must declare a SMILES or SELFIES input "
                f"representation; got {representation!r}"
            )
        protein_representation = getattr(
            config, "protein_input_representation", "sequence"
        )
        if protein_representation not in {"sequence", "structure_aware"}:
            raise ValueError(
                "Internal RewardModel declares an unknown protein input "
                f"representation: {protein_representation!r}"
            )
        if reward_head == "ranking" and not getattr(
            config, "ranking_loss_weight", 0.0
        ):
            raise ValueError(
                "The ranking reward head needs a checkpoint trained with a "
                "nonzero ranking_loss_weight; this one reports "
                f"{getattr(config, 'ranking_loss_weight', None)!r}"
            )
        self.reward_model = reward_model
        self.batch_size = int(batch_size)
        self.reward_head = str(reward_head)
        self.ranking_temperature = float(ranking_temperature)
        self.molecule_representation = str(representation)
        # Read from the checkpoint, never assumed: a SaProt model must be fed
        # residue/3Di paired tokens, and a plain sequence would be tokenized
        # without error into something the model was never trained on.
        self.protein_representation = str(protein_representation)
        self._last_reward = torch.empty(0, dtype=torch.float32)
        self._last_activity_probability = torch.empty(0, dtype=torch.float32)
        self._last_ranking_score = torch.empty(0, dtype=torch.float32)
        self.reward_model.requires_grad_(False)
        self.reward_model.eval()

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        device: torch.device,
        batch_size: int = 8,
        reward_head: RewardHead = "activity_probability",
        ranking_temperature: float = 1.0,
    ) -> "InternalRewardModelActivityScorer":
        try:
            from RewardModel.reward_model.model import load_reward_model
        except ImportError as exc:  # pragma: no cover - installation error path
            raise ImportError(
                "Prot2Mol's internal RewardModel package is unavailable"
            ) from exc

        model = load_reward_model(
            str(Path(model_path).expanduser().resolve()),
            device=device,
            strict=True,
            config_overrides={
                "freeze_protein_encoder": True,
                "freeze_molecule_encoder": True,
                # The saved training config keeps this nonzero and otherwise
                # requests contrastive labels during unlabeled score_pairs calls.
                # Disabling the loss calculation does not alter activity logits.
                "contrastive_loss_weight": 0.0,
            },
        )
        return cls(
            model,
            batch_size=batch_size,
            reward_head=reward_head,
            ranking_temperature=ranking_temperature,
        )

    def train(self, mode: bool = True) -> "InternalRewardModelActivityScorer":
        del mode
        super().train(False)
        self.reward_model.eval()
        return self

    def last_diagnostics(self) -> dict[str, torch.Tensor]:
        """Return per-molecule reward components from the most recent call."""

        return {
            "activity_probability": self._last_activity_probability.detach().clone(),
            "ranking_score": self._last_ranking_score.detach().clone(),
            "reward_model_score": self._last_reward.detach().clone(),
        }

    def forward(
        self,
        protein_sequences: Sequence[str],
        molecule_sequences: Sequence[str],
    ) -> torch.Tensor:
        if len(protein_sequences) != len(molecule_sequences):
            raise ValueError("Protein and molecule batches must align")
        if not protein_sequences:
            empty = torch.empty(0, dtype=torch.float32)
            self._last_reward = empty
            self._last_activity_probability = empty.clone()
            self._last_ranking_score = empty.clone()
            return empty.clone()

        rewards: list[torch.Tensor] = []
        probabilities: list[torch.Tensor] = []
        ranking_scores: list[torch.Tensor] = []
        with torch.inference_mode():
            for start in range(0, len(protein_sequences), self.batch_size):
                stop = start + self.batch_size
                outputs = self.reward_model.score_pairs(
                    protein_sequences=protein_sequences[start:stop],
                    molecule_sequences=molecule_sequences[start:stop],
                )
                expected = min(self.batch_size, len(protein_sequences) - start)
                ranking = outputs.ranking_score.detach().float().reshape(-1)
                probability = (
                    outputs.activity_probability.detach().float().reshape(-1)
                )
                if ranking.numel() != expected or probability.numel() != expected:
                    raise ValueError(
                        "Internal RewardModel returned the wrong number of scores"
                    )
                if not torch.isfinite(ranking).all():
                    raise ValueError(
                        "Internal RewardModel produced a non-finite ranking score"
                    )
                if self.reward_head == "ranking":
                    batch = torch.sigmoid(ranking / self.ranking_temperature)
                else:
                    batch = probability
                if (
                    not torch.isfinite(batch).all()
                    or batch.lt(0.0).any()
                    or batch.gt(1.0).any()
                ):
                    raise ValueError(
                        "Internal RewardModel must return finite rewards in [0, 1]"
                    )
                rewards.append(batch.cpu())
                probabilities.append(probability.cpu())
                ranking_scores.append(ranking.cpu())
        self._last_reward = torch.cat(rewards)
        self._last_activity_probability = torch.cat(probabilities)
        self._last_ranking_score = torch.cat(ranking_scores)
        return self._last_reward.clone()
