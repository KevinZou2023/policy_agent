"""Differentiable PolicyGate modules for end-to-end policy timing.

Unlike the JSON distillation path, this module puts the gates and temporal
state transition inside the computation graph.  The language encoder predicts
a policy representation; the gate cell is the only route from that
representation to the trading decision.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class LearnableGateConfig:
    policy_hidden_size: int
    market_feature_size: int
    gate_hidden_size: int = 256
    dropout: float = 0.10
    state_cap: float = 1.0
    fast_decay_min: float = 0.05
    fast_decay_max: float = 0.80
    slow_decay_min: float = 0.85
    slow_decay_max: float = 0.995
    risk_decay_min: float = 0.50
    risk_decay_max: float = 0.95

    def __post_init__(self) -> None:
        if self.policy_hidden_size <= 0 or self.market_feature_size <= 0:
            raise ValueError("hidden and market feature sizes must be positive")
        if self.gate_hidden_size <= 0:
            raise ValueError("gate_hidden_size must be positive")
        if self.state_cap <= 0.0:
            raise ValueError("state_cap must be positive")
        if not 0.0 <= self.fast_decay_min <= self.fast_decay_max < 1.0:
            raise ValueError("fast decay bounds must satisfy 0 <= min <= max < 1")
        if not 0.0 <= self.slow_decay_min <= self.slow_decay_max < 1.0:
            raise ValueError("slow decay bounds must satisfy 0 <= min <= max < 1")
        if self.fast_decay_max > self.slow_decay_min:
            raise ValueError("fast decay must not exceed the slow decay range")
        if not 0.0 <= self.risk_decay_min <= self.risk_decay_max < 1.0:
            raise ValueError("risk decay bounds must satisfy 0 <= min <= max < 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateLossConfig:
    novelty_weight: float = 1.0
    price_weight: float = 1.0
    risk_weight: float = 1.0
    impact_weight: float = 0.5
    state_weight: float = 1.0
    position_weight: float = 1.0
    return_weight: float = 0.0
    transaction_cost: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.to(dtype=values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def smooth_state_cap(value: torch.Tensor, cap: float) -> torch.Tensor:
    """Bound a recurrent state without cutting its gradient at the boundary."""

    return float(cap) * torch.tanh(value / float(cap))


class LearnablePolicyGateCell(nn.Module):
    """One differentiable daily transition of the policy gate.

    State layout is ``[fast_state, slow_state, risk_state]``.  The downstream position head
    sees the language representation only after novelty gating, preventing an
    unconstrained raw-text bypass around the proposed gate.
    """

    def __init__(self, config: LearnableGateConfig):
        super().__init__()
        self.config = config
        hidden = config.gate_hidden_size
        market_hidden = max(16, hidden // 4)
        self.market_encoder = nn.Sequential(
            nn.Linear(config.market_feature_size, market_hidden),
            nn.GELU(),
            nn.LayerNorm(market_hidden),
        )
        joint_size = config.policy_hidden_size + market_hidden + 4
        self.fusion = nn.Sequential(
            nn.Linear(joint_size, hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.LayerNorm(hidden),
        )
        self.novelty_head = nn.Linear(hidden, 1)
        self.price_head = nn.Linear(hidden, 1)
        self.risk_head = nn.Linear(hidden, 1)
        self.impact_head = nn.Linear(hidden, 1)
        self.decay_head = nn.Linear(hidden, 3)

        position_size = config.policy_hidden_size + market_hidden + 7
        self.position_head = nn.Sequential(
            nn.Linear(position_size, hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        policy_hidden: torch.Tensor,
        market_features: torch.Tensor,
        base_exposure: torch.Tensor,
        previous_state: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if policy_hidden.ndim != 2:
            raise ValueError("policy_hidden must have shape [batch, hidden]")
        if market_features.ndim != 2:
            raise ValueError("market_features must have shape [batch, features]")
        if previous_state.ndim != 2 or previous_state.shape[-1] != 3:
            raise ValueError("previous_state must have shape [batch, 3]")
        gate_dtype = self.fusion[0].weight.dtype
        policy_hidden = policy_hidden.to(gate_dtype)
        base_exposure = base_exposure.reshape(-1, 1).to(gate_dtype)
        previous_state = previous_state.to(gate_dtype)
        market_hidden = self.market_encoder(market_features.to(gate_dtype))
        fused = self.fusion(
            torch.cat((policy_hidden, market_hidden, base_exposure, previous_state), dim=-1)
        )

        novelty_logit = self.novelty_head(fused).squeeze(-1)
        price_logit = self.price_head(fused).squeeze(-1)
        risk_logit = self.risk_head(fused).squeeze(-1)
        novelty_gate = torch.sigmoid(novelty_logit)
        price_gate = torch.sigmoid(price_logit)
        risk_gate = torch.sigmoid(risk_logit)
        raw_impact = torch.tanh(self.impact_head(fused).squeeze(-1))

        # Risk gating is asymmetric: positive information passes through, while
        # a negative shock is admitted in proportion to the learned risk gate.
        positive_impact = F.relu(raw_impact)
        negative_impact = -F.relu(-raw_impact)
        accepted_impact = novelty_gate * (
            positive_impact + risk_gate * negative_impact
        )

        decay_raw = torch.sigmoid(self.decay_head(fused))
        fast_decay = self.config.fast_decay_min + (
            self.config.fast_decay_max - self.config.fast_decay_min
        ) * decay_raw[:, 0]
        slow_decay = self.config.slow_decay_min + (
            self.config.slow_decay_max - self.config.slow_decay_min
        ) * decay_raw[:, 1]
        risk_decay = self.config.risk_decay_min + (
            self.config.risk_decay_max - self.config.risk_decay_min
        ) * decay_raw[:, 2]

        fast_state = smooth_state_cap(
            fast_decay * previous_state[:, 0] + accepted_impact,
            self.config.state_cap,
        )
        slow_state = smooth_state_cap(
            slow_decay * previous_state[:, 1]
            + price_gate * F.relu(accepted_impact),
            self.config.state_cap,
        )
        risk_state = torch.tanh(
            F.relu(
                risk_decay * previous_state[:, 2]
                + novelty_gate * risk_gate * F.relu(-raw_impact)
            )
        )
        state_after = torch.stack((fast_state, slow_state, risk_state), dim=-1)

        # There is intentionally no raw policy_hidden skip connection here.
        gated_policy = novelty_gate.unsqueeze(-1) * policy_hidden
        position_features = torch.cat(
            (
                gated_policy,
                market_hidden,
                base_exposure,
                state_after,
                novelty_gate.unsqueeze(-1),
                price_gate.unsqueeze(-1),
                risk_gate.unsqueeze(-1),
            ),
            dim=-1,
        )
        target_logit = self.position_head(position_features).squeeze(-1)
        target_exposure = torch.sigmoid(target_logit)
        return {
            "novelty_logit": novelty_logit,
            "price_logit": price_logit,
            "risk_logit": risk_logit,
            "novelty_gate": novelty_gate,
            "price_gate": price_gate,
            "risk_gate": risk_gate,
            "raw_impact": raw_impact,
            "accepted_impact": accepted_impact,
            "fast_decay": fast_decay,
            "slow_decay": slow_decay,
            "risk_decay": risk_decay,
            "state_after": state_after,
            "target_logit": target_logit,
            "target_exposure": target_exposure,
        }


def policy_gate_loss(
    outputs: dict[str, torch.Tensor],
    labels: dict[str, torch.Tensor],
    config: GateLossConfig | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute supervised process losses plus an optional economic objective."""

    config = config or GateLossConfig()
    step_mask = labels["step_mask"].to(outputs["target_exposure"].dtype)

    def gate_loss(name: str) -> torch.Tensor:
        values = F.binary_cross_entropy_with_logits(
            outputs[f"{name}_logit"],
            labels[f"teacher_{name}"].to(outputs[f"{name}_logit"].dtype),
            reduction="none",
        )
        return _masked_mean(values, step_mask * labels[f"{name}_mask"])

    novelty = gate_loss("novelty")
    price = gate_loss("price")
    risk = gate_loss("risk")
    impact = _masked_mean(
        F.smooth_l1_loss(
            outputs["accepted_impact"],
            labels["teacher_impact"].to(outputs["accepted_impact"].dtype),
            reduction="none",
        ),
        step_mask,
    )
    state_values = F.smooth_l1_loss(
        outputs["state_after"],
        labels["teacher_state"].to(outputs["state_after"].dtype),
        reduction="none",
    ).mean(dim=-1)
    state = _masked_mean(state_values, step_mask)
    position = _masked_mean(
        F.smooth_l1_loss(
            outputs["target_exposure"],
            labels["teacher_target"].to(outputs["target_exposure"].dtype),
            reduction="none",
        ),
        step_mask,
    )

    economic = outputs["target_exposure"].new_zeros(())
    if config.return_weight > 0.0 and "next_return" in labels:
        next_return = labels["next_return"].to(outputs["target_exposure"].dtype)
        return_mask = step_mask * labels.get("return_mask", step_mask)
        base = labels["base_exposure"].to(outputs["target_exposure"].dtype)
        previous_target = labels.get("previous_target", base).to(
            outputs["target_exposure"].dtype
        )
        incremental_pnl = (outputs["target_exposure"] - base) * next_return
        cost = float(config.transaction_cost) * torch.abs(
            outputs["target_exposure"] - previous_target
        )
        economic = -_masked_mean(incremental_pnl - cost, return_mask)

    total = (
        config.novelty_weight * novelty
        + config.price_weight * price
        + config.risk_weight * risk
        + config.impact_weight * impact
        + config.state_weight * state
        + config.position_weight * position
        + config.return_weight * economic
    )
    parts = {
        "loss_novelty": novelty.detach(),
        "loss_price": price.detach(),
        "loss_risk": risk.detach(),
        "loss_impact": impact.detach(),
        "loss_state": state.detach(),
        "loss_position": position.detach(),
        "loss_economic": economic.detach(),
    }
    return total, parts


class QwenPolicyGateModel(nn.Module):
    """Language encoder followed by a recurrent differentiable PolicyGate."""

    def __init__(
        self,
        encoder: nn.Module,
        gate_cell: LearnablePolicyGateCell,
        *,
        loss_config: GateLossConfig | None = None,
        teacher_forcing_ratio: float = 1.0,
    ):
        super().__init__()
        if not 0.0 <= teacher_forcing_ratio <= 1.0:
            raise ValueError("teacher_forcing_ratio must be in [0, 1]")
        self.encoder = encoder
        self.gate_cell = gate_cell
        self.loss_config = loss_config or GateLossConfig()
        self.teacher_forcing_ratio = float(teacher_forcing_ratio)

    @staticmethod
    def _pool_last_hidden(
        last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        last_index = attention_mask.long().sum(dim=-1).clamp_min(1) - 1
        batch_index = torch.arange(
            last_hidden_state.shape[0], device=last_hidden_state.device
        )
        return last_hidden_state[batch_index, last_index]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        market_features: torch.Tensor,
        base_exposure: torch.Tensor,
        previous_state: torch.Tensor,
        **labels: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        single_step = input_ids.ndim == 2
        if single_step:
            input_ids = input_ids.unsqueeze(1)
            attention_mask = attention_mask.unsqueeze(1)
            market_features = market_features.unsqueeze(1)
            base_exposure = base_exposure.unsqueeze(1)
            previous_state = previous_state.unsqueeze(1)
            labels = {
                key: value.unsqueeze(1)
                if isinstance(value, torch.Tensor) and value.ndim >= 1
                else value
                for key, value in labels.items()
            }

        batch_size, steps, token_count = input_ids.shape
        encoded = self.encoder(
            input_ids=input_ids.reshape(batch_size * steps, token_count),
            attention_mask=attention_mask.reshape(batch_size * steps, token_count),
            return_dict=True,
        )
        hidden = self._pool_last_hidden(
            encoded.last_hidden_state,
            attention_mask.reshape(batch_size * steps, token_count),
        ).reshape(batch_size, steps, -1)

        state = previous_state[:, 0]
        daily: list[dict[str, torch.Tensor]] = []
        for step in range(steps):
            result = self.gate_cell(
                hidden[:, step],
                market_features[:, step],
                base_exposure[:, step],
                state,
            )
            daily.append(result)
            if step + 1 < steps:
                predicted = result["state_after"]
                teacher = previous_state[:, step + 1].to(predicted.dtype)
                ratio = self.teacher_forcing_ratio if self.training else 0.0
                state = ratio * teacher + (1.0 - ratio) * predicted

        stacked = {
            key: torch.stack([item[key] for item in daily], dim=1)
            for key in daily[0]
        }
        output: dict[str, torch.Tensor] = {
            "target_exposure": stacked["target_exposure"],
            "state_after": stacked["state_after"],
            "novelty_gate": stacked["novelty_gate"],
            "price_gate": stacked["price_gate"],
            "risk_gate": stacked["risk_gate"],
        }
        if "teacher_target" in labels:
            loss_labels = dict(labels)
            loss_labels["base_exposure"] = base_exposure
            loss, parts = policy_gate_loss(stacked, loss_labels, self.loss_config)
            output["loss"] = loss
            output.update(parts)
        if single_step:
            output = {
                key: value[:, 0] if value.ndim > 0 and value.shape[0] == batch_size else value
                for key, value in output.items()
            }
        return output
