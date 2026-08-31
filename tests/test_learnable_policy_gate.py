from types import SimpleNamespace

import pytest


torch = pytest.importorskip("torch")
nn = torch.nn

from tradingagents.baseline.learnable_policy_gate import (  # noqa: E402
    GateLossConfig,
    LearnableGateConfig,
    LearnablePolicyGateCell,
    QwenPolicyGateModel,
    policy_gate_loss,
)


def _cell(policy_size=8, market_size=4):
    return LearnablePolicyGateCell(
        LearnableGateConfig(
            policy_hidden_size=policy_size,
            market_feature_size=market_size,
            gate_hidden_size=16,
            dropout=0.0,
        )
    )


def test_learnable_gate_has_distinct_fast_and_slow_memory():
    torch.manual_seed(2)
    cell = _cell()
    with torch.no_grad():
        for parameter in cell.parameters():
            parameter.zero_()
        cell.novelty_head.bias.fill_(-30.0)
    outputs = cell(
        torch.zeros(2, 8),
        torch.zeros(2, 4),
        torch.full((2,), 0.4),
        torch.full((2, 3), 0.5),
    )

    assert torch.all(outputs["accepted_impact"].abs() < 1e-8)
    assert torch.all(outputs["slow_decay"] > outputs["fast_decay"])
    assert torch.all(outputs["state_after"][:, 1] > outputs["state_after"][:, 0])
    assert torch.all(outputs["state_after"][:, 2] >= 0.0)


def test_structured_losses_backpropagate_through_gate():
    torch.manual_seed(4)
    cell = _cell()
    policy_hidden = torch.randn(3, 8, requires_grad=True)
    outputs = cell(
        policy_hidden,
        torch.randn(3, 4),
        torch.tensor([0.2, 0.5, 0.8]),
        torch.zeros(3, 3),
    )
    labels = {
        "step_mask": torch.ones(3),
        "teacher_novelty": torch.tensor([1.0, 0.0, 1.0]),
        "novelty_mask": torch.ones(3),
        "teacher_price": torch.tensor([1.0, 0.0, 1.0]),
        "price_mask": torch.ones(3),
        "teacher_risk": torch.tensor([0.0, 1.0, 0.0]),
        "risk_mask": torch.ones(3),
        "teacher_impact": torch.tensor([0.2, -0.1, 0.0]),
        "teacher_state": torch.zeros(3, 3),
        "teacher_target": torch.tensor([0.6, 0.0, 0.8]),
        "base_exposure": torch.tensor([0.4, 0.5, 0.7]),
    }
    loss, parts = policy_gate_loss(outputs, labels, GateLossConfig())
    loss.backward()

    assert torch.isfinite(loss)
    assert set(parts) == {
        "loss_novelty",
        "loss_price",
        "loss_risk",
        "loss_impact",
        "loss_state",
        "loss_position",
        "loss_economic",
    }
    assert policy_hidden.grad is not None
    assert policy_hidden.grad.abs().sum() > 0
    assert cell.novelty_head.weight.grad is not None
    assert cell.novelty_head.weight.grad.abs().sum() > 0


class _TinyEncoder(nn.Module):
    def __init__(self, hidden_size=8):
        super().__init__()
        self.embedding = nn.Embedding(32, hidden_size)
        self.config = SimpleNamespace(hidden_size=hidden_size)

    def forward(self, input_ids, attention_mask, return_dict=True):
        assert return_dict
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def test_qwen_gate_model_rolls_predicted_state_through_sequence():
    torch.manual_seed(7)
    encoder = _TinyEncoder()
    model = QwenPolicyGateModel(
        encoder,
        _cell(),
        teacher_forcing_ratio=0.0,
    )
    batch, steps, tokens = 2, 3, 5
    inputs = {
        "input_ids": torch.randint(0, 32, (batch, steps, tokens)),
        "attention_mask": torch.ones(batch, steps, tokens),
        "market_features": torch.randn(batch, steps, 4),
        "base_exposure": torch.full((batch, steps), 0.5),
        "previous_state": torch.zeros(batch, steps, 3),
        "step_mask": torch.ones(batch, steps),
        "teacher_novelty": torch.ones(batch, steps),
        "novelty_mask": torch.ones(batch, steps),
        "teacher_price": torch.ones(batch, steps),
        "price_mask": torch.ones(batch, steps),
        "teacher_risk": torch.zeros(batch, steps),
        "risk_mask": torch.ones(batch, steps),
        "teacher_impact": torch.full((batch, steps), 0.1),
        "teacher_state": torch.zeros(batch, steps, 3),
        "teacher_target": torch.full((batch, steps), 0.6),
        "next_return": torch.zeros(batch, steps),
        "return_mask": torch.zeros(batch, steps),
        "previous_target": torch.full((batch, steps), 0.5),
    }
    outputs = model(**inputs)
    outputs["loss"].backward()

    assert outputs["target_exposure"].shape == (batch, steps)
    assert outputs["state_after"].shape == (batch, steps, 3)
    assert encoder.embedding.weight.grad is not None
    assert encoder.embedding.weight.grad.abs().sum() > 0


def test_optional_return_loss_rewards_incremental_alpha():
    outputs = {
        "novelty_logit": torch.zeros(2),
        "price_logit": torch.zeros(2),
        "risk_logit": torch.zeros(2),
        "accepted_impact": torch.zeros(2),
        "state_after": torch.zeros(2, 3),
        "target_exposure": torch.tensor([0.8, 0.2], requires_grad=True),
    }
    labels = {
        "step_mask": torch.ones(2),
        "teacher_novelty": torch.zeros(2),
        "novelty_mask": torch.zeros(2),
        "teacher_price": torch.zeros(2),
        "price_mask": torch.zeros(2),
        "teacher_risk": torch.zeros(2),
        "risk_mask": torch.zeros(2),
        "teacher_impact": torch.zeros(2),
        "teacher_state": torch.zeros(2, 3),
        "teacher_target": torch.tensor([0.8, 0.2]),
        "base_exposure": torch.full((2,), 0.5),
        "previous_target": torch.full((2,), 0.5),
        "next_return": torch.tensor([0.1, -0.1]),
        "return_mask": torch.ones(2),
    }
    loss, parts = policy_gate_loss(
        outputs,
        labels,
        GateLossConfig(return_weight=1.0),
    )

    assert parts["loss_economic"] < 0
    assert torch.isfinite(loss)
