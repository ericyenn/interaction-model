"""DPO + NLL-anchor loss (plan 2026-12-02)."""
import math

import torch

from app.synth.train.train_dpo import dpo_nll_loss, split_pairs


def t(*xs):
    return torch.tensor(xs, dtype=torch.float32)


def test_dpo_term_matches_the_formula_and_the_nll_anchor_adds_on():
    # one pair: policy log-ratio chosen +1, rejected -1, beta 0.1 -> dpo = -log sigmoid(0.2)
    loss, m = dpo_nll_loss(chosen_lp=[t(-1.0)], rejected_lp=[t(-3.0)], chosen_ref=[t(-2.0)], rejected_ref=[t(-2.0)],
                           chosen_tok_lp=[t(-0.5, -1.5)], beta=0.1, alpha=0.0)
    assert math.isclose(loss.item(), -math.log(1 / (1 + math.exp(-0.2))), rel_tol=1e-5)
    assert m['accuracy'] == 1.0 and math.isclose(m['margin'], 0.2, rel_tol=1e-5)
    loss2, m2 = dpo_nll_loss([t(-1.0)], [t(-3.0)], [t(-2.0)], [t(-2.0)], [t(-0.5, -1.5)], beta=0.1, alpha=0.2)
    assert math.isclose(loss2.item() - loss.item(), 0.2 * 1.0, rel_tol=1e-5)  # mean token NLL of chosen = 1.0
    assert math.isclose(m2['chosen_nll'], 1.0, rel_tol=1e-5)


def test_anchor_rows_without_a_rejected_side_only_add_nll():
    loss, m = dpo_nll_loss([], [], [], [], [t(-2.0)], beta=0.1, alpha=0.2)
    assert math.isclose(loss.item(), 0.4, rel_tol=1e-5) and m['pairs'] == 0


def test_split_pairs_puts_pairs_first_then_anchors():
    rows = [{'id': 'a', 'rejected': 'x'}, {'id': 'b', 'rejected': None}, {'id': 'c', 'rejected': 'y'}]
    pairs, anchors = split_pairs(rows)
    assert [r['id'] for r in pairs] == ['a', 'c'] and [r['id'] for r in anchors] == ['b']
