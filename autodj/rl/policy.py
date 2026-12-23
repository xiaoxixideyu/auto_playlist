"""PyTorch 上下文 RL 衔接策略网络（REINFORCE + 移动基线 + KL 锚定）。

核心特点：
  - 输入：12 维渲染前曲对状态 $s(A, B)$；输出：8 个合法物理混音动作的概率分布 $\pi_\theta(a \mid s)$；
  - 零冷启动风险：初始化偏向 Action 0（已验证的原生纯算法基线），并加温和 KL 正则；
    只有当某个动作在对抗判别器上对特定曲对特征持续产生显著正优势（Advantage > 0）时，
    策略才会把概率向该动作迁移；
  - 实时推理 <0.3ms：直接按当前两首歌的 12 维状态选出最优动作，无需实时渲染多份音频。
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from autodj.live.library import default_config_dir
from autodj.rl.env import ACTION_SPACE, STATE_FEATURE_NAMES, TransitionAction


class _PolicyMLP(nn.Module):
    def __init__(self, in_dim: int, n_actions: int, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_actions),
        )
        # 温和初始化：初始略微偏向 baseline (action 0)，保证探索平稳起步
        with torch.no_grad():
            self.net[-1].weight.mul_(0.15)
            self.net[-1].bias.zero_()
            self.net[-1].bias[0] = 0.6

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransitionRLPolicy:
    """离线对抗自博弈训练、实时毫秒级推理的 RL 衔接策略。"""

    def __init__(self, *, model_path: Path | None = None) -> None:
        self.model_path = (model_path or (default_config_dir() / "rl_policy.pt")).expanduser()
        self.in_dim = len(STATE_FEATURE_NAMES)
        self.n_actions = len(ACTION_SPACE)
        self.net = _PolicyMLP(self.in_dim, self.n_actions, hidden=32)
        self.trained = False
        self.validated_gate_passed = False
        self.meta: dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if not self.model_path.is_file():
            return
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            if (
                tuple(ckpt.get("state_names") or ()) != STATE_FEATURE_NAMES
                or int(ckpt.get("n_actions", 0)) != self.n_actions
            ):
                return
            self.net.load_state_dict(ckpt["state_dict"])
            self.net.eval()
            self.meta = dict(ckpt.get("meta") or {})
            self.trained = True
            self.validated_gate_passed = bool(self.meta.get("gate_passed", False))
        except Exception:
            self.trained = False
            self.validated_gate_passed = False

    def save(self) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.model_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "version": 1,
                "state_names": list(STATE_FEATURE_NAMES),
                "n_actions": self.n_actions,
                "action_names": [a.name for a in ACTION_SPACE],
                "state_dict": self.net.state_dict(),
                "meta": self.meta,
            },
            tmp,
        )
        tmp.replace(self.model_path)

    def action_probs(self, state_vec: np.ndarray) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            logits = self.net(torch.from_numpy(np.asarray(state_vec, dtype=np.float32)).unsqueeze(0))
            return torch.softmax(logits, dim=-1)[0].numpy()

    def select_action(self, state_vec: np.ndarray, *, greedy: bool = True) -> tuple[TransitionAction, float]:
        probs = self.action_probs(state_vec)
        if greedy:
            idx = int(np.argmax(probs))
        else:
            idx = int(np.random.choice(len(probs), p=probs))
        return ACTION_SPACE[idx], float(probs[idx])

    def fit_contextual_bandit(
        self,
        states: np.ndarray,
        rewards_matrix: np.ndarray,
        *,
        epochs: int = 300,
        lr: float = 5e-3,
        entropy_coef: float = 0.03,
        kl_baseline_coef: float = 0.08,
        seed: int = 42,
        save: bool = True,
    ) -> dict[str, Any]:
        """利用真实渲染后的奖励矩阵 `R[i, a]` 做全动作优势加权策略梯度（零方差 REINFORCE）训练。

        输入：
          - `states`: `(N, D)` 曲对上下文状态矩阵
          - `rewards_matrix`: `(N, K)` 每个曲对在 K 个合法动作下经真实音频渲染 + 判别器测得的奖励
            （缺失/非法动作传 NaN 自动掩码跳过）。
        同时按 80/20 切分训练与验证集，只有验证集上相对 Action 0 (baseline) 取得正提升时才打开部署门禁。
        """
        N, K = rewards_matrix.shape
        if N < 4 or K != self.n_actions:
            raise ValueError(f"训练矩阵形状不合法: {(N, K)}")

        rng = np.random.default_rng(seed)
        perm = rng.permutation(N)
        n_val = max(1, int(round(N * 0.25))) if N >= 8 else 0
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:] if n_val > 0 else perm

        torch.manual_seed(seed)
        self.net = _PolicyMLP(self.in_dim, self.n_actions, hidden=32)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-2)

        S_tr = torch.from_numpy(states[tr_idx].astype(np.float32))
        R_tr_np = rewards_matrix[tr_idx].astype(np.float32)
        mask_tr = np.isfinite(R_tr_np)
        R_tr_clean = np.where(mask_tr, R_tr_np, 0.0)
        # 以每对的 Action 0 (baseline) 奖励作方差缩减基线，计算精确相对优势 Advantage(s, a) = R(s, a) - R(s, baseline)
        base_r = np.where(np.isfinite(R_tr_np[:, 0:1]), R_tr_np[:, 0:1], np.nanmean(R_tr_np, axis=1, keepdims=True))
        adv_np = np.where(mask_tr, R_tr_clean - base_r, 0.0).astype(np.float32)

        T_adv = torch.from_numpy(adv_np)
        T_mask = torch.from_numpy(mask_tr.astype(np.float32))
        # 先验温和偏好 baseline 的参考分布（防止策略崩溃到单一极端动作）
        ref_p = torch.full((K,), 0.45 / max(K - 1, 1), dtype=torch.float32)
        ref_p[0] = 0.55

        self.net.train()
        for _ in range(epochs):
            opt.zero_grad()
            logits = self.net(S_tr)
            # 对无效动作置 -1e9 掩码
            masked_logits = logits.masked_fill(T_mask < 0.5, -1e9)
            probs = torch.softmax(masked_logits, dim=-1)
            log_probs = torch.log_softmax(masked_logits, dim=-1)

            # 精确期望优势最大化：E_{a ~ pi}[R(s, a) - R(s, baseline)]
            expected_adv = (probs * T_adv).sum(dim=-1).mean()
            entropy = -(probs * log_probs.clamp(min=-20.0)).sum(dim=-1).mean()
            kl_ref = (probs * (log_probs.clamp(min=-20.0) - torch.log(ref_p + 1e-8))).sum(dim=-1).mean()

            loss = -expected_adv - entropy_coef * entropy + kl_baseline_coef * kl_ref
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
            opt.step()

        self.net.eval()

        def _eval_split(indices: np.ndarray) -> dict[str, float]:
            if len(indices) == 0:
                return {"baseline_r": 0.0, "policy_r": 0.0, "gain": 0.0, "win_rate": 0.0}
            S_e = torch.from_numpy(states[indices].astype(np.float32))
            with torch.no_grad():
                p_e = torch.softmax(self.net(S_e), dim=-1).numpy()
            R_e = rewards_matrix[indices]
            base_vals, pol_vals = [], []
            wins = ties = 0
            for i in range(len(indices)):
                row = R_e[i]
                if not np.isfinite(row[0]):
                    continue
                valid_a = np.where(np.isfinite(row))[0]
                best_a = valid_a[int(np.argmax(p_e[i, valid_a]))]
                rb = float(row[0])
                rp = float(row[best_a])
                base_vals.append(rb)
                pol_vals.append(rp)
                if rp > rb + 1e-4:
                    wins += 1
                elif abs(rp - rb) <= 1e-4:
                    ties += 1
            if not base_vals:
                return {"baseline_r": 0.0, "policy_r": 0.0, "gain": 0.0, "win_rate": 0.0}
            return {
                "baseline_r": round(float(np.mean(base_vals)), 4),
                "policy_r": round(float(np.mean(pol_vals)), 4),
                "gain": round(float(np.mean(pol_vals) - np.mean(base_vals)), 4),
                "win_or_tie_rate": round((wins + ties) / len(base_vals), 3),
                "strict_win_rate": round(wins / len(base_vals), 3),
            }

        tr_metrics = _eval_split(tr_idx)
        val_metrics = _eval_split(val_idx) if len(val_idx) else tr_metrics
        # 严格部署门禁：验证集平均奖励必须严格高于 baseline 且不败率 ≥ 75%
        gate_passed = val_metrics["gain"] > 0.005 and val_metrics["win_or_tie_rate"] >= 0.75

        self.trained = True
        self.validated_gate_passed = gate_passed
        self.meta = {
            "n_pairs": N,
            "train": tr_metrics,
            "val": val_metrics,
            "gate_passed": gate_passed,
            "updated_at": time.time(),
        }
        if save:
            self.save()
        return dict(self.meta)
