from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import nn
from pydantic import BaseModel
import gymnasium as gym

from models.common import trunc_normal_init_
from models.layers import rms_norm, SwiGLU, Attention, RotaryEmbedding, CosSin, CastedEmbedding, CastedLinear
from models.sparse_embedding import CastedSparseEmbedding


@dataclass
class HRM_RL_Inner_Carry:
    z_H: torch.Tensor
    z_L: torch.Tensor


@dataclass
class HRM_RL_Carry:
    inner_carry: HRM_RL_Inner_Carry
    steps: torch.Tensor
    halted: torch.Tensor
    current_obs: torch.Tensor


class HRM_RL_Config(BaseModel):
    batch_size: int
    obs_space: Tuple[int, ...]
    action_space: int

    H_cycles: int
    L_cycles: int
    H_layers: int
    L_layers: int

    # Transformer config
    hidden_size: int
    expansion: float
    num_heads: int
    pos_encodings: str

    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0

    # Halting Q-learning config
    halt_max_steps: int
    halt_exploration_prob: float

    forward_dtype: str = "float32"


class HRM_RL_Block(nn.Module):
    def __init__(self, config: HRM_RL_Config) -> None:
        super().__init__()
        self.self_attn = Attention(
            hidden_size=config.hidden_size,
            head_dim=config.hidden_size // config.num_heads,
            num_heads=config.num_heads,
            num_key_value_heads=config.num_heads,
            causal=False
        )
        self.mlp = SwiGLU(
            hidden_size=config.hidden_size,
            expansion=config.expansion,
        )
        self.norm_eps = config.rms_norm_eps

    def forward(self, cos_sin: CosSin, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = rms_norm(hidden_states + self.self_attn(cos_sin=cos_sin, hidden_states=hidden_states), variance_epsilon=self.norm_eps)
        hidden_states = rms_norm(hidden_states + self.mlp(hidden_states), variance_epsilon=self.norm_eps)
        return hidden_states


class HRM_RL_ReasoningModule(nn.Module):
    def __init__(self, layers: List[HRM_RL_Block]):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)

    def forward(self, hidden_states: torch.Tensor, input_injection: torch.Tensor, **kwargs) -> torch.Tensor:
        hidden_states = hidden_states + input_injection
        for layer in self.layers:
            hidden_states = layer(hidden_states=hidden_states, **kwargs)
        return hidden_states


class CnnEncoder(nn.Module):
    """A simple CNN to encode image observations."""
    def __init__(self, obs_space: Tuple[int, ...], output_dim: int):
        super().__init__()
        # Assuming obs_space is (C, H, W)
        c, h, w = obs_space
        self.cnn = nn.Sequential(
            nn.Conv2d(c, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Calculate the flattened size
        with torch.no_grad():
            dummy_input = torch.zeros(1, c, h, w)
            cnn_output_dim = self.cnn(dummy_input).shape[1]

        self.linear = nn.Linear(cnn_output_dim, output_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(obs))


class HRM_RL_Inner(nn.Module):
    def __init__(self, config: HRM_RL_Config) -> None:
        super().__init__()
        self.config = config
        self.forward_dtype = getattr(torch, self.config.forward_dtype)

        # I/O
        if len(config.obs_space) == 3: # Image observation
            self.obs_encoder = CnnEncoder(config.obs_space, config.hidden_size)
        else: # Vector observation
            obs_dim = math.prod(config.obs_space)
            self.obs_encoder = CastedLinear(obs_dim, self.config.hidden_size, bias=True)

        self.policy_head = CastedLinear(self.config.hidden_size, self.config.action_space, bias=False)
        self.value_head  = CastedLinear(self.config.hidden_size, 1, bias=False)
        self.q_head      = CastedLinear(self.config.hidden_size, 2, bias=True)

        # Positional encodings (if needed)
        self.seq_len = 1 # We process one observation at a time
        if self.config.pos_encodings == "rope":
            self.rotary_emb = RotaryEmbedding(dim=self.config.hidden_size // self.config.num_heads,
                                              max_position_embeddings=self.seq_len,
                                              base=self.config.rope_theta)
        elif self.config.pos_encodings == "learned":
            self.embed_pos = CastedEmbedding(self.seq_len, self.config.hidden_size, init_std=1.0/math.sqrt(self.config.hidden_size), cast_to=self.forward_dtype)
        else:
            # No explicit pos encoding needed for single observation
            pass

        # Reasoning Layers
        self.H_level = HRM_RL_ReasoningModule(layers=[HRM_RL_Block(self.config) for _i in range(self.config.H_layers)])
        self.L_level = HRM_RL_ReasoningModule(layers=[HRM_RL_Block(self.config) for _i in range(self.config.L_layers)])

        # Initial states
        self.H_init = nn.Parameter(trunc_normal_init_(torch.empty(1, 1, self.config.hidden_size, dtype=self.forward_dtype), std=1), requires_grad=True)
        self.L_init = nn.Parameter(trunc_normal_init_(torch.empty(1, 1, self.config.hidden_size, dtype=self.forward_dtype), std=1), requires_grad=True)


        # Q head special init
        with torch.no_grad():
            self.q_head.weight.zero_()
            self.q_head.bias.fill_(-5)

    def _encode_observation(self, obs: torch.Tensor):
        # The observation encoder handles both image and vector inputs
        embedding = self.obs_encoder(obs.to(self.forward_dtype))
        # Add a sequence dimension
        embedding = embedding.unsqueeze(1)
        return embedding

    def empty_carry(self, batch_size: int):
        return HRM_RL_Inner_Carry(
            z_H=torch.empty(batch_size, self.seq_len, self.config.hidden_size, dtype=self.forward_dtype),
            z_L=torch.empty(batch_size, self.seq_len, self.config.hidden_size, dtype=self.forward_dtype),
        )

    def reset_carry(self, reset_flag: torch.Tensor, carry: HRM_RL_Inner_Carry):
        reset_flag = reset_flag.view(-1, 1, 1)
        return HRM_RL_Inner_Carry(
            z_H=torch.where(reset_flag, self.H_init, carry.z_H),
            z_L=torch.where(reset_flag, self.L_init, carry.z_L),
        )

    def forward(self, carry: HRM_RL_Inner_Carry, obs: torch.Tensor) -> Tuple[HRM_RL_Inner_Carry, Dict[str, torch.Tensor]]:
        seq_info = dict(
            cos_sin=self.rotary_emb() if hasattr(self, "rotary_emb") else None,
        )

        input_embeddings = self._encode_observation(obs)

        # Forward iterations
        with torch.no_grad():
            z_H, z_L = carry.z_H, carry.z_L
            for _H_step in range(self.config.H_cycles):
                for _L_step in range(self.config.L_cycles):
                    if not ((_H_step == self.config.H_cycles - 1) and (_L_step == self.config.L_cycles - 1)):
                        z_L = self.L_level(z_L, z_H + input_embeddings, **seq_info)
                if not (_H_step == self.config.H_cycles - 1):
                    z_H = self.H_level(z_H, z_L, **seq_info)

        assert not z_H.requires_grad and not z_L.requires_grad

        # 1-step grad
        z_L = self.L_level(z_L, z_H + input_embeddings, **seq_info)
        z_H = self.H_level(z_H, z_L, **seq_info)

        new_carry = HRM_RL_Inner_Carry(z_H=z_H.detach(), z_L=z_L.detach())

        # Squeeze sequence dimension before heads
        z_H_flat = z_H.squeeze(1)

        # Heads
        policy_logits = self.policy_head(z_H_flat)
        value = self.value_head(z_H_flat).squeeze(-1)
        q_logits = self.q_head(z_H_flat).to(torch.float32)

        outputs = {
            "policy_logits": policy_logits,
            "value": value,
            "q_halt_logits": q_logits[..., 0],
            "q_continue_logits": q_logits[..., 1],
        }

        return new_carry, outputs


class HRM_RL(nn.Module):
    """ACT wrapper for RL."""

    def __init__(self, config_dict: dict):
        super().__init__()
        self.config = HRM_RL_Config(**config_dict)
        self.inner = HRM_RL_Inner(self.config)

    def initial_carry(self, batch_size: int):
        return HRM_RL_Carry(
            inner_carry=self.inner.empty_carry(batch_size),
            steps=torch.zeros((batch_size, ), dtype=torch.int32),
            halted=torch.ones((batch_size, ), dtype=torch.bool),
            current_obs=torch.empty((batch_size,) + self.config.obs_space, dtype=torch.float32)
        )

    def forward(self, carry: HRM_RL_Carry, obs: torch.Tensor, dones: torch.Tensor) -> Tuple[HRM_RL_Carry, Dict[str, torch.Tensor]]:
        # Reset carry for episodes that are done
        # The `halted` flag from the previous step is equivalent to `dones` in an RL loop
        new_inner_carry = self.inner.reset_carry(dones, carry.inner_carry)

        # If the episode was done (halted), reset steps to 0, otherwise keep counting
        new_steps = torch.where(dones, 0, carry.steps)

        # Update the observation to be processed
        # If the episode was done, use the new observation, otherwise keep the old one (for ACT)
        current_obs = torch.where(dones.view((-1, ) + (1, ) * (obs.ndim - 1)), obs, carry.current_obs)

        # Forward inner model
        new_inner_carry, outputs = self.inner(new_inner_carry, current_obs)

        with torch.no_grad():
            new_steps = new_steps + 1
            is_last_step = new_steps >= self.config.halt_max_steps

            halted = is_last_step

            if self.training and (self.config.halt_max_steps > 1):
                halted = halted | (outputs["q_halt_logits"] > outputs["q_continue_logits"])

                # Exploration
                min_halt_steps = (torch.rand_like(outputs["q_halt_logits"]) < self.config.halt_exploration_prob) * torch.randint_like(new_steps, low=2, high=self.config.halt_max_steps + 1)
                halted = halted & (new_steps >= min_halt_steps)

                # Compute target Q for ACT
                _, next_outputs = self.inner(new_inner_carry, current_obs)
                next_q_halt_logits = next_outputs["q_halt_logits"]
                next_q_continue_logits = next_outputs["q_continue_logits"]

                outputs["target_q_continue"] = torch.sigmoid(torch.where(is_last_step, next_q_halt_logits, torch.maximum(next_q_halt_logits, next_q_continue_logits)))

        # The model is only "done" with its computation if it halts.
        # This is the signal for the RL loop to provide a new observation.
        outputs["halted"] = halted

        new_carry = HRM_RL_Carry(new_inner_carry, new_steps, halted, current_obs)
        return new_carry, outputs

    def evaluate_batch(self, obs_seq: torch.Tensor, initial_carry: HRM_RL_Carry, dones_seq: torch.Tensor):
        """
        Evaluate a batch of sequences for PPO training.
        This method unrolls the model over a sequence of observations.

        Args:
            obs_seq (Tensor): A tensor of observations with shape (seq_len, batch_size, ...).
            initial_carry (HRM_RL_Carry): The initial recurrent state for the batch.
            dones_seq (Tensor): A tensor of done flags with shape (seq_len, batch_size).

        Returns:
            A tuple of (policy_logits, values).
        """

        carry = initial_carry
        all_policy_logits = []
        all_values = []

        for i in range(obs_seq.shape[0]):
            obs = obs_seq[i]
            dones = dones_seq[i]

            # The forward pass for evaluation during training does not need the ACT part,
            # it just needs to compute the policy and value for the given state.
            # We can simplify the forward pass for this case, or just ignore the ACT outputs.

            # For simplicity, we use the standard forward pass and just extract what we need.
            # The `dones` here are important to reset the carry within the sequence.
            carry, outputs = self.forward(carry, obs, dones)

            all_policy_logits.append(outputs['policy_logits'])
            all_values.append(outputs['value'])

        return torch.stack(all_policy_logits), torch.stack(all_values)

    def forward_actor_critic(self, obs: torch.Tensor):
        """
        A simplified forward pass for the actor-critic evaluation during PPO updates.
        This pass is non-recurrent and is a common simplification for PPO with RNNs.
        It uses the initial hidden state for all observations in the batch.
        """
        # This is a simplification. It uses the initial (zero) hidden state for each forward pass.
        # It won't capture dependencies within the minibatch, but it allows the use of standard PPO.
        batch_size = obs.shape[0]

        # We need a temporary carry for this forward pass.
        # We use the learned initial state, but we don't propagate it.
        z_H = self.inner.H_init.expand(batch_size, self.inner.seq_len, -1)
        z_L = self.inner.L_init.expand(batch_size, self.inner.seq_len, -1)

        carry = HRM_RL_Inner_Carry(z_H=z_H, z_L=z_L)

        # We can call the inner forward pass directly.
        _, outputs = self.inner.forward(carry, obs)

        return outputs['policy_logits'], outputs['value']
