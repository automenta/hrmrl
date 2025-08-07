import torch
import torch.nn as nn
import gymnasium as gym
from typing import Dict, Optional
import sys
import os

from models.hrm.hrm_act_v1 import HierarchicalReasoningModel_ACTV1

# Add the root directory to the python path to allow imports from `models`.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

def get_default_hrm_config():
    """
    Returns a default configuration dictionary for the HRM model.
    """
    return {
        "H_cycles": 2,
        "L_cycles": 2,
        "H_layers": 4,
        "L_layers": 4,
        "hidden_size": 512,
        "expansion": 4.0,
        "num_heads": 8,
        "pos_encodings": "rope",
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "halt_max_steps": 16,
        "halt_exploration_prob": 0.1,
        "forward_dtype": "bfloat16" if torch.cuda.is_bf16_supported() else "float32",
    }

class HRM_RL(nn.Module):
    def __init__(
        self,
        obs_space: gym.spaces.MultiDiscrete,
        action_space: gym.spaces.Discrete,
        hrm_config: Optional[Dict] = None,
    ):
        """
        A wrapper for the Hierarchical Reasoning Model to be used as a
        policy/value network in RL.
        :param obs_space: The (discretized) observation space of the environment.
        :param action_space: The action space of the environment.
        :param hrm_config: A dictionary with the configuration for the HRM model.
                           If None, a default configuration will be used.
        """
        super().__init__()

        self.obs_space = obs_space
        self.action_space = action_space

        if hrm_config is None:
            self.hrm_config_dict = get_default_hrm_config()
        else:
            self.hrm_config_dict = hrm_config

        if not isinstance(obs_space, gym.spaces.MultiDiscrete):
            raise ValueError(
                "HRM_RL requires a MultiDiscrete observation space. "
                "Please use a wrapper like DiscretizingWrapper."
            )

        # The HRM model expects a vocab_size, which is the number of unique
        # tokens. For our discretized observations, this is the number of bins.
        # We assume all dimensions of MultiDiscrete have the same number of bins.
        vocab_size = int(self.obs_space.nvec[0])
        seq_len = len(self.obs_space.nvec)

        # Update the config with observation and action space info
        self.hrm_config_dict["vocab_size"] = vocab_size
        self.hrm_config_dict["seq_len"] = seq_len
        self.hrm_config_dict["puzzle_emb_ndim"] = 0
        self.hrm_config_dict["num_puzzle_identifiers"] = 1  # must be > 0

        # The HRM config requires a batch_size, but it's only used for
        # initializing the sparse puzzle embedding, which we have disabled. We
        # set it to a placeholder.
        if "batch_size" not in self.hrm_config_dict:
            self.hrm_config_dict["batch_size"] = 1

        self.hrm = HierarchicalReasoningModel_ACTV1(self.hrm_config_dict)

        # Define actor and critic heads
        hidden_size = self.hrm_config_dict["hidden_size"]
        self.policy_head = nn.Linear(hidden_size, self.action_space.n)
        self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Performs a forward pass through the HRM model to get policy logits and a
        state value.
        :param obs: A tensor of discretized observations.
                    Shape: (batch_size, obs_dim)
        :return: A tuple containing the policy logits and the state value.
        """
        batch_size = obs.shape[0]

        # The HRM model expects a dictionary as input. We don't use puzzle
        # identifiers, so we pass a dummy tensor.
        dummy_puzzle_ids = torch.zeros(
            batch_size, dtype=torch.int64, device=obs.device
        )
        batch_dict = {"inputs": obs, "puzzle_identifiers": dummy_puzzle_ids}

        # The HRM model is stateful. For a simple stateless policy, we
        # initialize the state (carry) on each forward pass. The model will
        # perform its internal reasoning within this single call.
        carry = self.hrm.initial_carry(batch_dict)

        new_carry, _ = self.hrm(carry, batch_dict)

        # The final hidden state of the high-level module is in the new_carry.
        z_H = new_carry.inner_carry.z_H

        # We use the representation of the first position for the policy and
        # value heads. This is consistent with how the original model's q_head
        # works.
        hidden_state = z_H[:, 0]

        # Get policy logits and value
        policy_logits = self.policy_head(
            hidden_state.to(self.policy_head.weight.dtype)
        )
        value = self.value_head(hidden_state.to(self.value_head.weight.dtype))

        return policy_logits, value.squeeze(-1)
