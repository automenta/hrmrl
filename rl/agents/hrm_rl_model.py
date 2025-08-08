import gymnasium as gym
import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

from models.hrm.hrm_act_v1 import (
    HierarchicalReasoningModel_ACTV1,
    HierarchicalReasoningModel_ACTV1Carry,
    HierarchicalReasoningModel_ACTV1InnerCarry,
)


class HRM_RL(nn.Module):
    def __init__(
        self,
        obs_space: gym.spaces.MultiDiscrete,
        action_space: gym.spaces.Discrete,
        hrm_config: DictConfig,
        mode: str = "actor_critic",
        stateful: bool = False,
    ):
        """
        A wrapper for the Hierarchical Reasoning Model to be used as a
        policy/value network in RL.

        :param obs_space: The (discretized) observation space of the
            environment.
        :param action_space: The action space of the environment.
        :param hrm_config: A DictConfig from Hydra with the configuration for
            the HRM model.
        :param mode: One of 'actor_critic', 'actor_only', 'critic_only'.
            Determines the output of the forward pass.
        :param stateful: If True, the model maintains a recurrent state
            across calls.
        """
        super().__init__()

        if mode not in ["actor_critic", "actor_only", "critic_only"]:
            raise ValueError(f"Invalid mode: {mode}")

        self.obs_space = obs_space
        self.action_space = action_space
        self.hrm_config = hrm_config
        self.mode = mode
        self.stateful = stateful

        # Convert DictConfig to a regular dict for the downstream model
        self.hrm_config_dict = OmegaConf.to_container(hrm_config, resolve=True)

        # Add forward_dtype if not specified, for compatibility with the model
        if "forward_dtype" not in self.hrm_config_dict:
            if torch.cuda.is_bf16_supported():
                self.hrm_config_dict["forward_dtype"] = "bfloat16"
            else:
                self.hrm_config_dict["forward_dtype"] = "float32"

        import numpy as np

        if isinstance(obs_space, gym.spaces.MultiDiscrete):
            vocab_size = int(obs_space.nvec[0])
            seq_len = len(obs_space.nvec)
        elif isinstance(obs_space, gym.spaces.Box) and obs_space.dtype == np.uint8:
            if len(obs_space.shape) != 1:
                raise ValueError(
                    "HRM_RL with Box obs space requires a 1D flattened input."
                )
            vocab_size = 256
            seq_len = np.prod(obs_space.shape).item()
        else:
            raise ValueError(
                "HRM_RL requires a MultiDiscrete or "
                "flattened uint8 Box observation space."
            )

        self.hrm_config_dict.update(
            {
                "vocab_size": vocab_size,
                "seq_len": seq_len,
                "puzzle_emb_ndim": 0,
                "num_puzzle_identifiers": 1,
                "batch_size": self.hrm_config_dict.get("batch_size", 1),
            }
        )

        self.hrm = HierarchicalReasoningModel_ACTV1(self.hrm_config_dict)

        hidden_size = self.hrm_config_dict["hidden_size"]
        if self.mode in ["actor_critic", "actor_only"]:
            self.policy_head = nn.Linear(hidden_size, self.action_space.n)
        if self.mode in ["actor_critic", "critic_only"]:
            self.value_head = nn.Linear(hidden_size, 1)

    def forward(self, obs: torch.Tensor, carry: tuple | None = None):
        """
        Performs a forward pass through the HRM model.

        :param obs: A tensor of discretized observations.
                    Shape: (batch_size, obs_dim)
        :param carry: The recurrent state from the previous step. If None, it
                      is initialized. Used only when self.stateful is True.
        :return: The output depends on `self.mode` and `self.stateful`.
                 - If stateful: `(output, new_carry)`
                 - If not stateful: `output`
                 `output` can be `(logits, value)`, `logits`, or `value`.
        """
        batch_size = obs.shape[0]
        dummy_puzzle_ids = torch.zeros(batch_size, dtype=torch.int64, device=obs.device)
        batch_dict = {"inputs": obs, "puzzle_identifiers": dummy_puzzle_ids}

        if not self.stateful or carry is None:
            carry = self.hrm.initial_carry(batch_dict)

        new_carry, _ = self.hrm(carry, batch_dict)

        z_H = new_carry.inner_carry.z_H
        hidden_state = z_H[:, 0]

        policy_logits = None
        if self.mode in ["actor_critic", "actor_only"]:
            policy_logits = self.policy_head(
                hidden_state.to(self.policy_head.weight.dtype)
            )

        value = None
        if self.mode in ["actor_critic", "critic_only"]:
            value = self.value_head(
                hidden_state.to(self.value_head.weight.dtype)
            ).squeeze(-1)

        if self.mode == "actor_critic":
            output = (policy_logits, value)
        elif self.mode == "actor_only":
            output = policy_logits
        elif self.mode == "critic_only":
            output = value
        else:
            raise ValueError(f"Invalid mode: {self.mode}")

        if self.stateful:
            return output, new_carry
        else:
            return output

    def get_initial_carry(self, batch_size=1):
        """Returns the initial recurrent state (carry) for the HRM model."""
        device = next(self.parameters()).device
        dummy_obs = torch.zeros(
            batch_size,
            self.hrm_config_dict["seq_len"],
            device=device,
            dtype=torch.int64,
        )
        dummy_puzzle_ids = torch.zeros(batch_size, dtype=torch.int64, device=device)
        batch_dict = {"inputs": dummy_obs, "puzzle_identifiers": dummy_puzzle_ids}
        return self.hrm.initial_carry(batch_dict)

    @staticmethod
    def stack_carries(carries: list):
        """Stacks a list of carry objects into a single batched carry object."""
        if not carries or carries[0] is None:
            return None

        # Each element is a HierarchicalReasoningModel_ACTV1Carry
        inner_carries = [c.inner_carry for c in carries]
        z_H = torch.cat([ic.z_H for ic in inner_carries], dim=0)
        z_L = torch.cat([ic.z_L for ic in inner_carries], dim=0)
        stacked_inner_carry = HierarchicalReasoningModel_ACTV1InnerCarry(
            z_H=z_H, z_L=z_L
        )

        steps = torch.cat([c.steps for c in carries], dim=0)
        halted = torch.cat([c.halted for c in carries], dim=0)

        # For current_data, we need to stack each tensor in the dict.
        # Assuming the dict keys are consistent.
        current_data_keys = carries[0].current_data.keys()
        stacked_current_data = {
            key: torch.cat([c.current_data[key] for c in carries], dim=0)
            for key in current_data_keys
        }

        return HierarchicalReasoningModel_ACTV1Carry(
            inner_carry=stacked_inner_carry,
            steps=steps,
            halted=halted,
            current_data=stacked_current_data,
        )
