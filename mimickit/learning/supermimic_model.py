import gymnasium.spaces as spaces
import numpy as np
import torch

import learning.gpc_model as gpc_model
import learning.nets.net_builder as net_builder
import learning.ppo_model as ppo_model
import util.torch_util as torch_util

class SuperMimicModel(ppo_model.PPOModel):
    def __init__(self, config, env, dyn_in_size, dyn_out_size):
        self._dyn_in_size = dyn_in_size
        self._dyn_out_size = dyn_out_size
        super().__init__(config, env)
        return

    def eval_actor(self, obs):
        if (self._fsq_policy is not None):
            a_dist = self._fsq_policy(obs)
        else:
            a_dist = super().eval_actor(obs)
        return a_dist

    def get_actor_params(self):
        if (self._fsq_policy is not None):
            params = list(self._fsq_policy.parameters())
        else:
            params = super().get_actor_params()
        return params

    def get_actor_module(self):
        if (self._fsq_policy is not None):
            module = self._fsq_policy
        else:
            module = torch.nn.ModuleList([self._actor_layers, self._action_dist])
        return module

    def get_actor_hidden_params(self):
        if (self._fsq_policy is not None):
            params = self._fsq_policy.get_hidden_params()
        else:
            params = gpc_model.get_hidden_weights(self._actor_layers)
        return params

    def get_wm_hidden_params(self):
        params = gpc_model.get_hidden_weights(self._dyn_layers) + gpc_model.get_hidden_weights(self._term_layers)
        return params

    def eval_dyn(self, x):
        h = self._dyn_layers(x)
        delta = self._dyn_out(h)
        return delta

    def eval_term(self, obs, term_feat):
        in_data = torch.cat([obs, term_feat], dim=-1)
        h = self._term_layers(in_data)
        logit = self._term_out(h)
        return logit

    def get_wm_params(self):
        params = list(self._dyn_layers.parameters()) + list(self._dyn_out.parameters()) \
                + list(self._term_layers.parameters()) + list(self._term_out.parameters())
        return params

    def _build_nets(self, config, env):
        super()._build_nets(config, env)
        self._build_dyn(config, env)
        self._build_term(config, env)
        return

    def _build_actor(self, config, env):
        # with a discrete bottleneck, the reference motion is only observed through a set of quantized
        # codes, which allows the policy to later be controlled by a model that generates the codes
        latent_size = config.get("fsq_latent_size", 0)
        if (latent_size > 0):
            obs_size = int(np.prod(env.get_obs_space().shape))
            action_size = int(np.prod(env.get_action_space().shape))
            char_obs_size = env.get_char_obs_size()
            tar_obs_size = obs_size - char_obs_size
            assert(tar_obs_size > 0), "The discrete bottleneck requires observations of the reference motion"
            self._fsq_policy = gpc_model.FSQPolicy(config, char_obs_size, tar_obs_size, action_size, self._activation)
        else:
            self._fsq_policy = None
            super()._build_actor(config, env)
        return

    def _build_dyn(self, config, env):
        # the dynamics model uses smooth activations, since the policy is trained
        # with gradients that are backpropagated through the model's Jacobians
        layer_sizes = config["dyn_layers"]

        in_size = self._dyn_in_size
        layers = []
        for out_size in layer_sizes:
            curr_layer = torch.nn.Linear(in_size, out_size)
            torch.nn.init.zeros_(curr_layer.bias)

            layers.append(curr_layer)
            layers.append(torch.nn.LayerNorm(out_size))
            layers.append(torch.nn.SiLU())
            in_size = out_size

        self._dyn_layers = torch.nn.Sequential(*layers)

        # the model initially predicts no change beyond the analytic integration of the velocities
        self._dyn_out = torch.nn.Linear(in_size, self._dyn_out_size)
        torch.nn.init.zeros_(self._dyn_out.weight)
        torch.nn.init.zeros_(self._dyn_out.bias)
        return

    def _build_term(self, config, env):
        net_name = config["term_net"]
        feat_size = env.get_term_feature_size()
        feat_space = spaces.Box(low=-np.inf, high=np.inf, shape=[feat_size], dtype=np.float32)
        input_dict = {"obs": env.get_obs_space(),
                      "term_feat": feat_space}
        self._term_layers, layers_info = net_builder.build_net(net_name, input_dict,
                                                               activation=self._activation)

        layers_out_size = torch_util.calc_layers_out_size(self._term_layers)
        self._term_out = torch.nn.Linear(layers_out_size, 1)
        torch.nn.init.zeros_(self._term_out.bias)
        return
