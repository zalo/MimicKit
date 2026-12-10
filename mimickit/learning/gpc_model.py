import gymnasium.spaces as spaces
import math
import numpy as np
import torch
import yaml

import learning.base_model as base_model
import learning.distribution_gaussian_diag as distribution_gaussian_diag
import learning.nets.net_builder as net_builder
import util.torch_util as torch_util

###==================finite scalar quantization====================###

def fsq_quantize(e, levels):
    # quantizes each scalar to one of a fixed number of levels, the gradients are
    # passed through the rounding with a straight-through estimator
    # the codes are scaled to lie between [-1, 1]
    half = 0.5 * (levels - 1)
    z = half * torch.tanh(e)
    codes = z + (torch.round(z) - z).detach()
    codes = codes / half
    return codes

def codes_to_tokens(codes, levels, group):
    # packs groups of consecutive codes into tokens, each token therefore has a vocabulary of levels^group
    half = 0.5 * (levels - 1)
    idx = torch.round(codes * half + half).type(torch.long)
    idx = idx.reshape(idx.shape[:-1] + (idx.shape[-1] // group, group))
    basis = levels ** torch.arange(group, device=codes.device)
    tokens = torch.sum(idx * basis, dim=-1)
    return tokens

def tokens_to_codes(tokens, levels, group):
    half = 0.5 * (levels - 1)
    basis = levels ** torch.arange(group, device=tokens.device)
    digits = torch.div(tokens.unsqueeze(-1), basis, rounding_mode="floor") % levels
    codes = (digits.type(torch.float) - half) / half
    codes = codes.reshape(tokens.shape[:-1] + (tokens.shape[-1] * group,))
    return codes

def _build_box_space(size):
    return spaces.Box(low=-np.inf, high=np.inf, shape=[int(size)], dtype=np.float32)


def get_hidden_weights(layers):
    # weight matrices of the layers of a network, excluding the first layer.
    # The output layer of a network is built separately, and is therefore not included.
    linears = [m for m in layers.modules() if isinstance(m, torch.nn.Linear)]
    weights = [m.weight for m in linears[1:]]
    return weights


class FSQPolicy(torch.nn.Module):
    # A tracking policy with a discrete bottleneck. The encoder maps the target frames from the
    # reference motion to a set of quantized codes, and the decoder then maps the codes and the
    # state of the character to an action.
    def __init__(self, config, char_obs_size, tar_obs_size, action_size, activation, build_encoder=True):
        super().__init__()
        self._char_obs_size = int(char_obs_size)
        self._latent_size = config["fsq_latent_size"]
        self._levels = config.get("fsq_levels", 7)

        if (build_encoder):
            enc_net = config["enc_net"]
            input_dict = {"tar_obs": _build_box_space(tar_obs_size)}
            self._enc_layers, _ = net_builder.build_net(enc_net, input_dict, activation=activation)
            layers_out_size = torch_util.calc_layers_out_size(self._enc_layers)
            self._enc_out = torch.nn.Linear(layers_out_size, self._latent_size)
            torch.nn.init.zeros_(self._enc_out.bias)

        dec_net = config["actor_net"]
        input_dict = {"obs": _build_box_space(char_obs_size),
                      "z": _build_box_space(self._latent_size)}
        self._dec_layers, _ = net_builder.build_net(dec_net, input_dict, activation=activation)
        layers_out_size = torch_util.calc_layers_out_size(self._dec_layers)

        std_type = distribution_gaussian_diag.StdType[config["actor_std_type"]]
        self._action_dist = distribution_gaussian_diag.DistributionGaussianDiagBuilder(layers_out_size, action_size,
                                                                std_type=std_type, init_std=config["action_std"],
                                                                init_output_scale=config["actor_init_output_scale"])
        return

    def get_char_obs_size(self):
        return self._char_obs_size

    def get_hidden_params(self):
        params = get_hidden_weights(self._dec_layers)
        if (hasattr(self, "_enc_layers")):
            params = params + get_hidden_weights(self._enc_layers)
        return params

    def get_latent_size(self):
        return self._latent_size

    def get_levels(self):
        return self._levels

    def split_obs(self, obs):
        char_obs = obs[..., :self._char_obs_size]
        tar_obs = obs[..., self._char_obs_size:]
        return char_obs, tar_obs

    def encode(self, tar_obs):
        h = self._enc_layers(tar_obs)
        e = self._enc_out(h)
        codes = fsq_quantize(e, self._levels)
        return codes

    def decode(self, char_obs, codes):
        in_data = torch.cat([char_obs, codes], dim=-1)
        h = self._dec_layers(in_data)
        a_dist = self._action_dist(h)
        return a_dist

    def forward(self, obs):
        char_obs, tar_obs = self.split_obs(obs)
        codes = self.encode(tar_obs)
        a_dist = self.decode(char_obs, codes)
        return a_dist


###==================prior over the codes====================###

class TaskAdapter(torch.nn.Module):
    # low-rank adapter for a transformer layer, where the activations in the low-rank space
    # are modulated by the task observations. The magnitude of the adapter is initialized to 0,
    # so that the adapted model is initially identical to the original model.
    def __init__(self, width, task_size, rank, alpha):
        super().__init__()
        self._A = torch.nn.Parameter(torch.randn(width, rank) / math.sqrt(width))
        self._B = torch.nn.Parameter(1e-4 * torch.randn(rank, width))
        self._m = torch.nn.Parameter(torch.zeros(1, width))
        self._scale = alpha / rank

        self._gamma = torch.nn.Linear(task_size, rank)
        self._beta = torch.nn.Linear(task_size, rank)
        torch.nn.init.zeros_(self._gamma.weight)
        torch.nn.init.ones_(self._gamma.bias)
        torch.nn.init.zeros_(self._beta.weight)
        torch.nn.init.zeros_(self._beta.bias)
        return

    def forward(self, x, task_obs):
        h = torch.matmul(x, self._A) * self._gamma(task_obs).unsqueeze(-2) + self._beta(task_obs).unsqueeze(-2)
        out = self._scale * torch.matmul(h, self._B)
        out = out / (torch.linalg.norm(out, dim=-1, keepdim=True) + 1e-6)
        return self._m * out


class PriorLayer(torch.nn.Module):
    # transformer layer with causal attention, where the normalization is applied after each residual
    def __init__(self, width, ff_size, num_heads, dropout):
        super().__init__()
        self._num_heads = num_heads
        self._qkv = torch.nn.Linear(width, 3 * width)
        self._attn_out = torch.nn.Linear(width, width)
        self._ff0 = torch.nn.Linear(width, ff_size)
        self._ff1 = torch.nn.Linear(ff_size, width)
        self._norm0 = torch.nn.LayerNorm(width)
        self._norm1 = torch.nn.LayerNorm(width)
        self._dropout = torch.nn.Dropout(dropout)
        return

    def forward(self, x, mask):
        n, l, d = x.shape
        h = self._num_heads
        q, k, v = self._qkv(x).reshape(n, l, 3, h, d // h).permute(2, 0, 3, 1, 4)
        w = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(d // h)
        w = torch.softmax(w + mask[:l, :l], dim=-1)
        attn = torch.matmul(self._dropout(w), v).transpose(1, 2).reshape(n, l, d)

        x = self._norm0(x + self._dropout(self._attn_out(attn)))
        ff = self._ff1(self._dropout(torch.nn.functional.gelu(self._ff0(x))))
        x = self._norm1(x + self._dropout(ff))
        return x

    def step(self, x, cache):
        # evaluates the layer for one new position, x: [batch, 1, width], given the cached 
        # keys and values of the previous positions. Dropout is not applied.
        n, _, d = x.shape
        h = self._num_heads
        q, k, v = self._qkv(x).reshape(n, 1, 3, h, d // h).permute(2, 0, 3, 1, 4)
        if (cache is not None):
            k = torch.cat([cache[0], k], dim=-2)
            v = torch.cat([cache[1], v], dim=-2)

        w = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(d // h)
        w = torch.softmax(w, dim=-1)
        attn = torch.matmul(w, v).transpose(1, 2).reshape(n, 1, d)

        x = self._norm0(x + self._attn_out(attn))
        ff = self._ff1(torch.nn.functional.gelu(self._ff0(x)))
        x = self._norm1(x + ff)
        return x, (k, v)


class CodePrior(torch.nn.Module):
    # An autoregressive model of the tokens that a tracking policy selects, given the state of
    # the character. The sequence consists of the observation, followed by the tokens of the
    # current timestep. Position k of the sequence predicts token k.
    def __init__(self, config, obs_size, vocab_size, num_tokens, obs_idx=None):
        super().__init__()
        width = config["prior_width"]
        ff_size = config["prior_ff_size"]
        num_layers = config["prior_layers"]
        num_heads = config["prior_heads"]
        dropout = config.get("prior_dropout", 0.1)

        self._num_tokens = num_tokens
        self._vocab_size = vocab_size

        # the model can be restricted to a subset of the observation features
        if (obs_idx is not None):
            self.register_buffer("_obs_idx", obs_idx, persistent=False)
            obs_size = obs_idx.shape[0]
        else:
            self._obs_idx = None

        self._obs_enc = torch.nn.Sequential(torch.nn.Linear(obs_size, width),
                                            torch.nn.GELU(),
                                            torch.nn.Linear(width, width))
        self._token_embed = torch.nn.Embedding(vocab_size, width)
        self._pos_embed = torch.nn.Parameter(0.02 * torch.randn(1, num_tokens, width))
        self._layers = torch.nn.ModuleList([PriorLayer(width, ff_size, num_heads, dropout)
                                            for _ in range(num_layers)])
        self._head = torch.nn.Linear(width, vocab_size)

        mask = torch.triu(torch.full([num_tokens, num_tokens], -torch.inf), diagonal=1)
        self.register_buffer("_mask", mask, persistent=False)

        self._adapters = None
        return

    def _encode_obs(self, obs):
        if (self._obs_idx is not None):
            obs = obs[..., self._obs_idx]
        return self._obs_enc(obs)

    def get_width(self):
        return self._head.in_features

    def get_num_tokens(self):
        return self._num_tokens

    def has_adapters(self):
        return self._adapters is not None

    def build_adapters(self, task_size, rank, alpha):
        width = self.get_width()
        self._adapters = torch.nn.ModuleList([TaskAdapter(width, task_size, rank, alpha)
                                              for _ in self._layers])
        return

    def get_adapter_params(self):
        return list(self._adapters.parameters())

    def get_base_params(self):
        params = list(self._obs_enc.parameters()) + list(self._token_embed.parameters()) + [self._pos_embed] \
                + list(self._layers.parameters()) + list(self._head.parameters())
        return params

    def eval_logits(self, obs, tokens, task_obs=None):
        # tokens: [batch, num_prev_tokens], returns the logits for the first (num_prev_tokens + 1) tokens
        # if the task observations are given, then the adapters are applied to the layers
        ctx = self._encode_obs(obs).unsqueeze(-2)
        x = torch.cat([ctx, self._token_embed(tokens)], dim=-2)
        x = x + self._pos_embed[:, :x.shape[-2]]

        for i, layer in enumerate(self._layers):
            y = layer(x, self._mask)
            if (task_obs is not None):
                y = y + self._adapters[i](x, task_obs)
            x = y

        logits = self._head(x).type(torch.float)
        return logits

    def eval_logits_teacher(self, obs, tokens, task_obs=None):
        # the logits of all of the tokens, where each token is conditioned on the tokens that precede it
        return self.eval_logits(obs, tokens[..., :-1], task_obs)

    def sample(self, obs, task_obs=None, top_p=1.0, temperature=1.0, return_logits=False):
        # samples the tokens one at a time, the keys and values of the previous positions are cached
        # returns the tokens, and their log-likelihood under the full distribution
        all_logits = []
        x = self._encode_obs(obs).unsqueeze(-2) + self._pos_embed[:, 0:1]
        caches = [None] * len(self._layers)
        tokens = []
        logp = 0.0

        for k in range(self._num_tokens):
            for i, layer in enumerate(self._layers):
                y, caches[i] = layer.step(x, caches[i])
                if (task_obs is not None):
                    y = y + self._adapters[i](x, task_obs)
                x = y

            logits = self._head(x.squeeze(-2)).type(torch.float)
            all_logits.append(logits)
            tok = sample_nucleus(logits, top_p, temperature)
            tok_logp = torch.log_softmax(logits, dim=-1)
            logp = logp + torch.gather(tok_logp, -1, tok.unsqueeze(-1)).squeeze(-1)
            tokens.append(tok)

            if (k < self._num_tokens - 1):
                x = self._token_embed(tok).unsqueeze(-2) + self._pos_embed[:, k + 1:k + 2]

        tokens = torch.stack(tokens, dim=-1)
        if (return_logits):
            return tokens, logp, torch.stack(all_logits, dim=-2)
        return tokens, logp


def sample_nucleus(logits, top_p, temperature):
    # samples from the smallest set of the most likely tokens that has a total probability of at least top_p
    probs = torch.softmax(logits / temperature, dim=-1)
    if (top_p < 1.0):
        sorted_probs, idx = torch.sort(probs, dim=-1, descending=True)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        keep = (cum_probs - sorted_probs) <= top_p
        sorted_probs = torch.where(keep, sorted_probs, 0.0)
        sorted_tok = torch.multinomial(sorted_probs, 1)
        tok = torch.gather(idx, -1, sorted_tok).squeeze(-1)
    else:
        tok = torch.multinomial(probs, 1).squeeze(-1)
    return tok


class GPCModel(base_model.BaseModel):
    # The model consists of a frozen tracking policy, and a prior over the codes of the tracking policy.
    # The observations are expected to start with the observations of the character's state,
    # which have the same features as the ones that were used to train the tracking policy.
    def __init__(self, config, env, tracker_config, tar_obs_size, task_obs_size=0):
        super().__init__(config, env)

        action_size = int(np.prod(env.get_action_space().shape))
        char_obs_size = env.get_char_obs_size()
        build_encoder = tar_obs_size > 0

        self._group_size = config.get("token_group_size", 4)
        self._tracker = FSQPolicy(tracker_config, char_obs_size, tar_obs_size, action_size,
                                  self._activation, build_encoder=build_encoder)
        self._tracker.requires_grad_(False)

        latent_size = self._tracker.get_latent_size()
        assert(latent_size % self._group_size == 0)
        num_tokens = latent_size // self._group_size
        vocab_size = self._tracker.get_levels() ** self._group_size
        # the history of the character's observations can be withheld from the prior, so that only the
        # decoder observes the history, a prior that is cloned from the tracker's rollouts is less robust
        # with the history, since the history is different once the prior is in control of the character
        prior_obs_idx = None
        if (not config.get("prior_obs_history", True)):
            base_size = env.get_base_char_obs_size()
            hist_size = env.get_char_obs_history() * base_size
            prior_obs_idx = torch.cat([torch.arange(0, base_size), torch.arange(base_size + hist_size, char_obs_size)])
        self._prior = CodePrior(config, char_obs_size, vocab_size, num_tokens, obs_idx=prior_obs_idx)

        # normalization of the tracking policy's observations
        obs_size = char_obs_size + tar_obs_size
        self.register_buffer("_tracker_obs_mean", torch.zeros([obs_size]))
        self.register_buffer("_tracker_obs_std", torch.ones([obs_size]))

        if (task_obs_size > 0):
            self._prior.build_adapters(task_obs_size, config["adapter_rank"], config["adapter_alpha"])
            self._build_critic(config, env)
        return

    def train(self, mode=True):
        super().train(mode)
        self._tracker.eval()
        if (self._prior.has_adapters()):
            # the prior is frozen when training the adapters
            self._prior.eval()
        return self

    def get_char_obs_size(self):
        return self._tracker.get_char_obs_size()

    def get_prior(self):
        return self._prior

    def load_tracker(self, state_dict):
        # loads the parameters of the tracking policy from the parameters of a SuperMimic agent
        # the moving average of the policy's parameters is used when it is available
        prefix = "_ema_actor."
        if (not any([k.startswith(prefix) for k in state_dict.keys()])):
            prefix = "_model._fsq_policy."
        tracker_dict = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
        assert(len(tracker_dict) > 0), "The model does not contain a tracking policy with a discrete bottleneck"
        tracker_keys = self._tracker.state_dict().keys()
        tracker_dict = {k: v for k, v in tracker_dict.items() if k in tracker_keys}
        self._tracker.load_state_dict(tracker_dict)

        obs_size = self._tracker_obs_mean.shape[0]
        self._tracker_obs_mean[:] = state_dict["_obs_norm._mean"][:obs_size]
        self._tracker_obs_std[:] = state_dict["_obs_norm._std"][:obs_size]
        return

    def load_prior(self, state_dict):
        # loads the tracking policy's decoder and the prior from the parameters of a GPC prior agent
        prefix = "_model."
        model_dict = self.state_dict()
        for k, v in state_dict.items():
            if (k.startswith(prefix)):
                key = k[len(prefix):]
                if (key in model_dict):
                    if (key.startswith("_tracker_obs_")):
                        v = v[:model_dict[key].shape[0]]
                    model_dict[key] = v
        self.load_state_dict(model_dict)
        return

    def normalize_obs(self, obs, obs_clip=10.0):
        # obs only needs to contain the leading features that were observed by the tracking policy
        n = min(obs.shape[-1], self._tracker_obs_mean.shape[0])
        norm_obs = (obs[..., :n] - self._tracker_obs_mean[:n]) / self._tracker_obs_std[:n]
        norm_obs = torch.clamp(norm_obs, -obs_clip, obs_clip)
        return norm_obs

    def eval_tracker_tokens(self, norm_obs):
        char_obs, tar_obs = self._tracker.split_obs(norm_obs)
        codes = self._tracker.encode(tar_obs)
        tokens = codes_to_tokens(codes, self._tracker.get_levels(), self._group_size)
        return tokens

    def eval_decoder(self, norm_char_obs, tokens):
        codes = tokens_to_codes(tokens, self._tracker.get_levels(), self._group_size)
        a_dist = self._tracker.decode(norm_char_obs, codes)
        return a_dist

    def eval_critic(self, obs):
        h = self._critic_layers(obs)
        val = self._critic_out(h)
        return val

    def get_critic_params(self):
        params = list(self._critic_layers.parameters()) + list(self._critic_out.parameters())
        return params

    def _build_critic(self, config, env):
        net_name = config["critic_net"]
        input_dict = {"obs": env.get_obs_space()}
        self._critic_layers, layers_info = net_builder.build_net(net_name, input_dict,
                                                                 activation=self._activation)
        layers_out_size = torch_util.calc_layers_out_size(self._critic_layers)
        self._critic_out = torch.nn.Linear(layers_out_size, 1)
        torch.nn.init.zeros_(self._critic_out.bias)
        return


def load_config(file):
    with open(file, "r") as stream:
        config = yaml.safe_load(stream)
    return config


def calc_token_kl(logits, base_logits):
    # KL divergence between the distributions of the tokens, summed over the tokens. Each token is 
    # conditioned on the tokens that precede it, which were sampled from the first distribution.
    logp = torch.log_softmax(logits, dim=-1)
    base_logp = torch.log_softmax(base_logits, dim=-1)
    kl = torch.sum(torch.exp(logp) * (logp - base_logp), dim=-1)
    kl = torch.sum(kl, dim=-1)
    return kl
