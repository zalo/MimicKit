import torch

import anim.motion as motion
import util.torch_util as torch_util

class ReturnResetSampler():
    # Samples reset states from a motion library, favoring the parts of the motions
    # where the policy currently earns a low return. The motions are divided into
    # fixed-duration bins, and each bin tracks the normalized return of the episodes
    # that started from it. Resets are drawn from a mixture of
    #   - the motion library's default distribution,
    #   - a distribution that favors bins with low returns,
    #   - the accumulated history of the low-return distribution, so that difficult
    #     bins continue to be practiced after they have been learned.
    # This follows the return-based reset sampling from
    # "SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model".

    def __init__(self, motion_lib, config, device):
        self._device = device
        self._motion_lib = motion_lib

        self._bin_duration = float(config.get("bin_duration", 1.0))
        self._default_prob = float(config.get("default_prob", 0.5))
        self._hard_prob = float(config.get("hard_prob", 0.4))
        self._temp = float(config.get("temp", 25.0))

        # "low": favors the bins with the lowest returns
        # "frontier": favors the bins with returns that are close to a target return, which avoids
        #   spending samples on bins that the policy is not yet able to make progress on. This follows
        #   "Success-Guided Sampling" (https://sgs-rl.github.io/).
        self._hard_mode = config.get("hard_mode", "low")
        self._frontier_target = float(config.get("frontier_target", 0.66))
        self._frontier_concentration = float(config.get("frontier_concentration", 5.0))
        self._frontier_temp = float(config.get("frontier_temp", 2.0))
        assert(self._hard_mode in ["low", "frontier"])
        self._ema_rate = float(config.get("ema_rate", 0.25))
        self._discount = float(config.get("discount", 0.99))

        assert(self._bin_duration > 0.0)
        assert(self._default_prob >= 0.0 and self._hard_prob >= 0.0)
        assert(self._default_prob + self._hard_prob <= 1.0)
        assert(self._discount > 0.0 and self._discount < 1.0)

        self._build_bins()
        return

    def get_num_bins(self):
        return self._bin_motion_ids.shape[0]

    def get_bin_returns(self):
        return self._bin_returns

    def get_discount(self):
        return self._discount

    def get_mean_return(self):
        # expected normalized return under the default reset distribution
        return torch.sum(self._bin_prior * self._bin_returns)

    def sample(self, n):
        default_ids, default_times = self._sample_default(n)
        default_bins = self._calc_bin_ids(default_ids, default_times)

        hard_bins = torch_util.sample_categorical(self._hard_probs, n)
        hist_bins = torch_util.sample_categorical(self._hist_probs, n)

        u = torch.rand([n], device=self._device)
        use_default = u < self._default_prob
        use_hard = u < (self._default_prob + self._hard_prob)
        bin_ids = torch.where(use_hard, hard_bins, hist_bins)

        bin_phase = torch.rand([n], device=self._device)
        bin_times = self._bin_time_beg[bin_ids] + bin_phase * self._bin_lengths[bin_ids]

        motion_ids = torch.where(use_default, default_ids, self._bin_motion_ids[bin_ids])
        motion_times = torch.where(use_default, default_times, bin_times)
        bin_ids = torch.where(use_default, default_bins, bin_ids)
        return motion_ids, motion_times, bin_ids

    def calc_max_return(self, motion_ids, motion_times, max_reward, ep_len, timestep):
        # largest discounted return that can be attained by an episode that starts
        # at the given motion times
        motion_len = self._motion_lib.get_motion_length(motion_ids)
        loop_mode = self._motion_lib.get_motion_loop_mode(motion_ids)
        wrap = (loop_mode == motion.LoopMode.WRAP.value)

        time_remain = torch.where(wrap, ep_len, torch.clamp_max(motion_len - motion_times, ep_len))
        steps = torch.clamp_min(torch.ceil(time_remain / timestep), 1.0)
        max_return = max_reward * (1.0 - torch.pow(self._discount, steps)) / (1.0 - self._discount)
        return max_return

    def update(self, bin_ids, norm_returns, valid_mask):
        # bin_ids: bins that the episodes started from
        # norm_returns: discounted returns of the episodes, normalized to [0, 1]
        # valid_mask: episodes that should be recorded, masking avoids a GPU-CPU sync
        num_bins = self.get_num_bins()
        valid = valid_mask.type(torch.float)
        bin_ids = torch.clamp(bin_ids, 0, num_bins - 1)
        norm_returns = torch.clamp(norm_returns, 0.0, 1.0)

        ret_sum = torch.zeros([num_bins], device=self._device, dtype=torch.float)
        count = torch.zeros([num_bins], device=self._device, dtype=torch.float)
        ret_sum.index_add_(0, bin_ids, valid * norm_returns)
        count.index_add_(0, bin_ids, valid)

        visited = count > 0
        mean_ret = ret_sum / torch.clamp_min(count, 1.0)
        new_returns = (1.0 - self._ema_rate) * self._bin_returns + self._ema_rate * mean_ret
        self._bin_returns[:] = torch.where(visited, new_returns, self._bin_returns)

        self._update_probs()
        return

    def _build_bins(self):
        motion_lengths = self._motion_lib.get_motion_lengths()
        motion_weights = self._motion_lib.get_motion_weights()
        num_motions = motion_lengths.shape[0]

        num_bins = torch.ceil(motion_lengths / self._bin_duration).type(torch.long)
        num_bins = torch.clamp_min(num_bins, 1)

        self._motion_num_bins = num_bins
        self._motion_bin_beg = torch.cumsum(num_bins, dim=0) - num_bins

        motion_ids = torch.arange(num_motions, device=self._device, dtype=torch.long)
        self._bin_motion_ids = torch.repeat_interleave(motion_ids, num_bins)

        total_bins = self._bin_motion_ids.shape[0]
        bin_ids = torch.arange(total_bins, device=self._device, dtype=torch.long)
        local_bin_ids = bin_ids - self._motion_bin_beg[self._bin_motion_ids]

        bin_motion_len = motion_lengths[self._bin_motion_ids]
        self._bin_time_beg = self._bin_duration * local_bin_ids
        bin_time_end = torch.minimum(self._bin_time_beg + self._bin_duration, bin_motion_len)
        self._bin_lengths = torch.clamp_min(bin_time_end - self._bin_time_beg, 0.0)

        # probability of each bin under the motion library's default distribution,
        # where motions are selected according to their weights, and times are sampled uniformly
        bin_frac = torch.where(bin_motion_len > 0.0, 
                               self._bin_lengths / torch.clamp_min(bin_motion_len, 1e-8), 
                               torch.ones_like(bin_motion_len))
        bin_prior = motion_weights[self._bin_motion_ids] * bin_frac
        self._bin_prior = bin_prior / torch.sum(bin_prior)

        # bins that have not been visited start with the lowest return
        self._bin_returns = torch.zeros([total_bins], device=self._device, dtype=torch.float)

        self._hard_probs = self._bin_prior.clone()
        self._hist_weights = torch.zeros([total_bins], device=self._device, dtype=torch.float)
        self._hist_probs = self._bin_prior.clone()
        self._update_probs()
        return

    def _update_probs(self):
        # bins with a prior of 0 are never sampled, which preserves motions with a weight of 0
        if (self._hard_mode == "frontier"):
            eps = 1e-4
            k = self._frontier_concentration
            t = self._frontier_target
            p = self._bin_returns
            log_w = k * t * torch.log(p + eps) + k * (1.0 - t) * torch.log(1.0 - p + eps)
            logits = torch.log(self._bin_prior) + log_w / self._frontier_temp
        else:
            logits = torch.log(self._bin_prior) - self._temp * self._bin_returns
        self._hard_probs[:] = torch.softmax(logits, dim=0)

        self._hist_weights += self._hard_probs
        self._hist_probs[:] = self._hist_weights / torch.sum(self._hist_weights)
        return

    def _sample_default(self, n):
        motion_ids = self._motion_lib.sample_motions(n)
        motion_times = self._motion_lib.sample_time(motion_ids)
        return motion_ids, motion_times

    def _calc_bin_ids(self, motion_ids, motion_times):
        local_bin_ids = torch.floor(motion_times / self._bin_duration).type(torch.long)
        local_bin_ids = torch.minimum(local_bin_ids, self._motion_num_bins[motion_ids] - 1)
        local_bin_ids = torch.clamp_min(local_bin_ids, 0)
        bin_ids = self._motion_bin_beg[motion_ids] + local_bin_ids
        return bin_ids
