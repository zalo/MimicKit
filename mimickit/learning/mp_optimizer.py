import torch

import util.mp_util as mp_util

class MPOptimizer():
    CHECK_SYNC_STEPS = 1000

    def __init__(self, config, param_list, hidden_param_list=None):
        # hidden_param_list: weight matrices of the hidden layers, which are updated with Muon 
        # when it is selected as the optimizer. The other parameters are updated with Adam.
        self._param_list = param_list
        self._hidden_param_list = hidden_param_list
        self._grad_clip = float(config.get("grad_clip", 0.0))
        self._nan_guard = bool(config.get("nan_guard", False))
        self._optimizer = self._build_optimizer(config, param_list)
        self._steps = 0
        
        if (mp_util.enable_mp()):
            self._param_buffer = self._build_param_buffer()

        self.sync()
        return
    
    def step(self, loss):
        self._optimizer.zero_grad()
        loss.backward()
        
        if (mp_util.enable_mp()):
            self._aggregate_mp_grads()

        if (self._nan_guard):
            self._guard_grads()

        if (self._enable_grad_clip()):
            self._clip_grads(self._grad_clip)

        self._optimizer.step()
        
        if (mp_util.enable_mp() and (self.get_steps() % self.CHECK_SYNC_STEPS == 0)):
            assert(self._check_synced()), "Network parameters desynchronized"

        self._steps += 1
        return

    def get_steps(self):
        return self._steps

    def sync(self):
        with torch.no_grad():
            for param in self._param_list:
                global_param = mp_util.broadcast(param)
                param.copy_(global_param)
        return

    def _build_optimizer(self, config, param_list):
        lr = float(config["learning_rate"])
        weight_decay = float(config.get("weight_decay", 0.0))
        optimizer_type = config["type"]

        if (optimizer_type == "SGD"):
            optimizer = torch.optim.SGD(param_list, lr, momentum=0.9, weight_decay=weight_decay)
        elif (optimizer_type == "Adam"):
            optimizer = torch.optim.AdamW(param_list, lr, weight_decay=weight_decay)
        elif (optimizer_type == "Muon"):
            assert(self._hidden_param_list is not None and len(self._hidden_param_list) > 0), \
                "Muon requires the weights of the hidden layers to be specified"
            hidden_ids = set([id(p) for p in self._hidden_param_list])
            muon_params = [p for p in param_list if id(p) in hidden_ids]
            adam_params = [p for p in param_list if id(p) not in hidden_ids]
            momentum = float(config.get("momentum", 0.95))
            optimizer = MuonAdam(muon_params, adam_params, lr, momentum=momentum, weight_decay=weight_decay)
        else:
            assert(False), "Unsupported optimizer type: " + optimizer_type
        return optimizer
    
    def _build_param_buffer(self):
        buffer = torch.nn.utils.parameters_to_vector(self._param_list).clone().detach()
        return buffer
    
    def _check_synced(self):
        synced = True
        for param in self._param_list:
            global_param = mp_util.broadcast(param)
            param_synced = torch.equal(param, global_param)
            if (not param_synced):
                synced = False
        
        device = self._param_list[0].device
        buffer = torch.tensor([synced], dtype=torch.int, device=device)
        mp_util.reduce_min(buffer)
        synced = buffer.item() != 0

        return synced

    def _aggregate_mp_grads(self):
        grad_list = [p.grad for p in self._param_list]
        self._param_buffer[:] = torch.nn.utils.parameters_to_vector(grad_list)
        mp_util.reduce_inplace_mean(self._param_buffer)
        torch.nn.utils.vector_to_parameters(self._param_buffer, grad_list)
        return
    
    def _enable_grad_clip(self):
        return self._grad_clip > 0.0
    
    def _guard_grads(self):
        # discards the gradients of a step if any of them are not finite,
        # the gradients are masked instead of checked to avoid a GPU-CPU sync
        grad_list = [p.grad for p in self._param_list if p.grad is not None]
        finite = torch.stack([torch.isfinite(g).all() for g in grad_list]).all()
        for g in grad_list:
            torch.nan_to_num_(g, nan=0.0, posinf=0.0, neginf=0.0)
            g.mul_(finite)
        return

    def _clip_grads(self, max_norm):
        torch.nn.utils.clip_grad_norm_(self._param_list, max_norm)
        return


class MuonAdam():
    # Updates the weight matrices of the hidden layers with Muon, and the remaining parameters with Adam.
    # Muon replaces the momentum of each weight matrix with the nearest semi-orthogonal matrix, which is 
    # approximated with Newton-Schulz iterations. The step size is scaled so that the root mean square of
    # the updates is similar to Adam, which allows both optimizers to share the same learning rate.
    # "Muon: An optimizer for hidden layers in neural networks" (https://kellerjordan.github.io/posts/muon/).
    NS_COEFFS = (3.4445, -4.7750, 2.0315)
    NS_STEPS = 5

    def __init__(self, muon_params, adam_params, lr, momentum=0.95, weight_decay=0.0, eps=1e-7):
        for p in muon_params:
            assert(p.ndim == 2), "Muon can only be applied to weight matrices"

        self._muon_params = muon_params
        self._lr = lr
        self._momentum = momentum
        self._eps = eps
        self._momentum_bufs = [torch.zeros_like(p) for p in muon_params]
        self._adam = torch.optim.AdamW(adam_params, lr, weight_decay=weight_decay)
        return

    def zero_grad(self):
        self._adam.zero_grad()
        for p in self._muon_params:
            p.grad = None
        return

    @torch.no_grad()
    def step(self):
        self._adam.step()

        for p, buf in zip(self._muon_params, self._momentum_bufs):
            if (p.grad is None):
                continue
            
            buf.lerp_(p.grad, 1.0 - self._momentum)
            update = p.grad.lerp(buf, self._momentum)
            update = self._orthogonalize(update)

            lr = self._lr * 0.2 * (max(p.shape[0], p.shape[1]) ** 0.5)
            p.add_(update.type(p.dtype), alpha=-lr)
        return

    def _orthogonalize(self, g):
        a, b, c = self.NS_COEFFS
        x = g.type(torch.bfloat16)
        transpose = g.shape[0] > g.shape[1]
        if (transpose):
            x = x.T

        x = x / torch.clamp_min(torch.linalg.norm(x), self._eps)
        for _ in range(self.NS_STEPS):
            gram = torch.matmul(x, x.T)
            gram_update = b * gram + c * torch.matmul(gram, gram)
            x = a * x + torch.matmul(gram_update, x)

        if (transpose):
            x = x.T
        return x
