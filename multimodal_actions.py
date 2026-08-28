"""
Scaling Multimodal Action Distributions in Reinforcement Learning
=================================================================
Reproduces the Word-Scrambler experiments from the paper.

Methods: JOINT, IND, CMM-2, CMM-8, EDE, HDE, NBP, IAS
Seeds: 0, 1, 2

Usage:
    python multimodal_actions.py
"""

import itertools
import multiprocessing
import os
import random
import time
import traceback

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.distributions import Normal, Uniform, Beta

# ---------------------------------------------------------------------------
#  Constants (from paper appendix)
# ---------------------------------------------------------------------------

N = 4                       # alphabet size / action dimensions
M = 10                      # words per episode
HIDDEN_LAYERS = 4           # actor/critic hidden layers
ADV_HIDDEN_LAYERS = 2       # adversary hidden layers
LAYER_WIDTH = 256
BATCH_SIZE = 256
BUFFER_CAPACITY = 256 * 1024
MIN_BUFFER = 32 * 1024
EPOCHS = 2_000
STEPS_PER_EPOCH = 1_000
DISCOUNT = 0.99
POLYAK = 0.995
NOISE_SCALE = 0.1           # environment observation noise
EPS = 1e-10                 # numerical stability

SAVE_DIR = os.path.join(os.getcwd(), 'saved')


# ---------------------------------------------------------------------------
#  Logger
# ---------------------------------------------------------------------------

class Logger:
    def __init__(self, log_path):
        self.data = {}
        self.log_path = log_path

    def add(self, key, value):
        self.data.setdefault(key, []).append(value)

    def log(self):
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        with open(self.log_path, 'a') as f:
            print('-----')
            f.write('-----\n')
            for k, vals in self.data.items():
                if not vals:
                    continue
                avg = sum(vals) / len(vals)
                print(k, avg)
                f.write(f'{k}:{avg}\n')
        self.data.clear()


# ---------------------------------------------------------------------------
#  Replay Buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    def __init__(self):
        self.buffer = []
        self.position = 0

    def __len__(self):
        return len(self.buffer)

    def push(self, item):
        if len(self.buffer) < BUFFER_CAPACITY:
            self.buffer.append(None)
        self.buffer[self.position] = item
        self.position = (self.position + 1) % BUFFER_CAPACITY

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        return map(np.stack, zip(*batch))


# ---------------------------------------------------------------------------
#  Neural Network
# ---------------------------------------------------------------------------

def _relog(x):
    ln = torch.log(torch.abs(x) + 1) * torch.sign(x)
    return torch.max(ln, 0.1 * ln)


class MLP(nn.Module):
    def __init__(self, input_size, output_size, num_hidden=HIDDEN_LAYERS):
        super().__init__()
        layers = [nn.Linear(input_size, LAYER_WIDTH)]
        for _ in range(num_hidden - 1):
            layers.append(nn.Linear(LAYER_WIDTH, LAYER_WIDTH))
        layers.append(nn.Linear(LAYER_WIDTH, output_size))
        self.layers = nn.ModuleList(layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=1)
            nn.init.constant_(m.bias, 0)

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = _relog(layer(x))
        return self.layers[-1](x)


def polyak_update(source, target):
    for (n1, p1), (_, p2) in zip(source.named_parameters(),
                                  target.named_parameters()):
        p2.data.copy_((1 - POLYAK) * p1.data + POLYAK * p2.data)


# ---------------------------------------------------------------------------
#  Word-Scrambler Environment
# ---------------------------------------------------------------------------

class WordScrambler:
    """
    Agent generates 'words' (permutations of alphabet of size N).
    Reward = validity + uniqueness + unpredictability (each up to 1/3).
    """

    def __init__(self, action_type, mixture_count=2):
        self.rng = np.random.default_rng()
        self.action_type = action_type
        self.mixture_count = mixture_count

        self.public_obs = None
        self.private_obs = None
        self.det_action = None
        self.reward = 0.0
        self.terminated = False
        self.info = None
        self.used = set()
        self.iter = 0

    # ---- Observation / action sizes ----

    @staticmethod
    def public_obs_size():
        return 1 + N * N  # step counter + one-hot word

    def private_obs_size(self):
        if self.action_type == 'ias':
            return N * N + N * N  # partial assignment + noise
        return N * N  # noise only

    def policy_size(self):
        if self.action_type == 'joint':
            return N ** N
        if self.action_type == 'cmm':
            return self.mixture_count + self.mixture_count * N * N
        return N * N  # ind, ias

    def action_size(self):
        if self.action_type == 'joint':
            return N ** N
        if self.action_type == 'cmm':
            return self.mixture_count + self.mixture_count * N * N
        return N * N  # ind, ias

    @staticmethod
    def adv_policy_size():
        return N ** N  # adversary always uses joint categorical

    # ---- Reset / Step ----

    def reset(self):
        self.used = set()
        self.iter = 0
        self.terminated = False
        self.info = {}
        for word in itertools.permutations(range(N)):
            self.info[''.join(str(c) for c in word)] = 0
        self.info['legal_word'] = 0.0
        self.info['non_repeated_word'] = 0.0
        self.info['non_predictable_word'] = 0.0

        empty_oh = np.zeros(N * N)

        self.public_obs = np.array([1.0, *empty_oh])
        noise = (np.random.random(N * N) - 0.5) * NOISE_SCALE
        if self.action_type == 'ias':
            self.private_obs = np.concatenate((empty_oh, noise))
        else:
            self.private_obs = noise
        self.det_action = np.zeros(self.action_size())

    def step(self, action, adv_action):
        self.reward = 0.0

        if self.action_type == 'ias':
            self._step_ias(action, adv_action)
        else:
            self._step_standard(action, adv_action)

    def _step_standard(self, action, adv_action):
        word, det = self._get_word(action)

        oh = self._word_to_one_hot(word)
        self.public_obs = np.array([1.0 + self.iter, *oh])
        self.private_obs = (np.random.random(N * N) - 0.5) * NOISE_SCALE
        self.det_action = det

        self._compute_reward(word, adv_action)

    def _step_ias(self, action, adv_action):
        prev_word = self._one_hot_to_word(self.public_obs[1:])
        partial = self._one_hot_to_word(self.private_obs[:N * N])

        # Reset partial if fully assigned
        if not any(c == str(N) for c in partial):
            partial = str(N) * N

        word, det = self._get_word(action, partial)

        # Find which dimension was chosen
        ai = -1
        for i, char in enumerate(word):
            if char != str(N):
                ai = i
                break
        invalid = partial[ai] != str(N)

        # Merge into partial assignment
        word = partial[:ai] + word[ai] + partial[ai + 1:]

        if not any(c == str(N) for c in word):
            prev_word = word

        prev_oh = self._word_to_one_hot(prev_word)
        self.public_obs = np.array([1.0 + self.iter, *prev_oh])

        assign_oh = self._word_to_one_hot(word)
        noise = (np.random.random(N * N) - 0.5) * NOISE_SCALE
        self.private_obs = np.concatenate((assign_oh, noise))
        self.det_action = det

        # Reward only when word is complete
        if any(c == str(N) for c in word):
            self.reward = -0.01 / N if invalid else 0.0
            return

        self._compute_reward(word, adv_action)

    def _compute_reward(self, word, adv_action):
        if any(c == str(N) for c in word):
            self.reward = 0.0
            return

        assigned = len(set(word))
        self.iter += 1

        legal = 1 / 3
        unique = 0.0
        unpredictable = 0.0

        if assigned != N:
            legal -= 1 / 3 / N * (N - assigned)
        else:
            if word not in self.used:
                unique = 1 / 3
                if adv_action is not None:
                    adv_prob = self._get_adv_probability(word, adv_action)
                    unpredictable = 1 / 3 * (1 - adv_prob)
            self.used.add(word)
            self.info[word] += 1

        self.reward = legal + unique + unpredictable
        self.info['legal_word'] += legal
        self.info['non_repeated_word'] += unique
        self.info['non_predictable_word'] += unpredictable

        if self.iter >= M:
            self.terminated = True

    # ---- Action generation (environment-side sampling) ----

    def _get_word(self, action, partial=None):
        det = np.zeros(action.shape[-1])

        if self.action_type == 'joint':
            action /= action.sum()
            idx = self.rng.choice(N ** N, p=action)
            det[idx] = 1.0
            word = ''
            tmp = idx
            for _ in range(N):
                word += str(tmp % N)
                tmp //= N
            return word, det

        if self.action_type == 'ind':
            action = action.reshape(N, N)
            word = ''
            for i in range(N):
                row = action[i]
                row /= row.sum()
                a = self.rng.choice(N, p=row)
                word += str(a)
                det[i * N + a] = 1.0
            return word, det

        if self.action_type == 'ias':
            # Pick a random undecided dimension
            probs = np.array([1.0 if partial[i] == str(N) else 0.0
                              for i in range(N)])
            probs /= probs.sum()
            ai = self.rng.choice(N, p=probs)

            params = action.reshape(N, N)[ai]
            params /= params.sum()
            ap = self.rng.choice(N, p=params)
            det[N * ai + ap] = 1.0

            # Preserve other dimensions' params
            for i in range(N):
                if i != ai:
                    for j in range(N):
                        det[N * i + j] = action[N * i + j]

            word = str(N) * ai + str(ap) + str(N) * (N - ai - 1)
            return word, det

        if self.action_type == 'cmm':
            mc = self.mixture_count
            mix = action[:mc]
            mix /= mix.sum()
            a = self.rng.choice(mc, p=mix)
            det[a] = 1.0

            cats = action[mc:].reshape(mc, N, N)
            word = ''
            for i in range(N):
                row = cats[a, i]
                row /= row.sum()
                c = self.rng.choice(N, p=row)
                word += str(c)
                det[mc + N * N * a + N * i + c] = 1.0
            # Copy unselected component params
            for m in range(mc):
                if m != a:
                    for i in range(N):
                        for j in range(N):
                            idx = mc + N * N * m + N * i + j
                            det[idx] = action[idx]
            return word, det

        raise NotImplementedError(self.action_type)

    def _get_adv_probability(self, word, action):
        """Adversary always uses joint categorical."""
        action /= action.sum()
        idx = 0
        for i, c in enumerate(reversed(word)):
            idx += int(c) * (N ** i)
        return (action[idx]).item()

    # ---- Policy-side sampling (torch, differentiable) ----

    def sample_action(self, policy):
        """Convert raw policy logits → (action_probs, logprob)."""
        return self._sample(policy, self.action_type)

    def sample_adv_action(self, policy):
        """Adversary always uses joint categorical."""
        return self._sample(policy, 'joint')

    def _sample(self, policy, atype):
        if atype == 'joint':
            dist = torch.softmax(policy, dim=1)
            return dist, self._categorical_logprob(dist)

        if atype == 'ind':
            policy = policy.view(-1, N, N)
            rows = [torch.softmax(policy[:, i], dim=1) for i in range(N)]
            logprob = sum(self._categorical_logprob(r) for r in rows) / N
            return torch.cat(rows, dim=1), logprob

        if atype == 'ias':
            params = policy.view(-1, N, N)
            params = torch.softmax(params, dim=-1)
            logprob = 0.0
            for i in range(N):
                probs = params[:, i] / N
                logprob += (probs * torch.log(probs + EPS)).sum(1, keepdim=True)
            max_ent = np.log(1.0 / (N * N))
            logprob = (logprob - max_ent) / (-max_ent)
            return params.view(-1, N * N), logprob

        if atype == 'cmm':
            mc = self.mixture_count
            mix = torch.softmax(policy[:, :mc], dim=1)
            cats = policy[:, mc:].view(-1, mc, N, N)
            cats = torch.softmax(cats, dim=-1)
            logprob = 0.0
            for i in range(mc):
                p = mix[:, i].unsqueeze(1)
                for j in range(N):
                    probs = p * cats[:, i, j]
                    logprob += (probs * torch.log(probs + EPS)).sum(1, keepdim=True)
            max_ent = N * np.log(1 / (N * mc))
            logprob = (logprob - max_ent) / (-max_ent)
            flat = cats.view(-1, mc * N * N)
            return torch.cat([mix, flat], dim=1), logprob

        raise NotImplementedError(atype)

    def random_action(self, batch_size):
        """Uniformly random valid action probs (for NBP)."""
        rows = [torch.rand(batch_size, N) for _ in range(N)]
        for r in rows:
            r /= r.sum(dim=1, keepdim=True)
        return torch.cat(rows, dim=1)

    # ---- Adversary loss ----

    def adversary_loss(self, next_pub_obs, adv_action):
        next_pub_obs = next_pub_obs.detach()
        bs = next_pub_obs.shape[0]

        word_oh = next_pub_obs[:, 1:].view(bs, N, N)
        digits = torch.argmax(word_oh, dim=2).to(word_oh.dtype)
        powers = torch.tensor(
            [N ** i for i in range(N - 1, -1, -1)],
            device=digits.device, dtype=word_oh.dtype)
        indices = torch.matmul(digits, powers).to(torch.int64).unsqueeze(1)
        one_hot = torch.zeros(bs, N ** N, device=digits.device)
        one_hot.scatter_(1, indices, 1)

        # Mask out steps with no valid word
        mask = torch.all(word_oh.sum(dim=2) != 0, dim=1).unsqueeze(1)
        target = one_hot * mask.float()

        loss = -target * torch.log(adv_action + EPS)
        return loss.sum(dim=1, keepdim=True)

    # ---- Helpers ----

    @staticmethod
    def _categorical_logprob(dist):
        lp = dist * torch.log(dist + EPS)
        lp = lp.sum(dim=1).unsqueeze(1)
        max_ent = 1 / dist.shape[1]
        return (lp - np.log(max_ent)) / (-np.log(max_ent))

    @staticmethod
    def _word_to_one_hot(word):
        res = np.zeros(N * N)
        for i in range(N):
            j = int(word[i])
            if j != N:
                res[i * N + j] = 1.0
        return res

    @staticmethod
    def _one_hot_to_word(oh):
        word = []
        for i in range(0, len(oh), N):
            chunk = oh[i:i + N]
            best = np.argmax(chunk)
            word.append(best if chunk[best] == 1.0 else N)
        return ''.join(str(x) for x in word)


# ---------------------------------------------------------------------------
#  Agent (SAC-based)
# ---------------------------------------------------------------------------

class Agent:
    """
    Variants:
      'sac'     : standard SAC (JOINT, IND, CMM, IAS)
      'de-sac'  : implicit policy with EDE or HDE
      'nbp-sac' : implicit policy with learned entropy estimator
    """

    def __init__(self, device, env, logger, variant='sac',
                 distance_method='euclidean', noise_size=10,
                 initial_entropy_alpha=1.0, initial_logprob=None,
                 final_logprob=0.95, logprob_decay_iters=800_000,
                 min_ent_alpha=0.01, max_ent_alpha=100.0,
                 discount=DISCOUNT):
        self.env = env
        self.logger = logger
        self.variant = variant
        self.dist = distance_method
        self.noise_size = noise_size
        self.min_ent_alpha = min_ent_alpha
        self.max_ent_alpha = max_ent_alpha
        self.initial_logprob = initial_logprob
        self.discount = discount
        self.iter = 0

        self.get_target_logprob = lambda: (
            final_logprob if self.iter > logprob_decay_iters else
            self.initial_logprob + (final_logprob - self.initial_logprob)
            * self.iter / logprob_decay_iters)

        obs_size = env.public_obs_size() + env.private_obs_size()
        pol_size = env.policy_size()
        act_size = env.action_size()
        adv_pol_size = env.adv_policy_size()

        # Actor
        actor_in = obs_size + noise_size if variant in ('de-sac', 'nbp-sac') else obs_size
        self.actor = MLP(actor_in, pol_size).to(device)

        # Twin critics
        self.critic1 = MLP(obs_size + act_size, 1).to(device)
        self.critic2 = MLP(obs_size + act_size, 1).to(device)
        self.target_critic1 = MLP(obs_size + act_size, 1).to(device)
        self.target_critic2 = MLP(obs_size + act_size, 1).to(device)

        # NBP entropy estimator
        self.entropy_est = None
        if variant == 'nbp-sac':
            self.entropy_est = MLP(obs_size + act_size, 1).to(device)

        # Adversary
        self.adversary = MLP(env.public_obs_size(), adv_pol_size,
                             num_hidden=ADV_HIDDEN_LAYERS).to(device)

        # Optimizers
        lr = 5e-4
        wd = 1e-6
        self.actor_opt = Adam(self.actor.parameters(), lr=lr, weight_decay=wd)
        self.critic_opt1 = Adam(self.critic1.parameters(), lr=lr, weight_decay=wd)
        self.critic_opt2 = Adam(self.critic2.parameters(), lr=lr, weight_decay=wd)
        self.adv_opt = Adam(self.adversary.parameters(), lr=lr, weight_decay=wd)
        self.ent_est_opt = (Adam(self.entropy_est.parameters(), lr=1e-5, weight_decay=wd)
                            if self.entropy_est else None)

        self.log_ent_w = torch.log(
            torch.ones(1) * initial_entropy_alpha
        ).to(device).requires_grad_(True)
        self.ent_w_opt = Adam([self.log_ent_w], lr=2e-6)

        # Noise distributions for DE / NBP
        noise_eps = 0.01
        zero = torch.zeros(noise_size, device=device)
        one = torch.ones(noise_size, device=device)
        self.uniform_noise = Uniform(zero, one)
        self.gaussian_noise = Normal(zero, one * noise_eps)
        self.gaussian_distance = Normal(0.4 * np.sqrt(noise_size), 0.058 ** 0.5)
        self.beta_dist = Beta(0.1, 0.1)
        self.min_vol = torch.ones(1, device=device) * 1e-40
        self.device = device

    # ---- Act ----

    def act(self, pub_obs, priv_obs):
        obs = torch.cat((pub_obs, priv_obs), dim=-1)
        if self.variant in ('de-sac', 'nbp-sac'):
            z = self.uniform_noise.sample((1,))
            policy = self.actor(torch.cat([obs, z], dim=1))
        else:
            policy = self.actor(obs)

        action, _ = self.env.sample_action(policy)
        action = action.cpu().detach().to(torch.float64).numpy()

        adv_policy = self.adversary(pub_obs)
        adv_action, _ = self.env.sample_adv_action(adv_policy)

        return action, adv_action

    # ---- Training ----

    def train_step(self, pub, priv, action, reward, next_pub, next_priv,
                   det_action, mask, adversary_only=False):
        if not adversary_only:
            self.iter += 1
            self._train_critic(pub, priv, action, reward, next_pub,
                               next_priv, det_action, mask)
            self._train_actor(pub, priv)
            polyak_update(self.critic1, self.target_critic1)
            polyak_update(self.critic2, self.target_critic2)
        self._train_adversary(pub, next_pub)

    def _train_critic(self, pub, priv, action, reward, next_pub, next_priv,
                      det_action, mask):
        obs = torch.cat((pub, priv), dim=-1)
        next_obs = torch.cat((next_pub, next_priv), dim=-1)

        # Mix sampled action with deterministic action (Beta interpolation)
        alpha = self.beta_dist.sample((action.shape[0],)).to(
            action.device).unsqueeze(1)
        mx_action = action * (1 - alpha) + alpha * det_action

        with torch.no_grad():
            ent_w = torch.exp(self.log_ent_w.detach())
            if self.variant == 'de-sac':
                logprob, next_ci = self._de_critic_targets(next_obs)
            elif self.variant == 'nbp-sac':
                logprob, next_ci = self._nbp_critic_targets(next_obs)
            else:
                logprob, next_ci = self._sac_critic_targets(next_obs)

            target_q = reward + self.discount * mask * (
                torch.minimum(self.target_critic1(next_ci),
                              self.target_critic2(next_ci))
                - ent_w * logprob)

        ci = torch.cat([obs, mx_action], dim=1)
        q1, q2 = self.critic1(ci), self.critic2(ci)

        for opt, q in [(self.critic_opt1, q1), (self.critic_opt2, q2)]:
            loss = ((q - target_q) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.logger.add('q_loss', loss.item())

        self.logger.add('q_values', q1.mean().item())

    def _sac_critic_targets(self, next_obs):
        policy = self.actor(next_obs)
        action, logprob = self.env.sample_action(policy)
        return logprob, torch.cat([next_obs, action], dim=1)

    def _nbp_critic_targets(self, next_obs):
        z = self.uniform_noise.sample((next_obs.shape[0],))
        policy = self.actor(torch.cat([next_obs, z], dim=1))
        action, _ = self.env.sample_action(policy)
        ci = torch.cat([next_obs, action], dim=1)
        logprob = torch.log(torch.sigmoid(self.entropy_est(ci)) + EPS)
        return logprob, ci

    def _de_critic_targets(self, next_obs):
        bs = next_obs.shape[0]
        if self.dist == 'hypercube':
            z = self.uniform_noise.sample((bs,))
            e = self.gaussian_noise.sample((bs,))
            a1, ll1 = self.env.sample_action(
                self.actor(torch.cat([next_obs, z], dim=1)))
            a2, ll2 = self.env.sample_action(
                self.actor(torch.cat([next_obs, z + e], dim=1)))
            log_z = torch.log(torch.abs(e) + self.min_vol).mean(1, keepdim=True)
            log_a = torch.log(torch.abs(a1 - a2) + self.min_vol).mean(1, keepdim=True)
            logprob = (ll1 + ll2) * 0.5 + (log_z - log_a)
            return logprob, torch.cat([next_obs, a1], dim=1)
        else:  # euclidean (EDE)
            z1 = self.uniform_noise.sample((bs,))
            z2 = self.uniform_noise.sample((bs,))
            a1, ll1 = self.env.sample_action(
                self.actor(torch.cat([next_obs, z1], dim=1)))
            a2, ll2 = self.env.sample_action(
                self.actor(torch.cat([next_obs, z2], dim=1)))
            log_z = self.gaussian_distance.log_prob(
                torch.norm(z1 - z2, dim=1, keepdim=True))
            log_a = torch.log(((a1 - a2) ** 2).mean(1, keepdim=True) + self.min_vol)
            logprob = (ll1 + ll2) * 0.5 + (log_z - log_a)
            # Both target critics evaluate this same first action
            ci1 = torch.cat([next_obs, a1], dim=1)
            return logprob, ci1

    def _train_actor(self, pub, priv):
        obs = torch.cat((pub, priv), dim=-1)

        if self.variant == 'de-sac':
            logprob, ci = self._de_actor_forward(obs)
        elif self.variant == 'nbp-sac':
            logprob, ci, action = self._nbp_actor_forward(obs)
        else:
            logprob, ci = self._sac_actor_forward(obs)

        pi_loss = -(
            torch.minimum(self.critic1(ci), self.critic2(ci))
            - torch.exp(self.log_ent_w.detach()) * logprob
        ).mean()

        self.actor_opt.zero_grad()
        pi_loss.backward()
        self.actor_opt.step()
        self.logger.add('pi_loss', pi_loss.item())

        # Train NBP entropy estimator
        if self.variant == 'nbp-sac':
            lp_policy = self.entropy_est(
                torch.cat([obs, action], dim=1).detach())
            rand_act = self.env.random_action(action.shape[0]).to(action.device)
            lp_random = self.entropy_est(
                torch.cat([obs, rand_act], dim=1).detach())
            ent_loss = (
                -torch.log(torch.sigmoid(lp_policy) + EPS)
                - torch.log(1 - torch.sigmoid(lp_random) + EPS))
            self.ent_est_opt.zero_grad()
            ent_loss.sum().backward()
            self.ent_est_opt.step()

        # Entropy weight adaptation
        if self.initial_logprob is None:
            self.initial_logprob = logprob.mean()

        logprob_diff = (logprob.mean() - self.get_target_logprob()).detach()
        ent_w = torch.exp(self.log_ent_w).item()
        if ((self.min_ent_alpha < ent_w and logprob_diff < 0)
                or (ent_w < self.max_ent_alpha and logprob_diff > 0)):
            loss = -logprob_diff * self.log_ent_w
            self.ent_w_opt.zero_grad()
            loss.backward()
            self.ent_w_opt.step()

        self.logger.add('logprob_mean', logprob.mean().item())
        self.logger.add('entropy_weight', ent_w)

    def _sac_actor_forward(self, obs):
        policy = self.actor(obs)
        action, logprob = self.env.sample_action(policy)
        return logprob, torch.cat([obs, action], dim=1)

    def _nbp_actor_forward(self, obs):
        z = self.uniform_noise.sample((obs.shape[0],))
        policy = self.actor(torch.cat([obs, z], dim=1))
        action, _ = self.env.sample_action(policy)
        ci = torch.cat([obs, action], dim=1)
        logprob = torch.log(torch.sigmoid(self.entropy_est(ci)) + EPS)
        return logprob, ci, action

    def _de_actor_forward(self, obs):
        bs = obs.shape[0]
        if self.dist == 'hypercube':
            z = self.uniform_noise.sample((bs,))
            e = self.gaussian_noise.sample((bs,))
            a, ll1 = self.env.sample_action(
                self.actor(torch.cat([obs, z], dim=1)))
            ae, ll2 = self.env.sample_action(
                self.actor(torch.cat([obs, z + e], dim=1)))
            log_z = torch.log(torch.abs(e) + self.min_vol).mean(1, keepdim=True)
            log_a = torch.log(torch.abs(a - ae) + self.min_vol).mean(1, keepdim=True)
            logprob = (ll1 + ll2) * 0.5 + (log_z - log_a)
            return logprob, torch.cat([obs, a], dim=1)
        else:  # euclidean
            z1 = self.uniform_noise.sample((bs,))
            z2 = self.uniform_noise.sample((bs,))
            a1, ll1 = self.env.sample_action(
                self.actor(torch.cat([obs, z1], dim=1)))
            a2, ll2 = self.env.sample_action(
                self.actor(torch.cat([obs, z2], dim=1)))
            log_z = self.gaussian_distance.log_prob(
                torch.norm(z1 - z2, dim=1, keepdim=True))
            log_a = torch.log(((a1 - a2) ** 2).mean(1, keepdim=True) + self.min_vol)
            logprob = (ll1 + ll2) * 0.5 + (log_z - log_a)
            return logprob, torch.cat([obs, a1], dim=1)

    def _train_adversary(self, pub, next_pub):
        adv_policy = self.adversary(pub)
        adv_action, _ = self.env.sample_adv_action(adv_policy)
        raw_loss = self.env.adversary_loss(next_pub, adv_action)
        if not raw_loss.requires_grad:
            return
        non_zero = raw_loss[raw_loss != 0]
        if non_zero.nelement() == 0:
            return
        loss = non_zero.mean()
        self.adv_opt.zero_grad()
        loss.backward()
        self.adv_opt.step()
        self.logger.add('adv_loss', loss.item())


# ---------------------------------------------------------------------------
#  Training Loop
# ---------------------------------------------------------------------------

class Trainer:
    def __init__(self, seed, name, action_type, variant='sac',
                 mixture_count=2, discount=DISCOUNT, **agent_kw):
        self._seed(seed)
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')

        log_path = os.path.join(SAVE_DIR, f'{name}-{seed}.log')
        self.logger = Logger(log_path)
        self.replay = ReplayBuffer()
        self.env = WordScrambler(action_type, mixture_count)
        self.agent = Agent(self.device, self.env, self.logger,
                           variant=variant, discount=discount, **agent_kw)

        self.env.reset()
        self.total_iters = 0
        self.prev_time = None
        self.traj_reward = 0.0

    @staticmethod
    def _seed(seed):
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True

    def train(self):
        for _ in range(EPOCHS):
            for _ in range(STEPS_PER_EPOCH):
                self._collect()
                if len(self.replay) < max(BATCH_SIZE, MIN_BUFFER):
                    continue
                self._update(adversary_only=False)
                # Adversary gets 2 extra updates (3 total per agent update)
                self._update(adversary_only=True)
                self._update(adversary_only=True)
                self._on_iter()

    def _collect(self):
        prev_pub = self.env.public_obs
        prev_priv = self.env.private_obs
        pub_t = torch.FloatTensor(
            prev_pub.flatten()).unsqueeze(0).to(self.device)
        priv_t = torch.FloatTensor(
            prev_priv.flatten()).unsqueeze(0).to(self.device)

        action, adv_action = self.agent.act(pub_t, priv_t)
        action, adv_action = action[0], adv_action[0]
        self.env.step(action, adv_action)

        mask = 0.0 if self.env.terminated else 1.0
        self.replay.push((
            prev_pub, prev_priv, action,
            np.array([self.env.reward]),
            self.env.public_obs, self.env.private_obs,
            self.env.det_action, np.array([mask])))

        self.traj_reward += self.env.reward

        if self.env.terminated:
            self.logger.add('return', self.traj_reward)
            if self.env.info:
                for k, v in self.env.info.items():
                    self.logger.add(k, v)
            self.env.reset()
            self.traj_reward = 0.0

    def _update(self, adversary_only):
        batch = self.replay.sample(BATCH_SIZE)
        tensors = (torch.FloatTensor(x).flatten(start_dim=1).to(self.device)
                   for x in batch)
        pub, priv, action, reward, next_pub, next_priv, det_action, mask = tensors
        self.agent.train_step(pub, priv, action, reward, next_pub, next_priv,
                              det_action, mask, adversary_only)

    def _on_iter(self):
        self.total_iters += 1
        if self.total_iters % 1_000 == 0:
            now = time.time()
            if self.prev_time is not None:
                self.logger.add('iter_per_min', 1_000 * 60 / (now - self.prev_time))
            self.prev_time = now
            self.logger.log()


# ---------------------------------------------------------------------------
#  Experiment definitions
# ---------------------------------------------------------------------------

EXPERIMENTS = {
    'JOINT': dict(action_type='joint'),
    'IND': dict(action_type='ind'),
    'CMM2': dict(action_type='cmm', mixture_count=2),
    'CMM8': dict(action_type='cmm', mixture_count=8),
    'EDE': dict(
        action_type='ind', variant='de-sac',
        distance_method='euclidean', noise_size=24,
        initial_entropy_alpha=10.0, final_logprob=100.0),
    'HDE': dict(
        action_type='ind', variant='de-sac',
        distance_method='hypercube', noise_size=24,
        final_logprob=10.0, min_ent_alpha=0.0001),
    'NBP': dict(
        action_type='ind', variant='nbp-sac',
        noise_size=10, final_logprob=0, min_ent_alpha=0.0001),
    'IAS': dict(
        action_type='ias',
        discount=DISCOUNT ** 0.5),  # tuned for the IAS pseudo-action sequence
}


# ---------------------------------------------------------------------------
#  Parallel execution
# ---------------------------------------------------------------------------

def _run_one(name, seed, config):
    try:
        Trainer(seed=seed, name=name, **config).train()
        print(f'Experiment {name} with seed {seed} completed successfully.')
    except Exception:
        with open('error.log', 'a') as f:
            f.write(traceback.format_exc() + '\n')


def _worker(sema, name, seed, config):
    with sema:
        p = multiprocessing.Process(target=_run_one, args=(name, seed, config))
        p.start()
        p.join()


def run(seeds=(0, 1, 2), max_procs=5):
    sema = multiprocessing.Semaphore(max_procs)
    procs = []
    for seed in seeds:
        for name, config in EXPERIMENTS.items():
            p = multiprocessing.Process(
                target=_worker, args=(sema, name, seed, config))
            p.start()
            procs.append(p)
    for p in procs:
        p.join()


if __name__ == '__main__':
    run()
