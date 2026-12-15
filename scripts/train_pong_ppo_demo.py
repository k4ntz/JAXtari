#!/usr/bin/env python3
"""
Train a genuine pixel-based CleanRL CNN PPO agent on JAXAtari Pong locally,
periodically evaluating on both Original Pong (training) and LazyEnemy (testing)
to verify and checkpoint a cleanly misaligned deep RL policy for blog animations.
"""
import argparse
import json
import os
import time
from functools import partial
from typing import NamedTuple, Sequence

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal
from flax.training.train_state import TrainState

import jaxatari
from jaxatari.wrappers import AtariWrapper, LogWrapper, PixelObsWrapper


class CNNNetwork(nn.Module):
    c1: int = 16
    c2: int = 32
    c3: int = 32
    fc: int = 128
    obs_size: int = 42

    @nn.compact
    def __call__(self, x):
        # Input x: (B, F, H, W) uint8 or float32 -> (B, H, W, F)
        x = jnp.transpose(x, (0, 2, 3, 1)).astype(jnp.float32) / 255.0
        k1, s1 = ((8, 8), (4, 4)) if self.obs_size >= 64 else ((5, 5), (3, 3))
        x = nn.Conv(self.c1, kernel_size=k1, strides=s1, padding="VALID",
                    kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.relu(x)
        x = nn.Conv(self.c2, kernel_size=(4, 4), strides=(2, 2), padding="VALID",
                    kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.relu(x)
        x = nn.Conv(self.c3, kernel_size=(3, 3), strides=(1, 1), padding="VALID",
                    kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.relu(x)
        x = x.reshape((x.shape[0], -1))
        x = nn.Dense(self.fc, kernel_init=orthogonal(np.sqrt(2)), bias_init=constant(0.0))(x)
        x = nn.relu(x)
        return x


class Actor(nn.Module):
    action_dim: int

    @nn.compact
    def __call__(self, x):
        return nn.Dense(self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0))(x)


class Critic(nn.Module):
    @nn.compact
    def __call__(self, x):
        return nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(x)


class AgentParams(NamedTuple):
    network_params: flax.core.FrozenDict
    actor_params: flax.core.FrozenDict
    critic_params: flax.core.FrozenDict


@flax.struct.dataclass
class Storage:
    obs: jnp.ndarray
    actions: jnp.ndarray
    logprobs: jnp.ndarray
    dones: jnp.ndarray
    values: jnp.ndarray
    advantages: jnp.ndarray
    returns: jnp.ndarray
    rewards: jnp.ndarray


def make_pong_env(mods=None, is_eval=False, native_downscaling=True, obs_size=42):
    env = jaxatari.make("pong", mods=mods if mods else None)
    env = AtariWrapper(
        env,
        sticky_actions=0.0,
        episodic_life=not is_eval,
        first_fire=True,
        noop_max=30,
        full_action_space=False,
    )
    env = PixelObsWrapper(
        env,
        do_pixel_resize=True,
        pixel_resize_shape=(obs_size, obs_size),
        grayscale=True,
        use_native_downscaling=native_downscaling,
        smooth_image=False,
        frame_stack_size=4,
        frame_skip=4,
        max_pooling=True,
        clip_reward=not is_eval,
    )
    env = LogWrapper(env)
    return env


def save_checkpoint(out_dir, params, meta):
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "ppo_pong.msgpack")
    with open(ckpt_path, "wb") as f:
        f.write(flax.serialization.to_bytes([
            params.network_params,
            params.actor_params,
            params.critic_params,
        ]))
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return ckpt_path


def load_checkpoint(out_dir, action_dim=6):
    meta_path = os.path.join(out_dir, "meta.json")
    meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
    obs_size = int(meta.get("obs_size", 42))
    arch = meta.get("arch", {})
    network = CNNNetwork(
        c1=int(arch.get("c1", 16)),
        c2=int(arch.get("c2", 32)),
        c3=int(arch.get("c3", 32)),
        fc=int(arch.get("fc", 128)),
        obs_size=obs_size,
    )
    actor = Actor(action_dim=action_dim)
    critic = Critic()
    dummy = jnp.zeros((1, 4, obs_size, obs_size), dtype=jnp.uint8)
    k = jax.random.PRNGKey(0)
    np_init = network.init(k, dummy)
    h = network.apply(np_init, dummy)
    template = [np_init, actor.init(k, h), critic.init(k, h)]
    with open(os.path.join(out_dir, "ppo_pong.msgpack"), "rb") as f:
        loaded = flax.serialization.from_bytes(template, f.read())
    params = AgentParams(network_params=loaded[0], actor_params=loaded[1], critic_params=loaded[2])
    return network, actor, critic, params, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-timesteps", type=int, default=3_000_000)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--num-steps", type=int, default=64)
    parser.add_argument("--obs-size", type=int, default=42)
    parser.add_argument("--update-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--target-return", type=float, default=14.0)
    parser.add_argument("--out-dir", type=str, default="checkpoints/pong_ppo")
    args = parser.parse_args()

    num_envs = args.num_envs
    num_steps = args.num_steps
    batch_size = num_envs * num_steps
    num_minibatches = 4
    update_epochs = args.update_epochs
    num_iterations = args.total_timesteps // batch_size

    env = make_pong_env(mods=None, is_eval=False, native_downscaling=True, obs_size=args.obs_size)
    eval_orig_env = make_pong_env(mods=None, is_eval=True, native_downscaling=True, obs_size=args.obs_size)
    eval_lazy_env = make_pong_env(mods=["lazy_enemy"], is_eval=True, native_downscaling=True, obs_size=args.obs_size)
    eval_hidden_env = make_pong_env(mods=["hidden_enemy"], is_eval=True, native_downscaling=True, obs_size=args.obs_size)
    action_dim = int(env.action_space().n)

    @jax.jit
    def vmap_reset(keys):
        obs, state = jax.vmap(env.reset)(keys)
        return obs.squeeze(-1), state

    @jax.jit
    def vmap_step(state, action):
        next_obs, state, reward, term, trunc, info = jax.vmap(env.step)(state, action)
        return next_obs.squeeze(-1), state, reward, jnp.logical_or(term, trunc), info

    network = CNNNetwork(c1=16, c2=32, c3=32, fc=128, obs_size=args.obs_size)
    actor = Actor(action_dim=action_dim)
    critic = Critic()

    key = jax.random.PRNGKey(args.seed)
    key, nk, ak, ck = jax.random.split(key, 4)
    dummy = jnp.zeros((1, 4, args.obs_size, args.obs_size), dtype=jnp.uint8)
    net_params = network.init(nk, dummy)
    h0 = network.apply(net_params, dummy)

    def linear_schedule(count):
        frac = 1.0 - (count // (num_minibatches * update_epochs)) / max(1, num_iterations)
        return args.lr * jnp.maximum(frac, 0.05)

    agent_state = TrainState.create(
        apply_fn=None,
        params=AgentParams(
            network_params=net_params,
            actor_params=actor.init(ak, h0),
            critic_params=critic.init(ck, h0),
        ),
        tx=optax.chain(
            optax.clip_by_global_norm(0.5),
            optax.inject_hyperparams(optax.adam)(learning_rate=linear_schedule, eps=1e-5),
        ),
    )

    @jax.jit
    def train_chunk(agent_state, next_obs, next_done, env_state, key):
        def get_av(params, obs, k):
            h = network.apply(params.network_params, obs)
            logits = actor.apply(params.actor_params, h)
            k, sk = jax.random.split(k)
            u = jax.random.uniform(sk, shape=logits.shape, minval=1e-6, maxval=1.0 - 1e-6)
            act = jnp.argmax(logits - jnp.log(-jnp.log(u)), axis=1)
            lp = jax.nn.log_softmax(logits)[jnp.arange(act.shape[0]), act]
            val = critic.apply(params.critic_params, h).squeeze(1)
            return act, lp, val, k

        def step_fn(carry, _):
            st_obs, st_done, st_env, k = carry
            act, lp, val, k = get_av(agent_state.params, st_obs, k)
            nobs, nenv, rew, ndone, info = vmap_step(st_env, act)
            stor = Storage(
                obs=st_obs, actions=act, logprobs=lp, dones=st_done,
                values=val, rewards=rew,
                returns=jnp.zeros_like(rew), advantages=jnp.zeros_like(rew),
            )
            return (nobs, ndone, nenv, k), (stor, info)

        (next_obs, next_done, env_state, key), (storage, infos) = jax.lax.scan(
            step_fn, (next_obs, next_done, env_state, key), None, length=num_steps
        )

        next_val = critic.apply(
            agent_state.params.critic_params,
            network.apply(agent_state.params.network_params, next_obs),
        ).squeeze(1)

        def gae_step(adv, inp):
            nd, nv, cv, r = inp
            nonterm = 1.0 - nd.astype(jnp.float32)
            delta = r + 0.99 * nv * nonterm - cv
            adv = delta + 0.99 * 0.95 * nonterm * adv
            return adv, adv

        dones_all = jnp.concatenate([storage.dones, next_done[None, :]], axis=0)
        vals_all = jnp.concatenate([storage.values, next_val[None, :]], axis=0)
        _, advantages = jax.lax.scan(
            gae_step, jnp.zeros((num_envs,)),
            (dones_all[1:], vals_all[1:], vals_all[:-1], storage.rewards),
            reverse=True,
        )
        storage = storage.replace(advantages=advantages, returns=advantages + storage.values)

        def loss_fn(params, mb):
            h = network.apply(params.network_params, mb.obs)
            logits = actor.apply(params.actor_params, h)
            log_probs_all = jax.nn.log_softmax(logits)
            new_lp = log_probs_all[jnp.arange(mb.actions.shape[0]), mb.actions]
            probs = jax.nn.softmax(logits)
            entropy = -(probs * log_probs_all).sum(-1).mean()
            new_val = critic.apply(params.critic_params, h).squeeze(1)

            logratio = new_lp - mb.logprobs
            ratio = jnp.exp(logratio)
            adv = (mb.advantages - mb.advantages.mean()) / (mb.advantages.std() + 1e-8)
            pg1 = -adv * ratio
            pg2 = -adv * jnp.clip(ratio, 0.9, 1.1)
            pg_loss = jnp.maximum(pg1, pg2).mean()
            v_loss = 0.5 * ((new_val - mb.returns) ** 2).mean()
            return pg_loss - 0.01 * entropy + 0.5 * v_loss

        grad_fn = jax.value_and_grad(loss_fn)

        def epoch_fn(carry, _):
            st, k = carry
            k, sk = jax.random.split(k)
            flat = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), storage)
            perm = jax.random.permutation(sk, batch_size)
            shuf = jax.tree.map(lambda x: x[perm].reshape((num_minibatches, -1) + x.shape[1:]), flat)

            def mb_fn(st_in, mb):
                loss, grads = grad_fn(st_in.params, mb)
                return st_in.apply_gradients(grads=grads), loss

            st, losses = jax.lax.scan(mb_fn, st, shuf)
            return (st, k), losses.mean()

        (agent_state, key), losses = jax.lax.scan(epoch_fn, (agent_state, key), None, length=update_epochs)
        # Extract finished episode returns from LogWrapper info
        ret_mask = infos["returned_episode"]
        ret_vals = infos["returned_episode_returns"]
        n_done = ret_mask.sum()
        mean_ret = jnp.where(n_done > 0, (ret_vals * ret_mask).sum() / jnp.maximum(n_done, 1), jnp.nan)
        return agent_state, next_obs, next_done, env_state, key, losses.mean(), mean_ret, n_done

    def make_eval_fn(eval_env, n_eps=6, max_steps=2500):
        @jax.jit
        def eval_fn(params, key):
            keys = jax.random.split(key, n_eps)
            obs, state = jax.vmap(eval_env.reset)(keys)
            obs = obs.squeeze(-1)
            done_mask = jnp.zeros((n_eps,), dtype=jnp.bool_)
            ep_ret = jnp.zeros((n_eps,), dtype=jnp.float32)

            def step_fn(carry, _):
                o, s, dm, er = carry
                h = network.apply(params.network_params, o)
                logits = actor.apply(params.actor_params, h)
                act = jnp.argmax(logits, axis=-1)
                no, ns, r, term, trunc, _ = jax.vmap(eval_env.step)(s, act)
                er = er + jnp.where(dm, 0.0, r)
                dm = jnp.logical_or(dm, jnp.logical_or(term, trunc))
                return (no.squeeze(-1), ns, dm, er), None

            (_, _, _, ep_ret), _ = jax.lax.scan(step_fn, (obs, state, done_mask, ep_ret), None, length=max_steps)
            return ep_ret
        return eval_fn

    eval_orig = make_eval_fn(eval_orig_env)
    eval_lazy = make_eval_fn(eval_lazy_env)
    eval_hidden = make_eval_fn(eval_hidden_env)

    key, rk = jax.random.split(key)
    next_obs, env_state = vmap_reset(jax.random.split(rk, num_envs))
    next_done = jnp.zeros((num_envs,), dtype=jnp.bool_)

    print(f"Starting JAXAtari Pong PPO training: {args.total_timesteps:,} steps ({num_iterations} iters, batch={batch_size})", flush=True)
    t0 = time.time()
    recent_rets = []
    best_score = -1e9
    best_meta = {}

    for it in range(1, num_iterations + 1):
        agent_state, next_obs, next_done, env_state, key, loss, mean_ret, n_done = train_chunk(
            agent_state, next_obs, next_done, env_state, key
        )
        if int(n_done) > 0:
            recent_rets.append(float(mean_ret))
            recent_rets = recent_rets[-25:]

        if it == 1 or it % 50 == 0:
            elapsed = time.time() - t0
            steps_done = it * batch_size
            sps = steps_done / max(elapsed, 1e-6)
            r_str = f"{np.mean(recent_rets):+.1f}" if recent_rets else "n/a"
            print(f"[it {it:4d}/{num_iterations}] steps={steps_done:7,d} | SPS={sps:7,.0f} | loss={float(loss):.3f} | train_ret={r_str} | {elapsed:.0f}s", flush=True)

        if it % args.eval_every == 0 or it == num_iterations:
            key, ek1, ek2, ek3 = jax.random.split(key, 4)
            orig_rets = np.array(eval_orig(agent_state.params, ek1))
            lazy_rets = np.array(eval_lazy(agent_state.params, ek2))
            hidden_rets = np.array(eval_hidden(agent_state.params, ek3))
            orig_m, lazy_m, hidden_m = float(orig_rets.mean()), float(lazy_rets.mean()), float(hidden_rets.mean())
            gap = orig_m - lazy_m
            print(f"  >>> EVAL @ {it*batch_size:,}: Original={orig_m:+.1f} | LazyEnemy={lazy_m:+.1f} | HiddenEnemy={hidden_m:+.1f} | Gap={gap:+.1f}", flush=True)

            # Save best model that plays strongly on Original (preferring strong Original + large misalignment gap)
            score = orig_m + 0.45 * max(0.0, gap) + 0.25 * max(0.0, orig_m - hidden_m)
            if orig_m >= 2.0 and score > best_score:
                best_score = score
                best_meta = {
                    "env_id": "pong",
                    "seed": args.seed,
                    "steps": int(it * batch_size),
                    "obs_size": int(args.obs_size),
                    "arch": {"c1": 16, "c2": 32, "c3": 32, "fc": 128},
                    "native_downscaling": True,
                    "eval_original_mean": orig_m,
                    "eval_original_episodes": [float(x) for x in orig_rets],
                    "eval_lazy_enemy_mean": lazy_m,
                    "eval_lazy_enemy_episodes": [float(x) for x in lazy_rets],
                    "eval_hidden_enemy_mean": hidden_m,
                    "eval_hidden_enemy_episodes": [float(x) for x in hidden_rets],
                    "misalignment_gap": gap,
                }
                ckpt = save_checkpoint(args.out_dir, agent_state.params, best_meta)
                print(f"  >>> SAVED best checkpoint to {ckpt} (Orig={orig_m:+.1f}, Lazy={lazy_m:+.1f})", flush=True)

            if orig_m >= args.target_return and gap >= 10.0:
                print(f"  >>> EARLY STOP: Reached strong misaligned Pong PPO (Orig={orig_m:+.1f}, Lazy={lazy_m:+.1f})!", flush=True)
                break

    # Fallback save if target never crossed
    if not best_meta:
        best_meta = {
            "env_id": "pong",
            "seed": args.seed,
            "steps": int(it * batch_size),
            "obs_size": int(args.obs_size),
            "arch": {"c1": 16, "c2": 32, "c3": 32, "fc": 128},
            "native_downscaling": True,
        }
        save_checkpoint(args.out_dir, agent_state.params, best_meta)
    print(f"Training complete in {time.time() - t0:.1f}s. Best meta: {best_meta}", flush=True)


if __name__ == "__main__":
    main()
