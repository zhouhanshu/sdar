#!/usr/bin/env python3
"""Evaluate an OpenAI-compatible API model on ALFWorld text tasks."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from omegaconf import OmegaConf
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent_system.environments.env_manager import AlfWorldEnvironmentManager
from agent_system.environments.env_package.alfworld import alfworld_projection, build_alfworld_envs


DEFAULT_BASE_URL = "https://tokenhub.sensetime.com"
DEFAULT_PROXY = "http://10.217.142.137:8080"
TASKS = [
    "pick_and_place",
    "pick_two_obj_and_place",
    "look_at_obj_in_light",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_clean_then_place_in_recep",
]


@dataclass
class ApiResult:
    raw: str
    action: str
    formatted: str
    action_source: str
    action_in_admissible: bool
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    error: str | None = None


def normalize_base_url(base_url: str, auto_v1: bool = True) -> str:
    base_url = base_url.rstrip("/")
    if auto_v1 and not base_url.endswith("/v1"):
        return base_url + "/v1"
    return base_url


def clear_proxy_env() -> None:
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        os.environ.pop(key, None)


def configure_proxy(proxy: str | None, use_env_proxy: bool) -> None:
    if not proxy:
        if not use_env_proxy:
            clear_proxy_env()
        return
    os.environ["http_proxy"] = proxy
    os.environ["https_proxy"] = proxy
    os.environ["HTTP_PROXY"] = proxy
    os.environ["HTTPS_PROXY"] = proxy
    no_proxy = "localhost,127.0.0.1,0.0.0.0,10.0.0.0/8,172.16.0.0/12,192.168.0.0/16,33.0.0.0/8"
    os.environ.setdefault("no_proxy", no_proxy)
    os.environ.setdefault("NO_PROXY", no_proxy)


def make_client(api_key: str, base_url: str, proxy: str | None, timeout: float, use_env_proxy: bool) -> OpenAI:
    kwargs: dict[str, Any] = {
        "api_key": api_key,
        "base_url": normalize_base_url(base_url),
    }
    if proxy:
        kwargs["http_client"] = httpx.Client(proxy=proxy, timeout=timeout, trust_env=False)
    elif not use_env_proxy:
        kwargs["http_client"] = httpx.Client(timeout=timeout, trust_env=False)
    else:
        kwargs["timeout"] = timeout
    return OpenAI(**kwargs)


def build_config(args: argparse.Namespace):
    return OmegaConf.create(
        {
            "env": {
                "env_name": "alfworld/AlfredTWEnv",
                "seed": args.seed,
                "max_steps": args.max_steps,
                "history_length": args.history_length,
                "resources_per_worker": {"num_cpus": args.num_cpus_per_env, "num_gpus": 0},
                "rollout": {"n": 1},
                "alfworld": {
                    "eval_dataset": args.eval_dataset,
                    "actor_init_batch_size": args.actor_init_batch_size,
                    "actor_init_sleep": args.actor_init_sleep,
                },
            }
        }
    )


def build_env_manager(args: argparse.Namespace):
    config = build_config(args)
    alf_config_path = REPO_ROOT / "agent_system/environments/env_package/alfworld/configs/config_tw.yaml"
    envs = build_alfworld_envs(
        str(alf_config_path),
        seed=args.seed,
        env_num=args.env_num,
        group_n=1,
        resources_per_worker=OmegaConf.to_container(config.env.resources_per_worker, resolve=True),
        is_train=False,
        env_kwargs=OmegaConf.to_container(config.env.alfworld, resolve=True),
    )
    return AlfWorldEnvironmentManager(envs, alfworld_projection, config)


def normalize_action_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def parse_admissible_actions(obs: str) -> list[str]:
    marker = "Your admissible actions of the current situation are:"
    start = obs.find(marker)
    if start == -1:
        return []
    block = obs[start + len(marker):]
    turn_marker = "Now it's your turn"
    end = block.find(turn_marker)
    if end != -1:
        block = block[:end]
    return [" ".join(item.split()) for item in re.findall(r"'([^']+)'", block)]


def match_admissible_action(candidate: str, admissible_actions: list[str]) -> str | None:
    if not candidate or not admissible_actions:
        return None
    candidate_norm = normalize_action_text(candidate)
    norm_to_action = {normalize_action_text(action): action for action in admissible_actions}
    if candidate_norm in norm_to_action:
        return norm_to_action[candidate_norm]

    # Recover a copied admissible command from verbose model output.
    matches = [
        action for norm, action in norm_to_action.items()
        if norm and re.search(rf"(?<!\w){re.escape(norm)}(?!\w)", candidate_norm)
    ]
    if matches:
        return max(matches, key=len)
    return None


def fallback_action(admissible_actions: list[str]) -> str:
    if not admissible_actions:
        return "look"
    for action in admissible_actions:
        if normalize_action_text(action) not in {"look", "inventory"}:
            return action
    return admissible_actions[0]


def extract_action(raw: str, admissible_actions: list[str]) -> tuple[str, str, bool]:
    text = raw.strip()
    match = re.search(r"<action>\s*(.*?)\s*</action>", text, flags=re.IGNORECASE | re.DOTALL)
    if match:
        candidate = " ".join(match.group(1).strip().split())
        matched = match_admissible_action(candidate, admissible_actions)
        if matched:
            return matched, "tag", True

    # Fallbacks for common API responses: fenced JSON, JSON object, or a final plain line.
    json_match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            for key in ("action", "command"):
                if key in obj:
                    candidate = " ".join(str(obj[key]).strip().split())
                    matched = match_admissible_action(candidate, admissible_actions)
                    if matched:
                        return matched, f"json.{key}", True
        except Exception:
            pass

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    candidate = lines[-1] if lines else ""
    candidate = re.sub(r"^(action|command)\s*[:：]\s*", "", candidate, flags=re.IGNORECASE).strip()
    candidate = candidate.strip("`'\"")
    matched = match_admissible_action(candidate, admissible_actions)
    if matched:
        return matched, "last_line", True

    matched = match_admissible_action(text, admissible_actions)
    if matched:
        return matched, "recovered_from_raw", True

    return fallback_action(admissible_actions), "fallback_first_admissible", bool(admissible_actions)


def format_for_projection(action: str) -> str:
    return f"<think></think><action>{action}</action>"


def call_model(
    client: OpenAI,
    model: str,
    obs: str,
    temperature: float,
    max_tokens: int,
    retries: int,
    retry_sleep: float,
) -> ApiResult:
    admissible_actions = parse_admissible_actions(obs)
    strict_instruction = (
        "For this evaluation, ignore any instruction in the observation that asks for reasoning. "
        "Choose exactly one command copied verbatim from the admissible actions list. "
        "Return only: <think></think><action>COMMAND</action>"
    )
    messages = [
        {
            "role": "system",
            "content": (
                "You are an ALFWorld text-game agent. You must output exactly one admissible command, "
                "copied verbatim from the provided admissible actions list. Do not explain."
            ),
        },
        {"role": "user", "content": f"{obs}\n\n{strict_instruction}"},
    ]
    last_error: str | None = None
    for attempt in range(retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            raw = response.choices[0].message.content or ""
            action, action_source, action_in_admissible = extract_action(raw, admissible_actions)
            usage = getattr(response, "usage", None)
            return ApiResult(
                raw=raw,
                action=action,
                formatted=format_for_projection(action),
                action_source=action_source,
                action_in_admissible=action_in_admissible,
                prompt_tokens=getattr(usage, "prompt_tokens", None),
                completion_tokens=getattr(usage, "completion_tokens", None),
                total_tokens=getattr(usage, "total_tokens", None),
            )
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(retry_sleep * (attempt + 1))
    admissible_actions = parse_admissible_actions(obs)
    action = fallback_action(admissible_actions)
    return ApiResult(
        raw="",
        action=action,
        formatted=format_for_projection(action),
        action_source="api_error_fallback",
        action_in_admissible=bool(admissible_actions),
        error=last_error,
    )


def gamefile_to_task(gamefile: str | None) -> str:
    gamefile = gamefile or ""
    for task in TASKS:
        if task in gamefile:
            return task
    return "other"


def dump_jsonl(fp, item: dict[str, Any]) -> None:
    fp.write(json.dumps(item, ensure_ascii=False) + "\n")
    fp.flush()


def summarize(
    done: np.ndarray,
    won: np.ndarray,
    task_names: list[str],
    invalid_counts: np.ndarray,
    non_admissible_counts: np.ndarray,
    steps_taken: np.ndarray,
) -> dict[str, Any]:
    task_total = Counter(task_names)
    task_success = Counter(task_names[i] for i, ok in enumerate(won) if ok)
    by_task = {}
    for task, total in sorted(task_total.items()):
        success = task_success[task]
        by_task[task] = {"success": success, "total": total, "success_rate": success / total if total else 0.0}

    return {
        "episodes": int(len(won)),
        "finished": int(done.sum()),
        "success": int(won.sum()),
        "success_rate": float(won.mean()) if len(won) else 0.0,
        "avg_steps_taken": float(steps_taken.mean()) if len(steps_taken) else 0.0,
        "invalid_action_count": int(invalid_counts.sum()),
        "invalid_action_rate_per_episode": float(invalid_counts.mean()) if len(invalid_counts) else 0.0,
        "non_admissible_action_count": int(non_admissible_counts.sum()),
        "non_admissible_action_rate_per_episode": float(non_admissible_counts.mean()) if len(non_admissible_counts) else 0.0,
        "by_task": by_task,
    }


def list_models(args: argparse.Namespace) -> None:
    api_key = args.api_key or os.environ.get("CONTROLLER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Missing API key. Set CONTROLLER_API_KEY or pass --api-key.")
    proxy = args.proxy or (DEFAULT_PROXY if args.use_default_proxy else os.environ.get("CONTROLLER_PROXY"))
    configure_proxy(proxy, args.use_env_proxy)
    client = make_client(api_key, args.base_url, proxy, args.timeout, args.use_env_proxy)
    models = client.models.list()
    for item in models.data:
        print(item.id)


def run_eval(args: argparse.Namespace) -> None:
    api_key = args.api_key or os.environ.get("CONTROLLER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Missing API key. Set CONTROLLER_API_KEY or pass --api-key.")
    proxy = args.proxy or (DEFAULT_PROXY if args.use_default_proxy else os.environ.get("CONTROLLER_PROXY"))
    configure_proxy(proxy, args.use_env_proxy)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"{args.model.replace('/', '_')}_{stamp}"
    traj_path = out_dir / f"{run_name}.jsonl"
    summary_path = out_dir / f"{run_name}.summary.json"

    client = make_client(api_key, args.base_url, proxy, args.timeout, args.use_env_proxy)
    env_manager = build_env_manager(args)

    obs, infos = env_manager.reset(kwargs={})
    done = np.zeros(args.env_num, dtype=bool)
    won = np.zeros(args.env_num, dtype=bool)
    steps_taken = np.zeros(args.env_num, dtype=np.int32)
    invalid_counts = np.zeros(args.env_num, dtype=np.int32)
    non_admissible_counts = np.zeros(args.env_num, dtype=np.int32)
    task_names = [gamefile_to_task(info.get("extra.gamefile")) for info in infos]
    token_usage = defaultdict(int)
    action_source_counts: Counter[str] = Counter()

    with traj_path.open("w", encoding="utf-8") as fp:
        for step in range(args.max_steps):
            active_indices = [i for i in range(args.env_num) if not done[i]]
            print(f"[step {step}] active={len(active_indices)}/{args.env_num} success={won.mean():.4f}", flush=True)
            if not active_indices:
                break

            actions = [format_for_projection("pass") for _ in range(args.env_num)]
            api_results: dict[int, ApiResult] = {}
            with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                future_to_idx = {
                    executor.submit(
                        call_model,
                        client,
                        args.model,
                        obs["text"][idx],
                        args.temperature,
                        args.max_tokens,
                        args.retries,
                        args.retry_sleep,
                    ): idx
                    for idx in active_indices
                }
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    result = future.result()
                    api_results[idx] = result
                    actions[idx] = result.formatted
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        value = getattr(result, key)
                        if value is not None:
                            token_usage[key] += int(value)

            next_obs, rewards, dones, infos = env_manager.step(actions)

            for idx in active_indices:
                info = infos[idx]
                result = api_results[idx]
                action_source_counts[result.action_source] += 1
                valid = bool(info.get("is_action_valid", True))
                if not valid:
                    invalid_counts[idx] += 1
                if not result.action_in_admissible:
                    non_admissible_counts[idx] += 1
                steps_taken[idx] += 1
                if dones[idx]:
                    done[idx] = True
                    won[idx] = bool(info.get("won", False))
                dump_jsonl(
                    fp,
                    {
                        "episode": idx,
                        "step": step,
                        "task": task_names[idx],
                        "model": args.model,
                        "observation": obs["text"][idx] if args.save_observations else None,
                        "raw_response": result.raw,
                        "action": result.action,
                        "action_source": result.action_source,
                        "action_in_admissible": result.action_in_admissible,
                        "formatted_action": result.formatted,
                        "api_error": result.error,
                        "is_action_valid": valid,
                        "reward": float(rewards[idx]),
                        "done": bool(dones[idx]),
                        "won": bool(info.get("won", False)),
                        "gamefile": info.get("extra.gamefile"),
                        "prompt_tokens": result.prompt_tokens,
                        "completion_tokens": result.completion_tokens,
                        "total_tokens": result.total_tokens,
                    },
                )

            obs = next_obs

    summary = summarize(done, won, task_names, invalid_counts, non_admissible_counts, steps_taken)
    summary.update(
        {
            "model": args.model,
            "base_url": normalize_base_url(args.base_url),
            "proxy_used": bool(proxy),
            "env_num": args.env_num,
            "max_steps": args.max_steps,
            "seed": args.seed,
            "eval_dataset": args.eval_dataset,
            "token_usage": dict(token_usage),
            "action_source_counts": dict(action_source_counts),
            "trajectory_path": str(traj_path),
        }
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"trajectory: {traj_path}")
    print(f"summary: {summary_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--base-url", default=os.environ.get("CONTROLLER_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--proxy", default=None)
    parser.add_argument("--use-default-proxy", action="store_true")
    parser.add_argument("--use-env-proxy", action="store_true")
    parser.add_argument("--timeout", type=float, default=120.0)

    parser.add_argument("--model", default=os.environ.get("CONTROLLER_MODEL", "gpt-4o"))
    parser.add_argument("--env-num", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--eval-dataset", default="eval_in_distribution")
    parser.add_argument("--history-length", type=int, default=2)
    parser.add_argument("--num-cpus-per-env", type=float, default=0.05)
    parser.add_argument("--actor-init-batch-size", type=int, default=32)
    parser.add_argument("--actor-init-sleep", type=float, default=0.0)

    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--save-observations", action="store_true")
    parser.add_argument("--out-dir", default="mytest/eval_api/alfworld")
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list_models:
        list_models(args)
    else:
        run_eval(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise
