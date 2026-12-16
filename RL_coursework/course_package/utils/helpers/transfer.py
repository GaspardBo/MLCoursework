"""Training over a sequence of households (transfer / continual learning).

A curriculum trains ONE shared policy in stages. Stage ``k`` gives ``train`` an
environment with household ``k`` only, plus the policy returned by stage ``k - 1``
(``None`` at the first stage). Nothing but the policy object is carried between
stages: it is pickled and unpickled, as in grading, and must stay below
``MAX_POLICY_BYTES``. After every stage the policy is evaluated on every household
of a validation environment, which gives a matrix of mean episode returns.

A stage that uses up its budget never aborts the curriculum. ``train`` is still
running and the budget is consumed, the function is stopped and the policy it holds
is carried on.
"""

import ast
import ctypes
import inspect
import pickle
import textwrap
import threading
from collections.abc import Callable, Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter
from types import FrameType
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from course_package import Expert, MARLEnv, select_prosumers
from course_package.environment.wrappers import BudgetExceededError
from course_package.utils.helpers.helpers import (
    BaseAlgorithmConfig,
    _shared_policy_actions,
    expert_actions,
)

MAX_POLICY_BYTES = 50 * 1024**2
"""Largest pickled policy that may be carried from one stage to the next."""

STAGE_SEED_STRIDE = 10_000
"""Stage ``k`` is trained with seed ``seed + STAGE_SEED_STRIDE * k``."""

NUM_THREADS = 1
"""PyTorch threads during a curriculum, as in grading (small networks run faster on one)."""

RETURN_RESERVE = 2.0
"""Seconds of the stage budget left to ``train`` for returning (at most 20 % of it)."""

TrainFn = Callable[[MARLEnv, BaseAlgorithmConfig, int, Any], tuple[Any, dict]]


class ZeroPolicy:
    """Reference policy that always returns the zero action (devices idle)."""

    def __init__(self, action_dim: int = 2) -> None:
        self.action_dim = action_dim

    def act(self, local_obs: NDArray) -> NDArray:
        return np.zeros(self.action_dim, dtype=np.float32)


@dataclass(frozen=True)
class StageReport:
    """Cost of one stage of a curriculum."""

    house: str
    steps: int
    seconds: float
    policy_bytes: int
    paths: dict


@dataclass(frozen=True)
class CurriculumResult:
    """Outcome of ``run_curriculum``.

    Attributes
    ----------
    policy
        Policy of the last stage.
    stage_houses : list[str]
        Household trained at each stage, in order.
    eval_houses : list[str]
        Households of the validation environment (columns of ``returns``).
    returns : NDArray
        ``(num_stages, num_eval_houses)`` mean episode return of every validation
        household after each stage.
    stages : list[StageReport]
        Steps, time and policy size of each stage.
    """

    policy: Any
    stage_houses: list[str]
    eval_houses: list[str]
    returns: NDArray
    stages: list[StageReport]


def episode_starts(env_config: dict) -> list[int]:
    """Return the weekly episode starts of ``env_config``, as the environment sees them."""
    return [int(s) for s in MARLEnv(env_config).valid_episode_starts]


def split_validation(env_config: dict, n_weeks: int = 8) -> tuple[dict, dict]:
    """Split the episodes of ``env_config`` into training and validation configs.

    The last ``n_weeks`` weekly episodes go to validation. The training environment
    cannot be reset to them (``scenarios.episode_starts``).
    """
    starts = episode_starts(env_config)
    if not 0 < n_weeks < len(starts):
        raise ValueError(f"n_weeks must be in [1, {len(starts) - 1}], got {n_weeks}")
    train_config, val_config = deepcopy(env_config), deepcopy(env_config)
    train_config["scenarios"]["episode_starts"] = starts[:-n_weeks]
    val_config["scenarios"]["episode_starts"] = starts[-n_weeks:]
    return train_config, val_config


def make_stage_env(env_config: dict, house: str) -> MARLEnv:
    """Return an environment with ``house`` only."""
    return MARLEnv(select_prosumers(env_config, [house]))


def _episode_returns(
    env: MARLEnv,
    joint_action: Callable[[NDArray], NDArray],
    seed: int,
    on_reset: Callable[[], None] = lambda: None,
) -> NDArray:
    """Run every episode of ``env`` once; ``(num_episodes, num_agents)`` returns."""
    starts = env.valid_episode_starts
    returns = np.zeros((len(starts), env.num_agents), dtype=np.float32)
    for i, start in enumerate(starts):
        obs, _ = env.reset(seed=seed + i, options={"episode_start": int(start)})
        on_reset()
        done = False
        while not done:
            obs, rewards, done, _, _ = env.step(joint_action(obs))
            returns[i] += rewards
    return returns


def evaluate_households(env: MARLEnv, policy: Any, seed: int = 1234) -> NDArray:
    """Run every episode of ``env`` once with the deterministic ``policy.act``.

    Households are independent, so one rollout gives the return of each of them.

    Returns
    -------
    NDArray
        ``(num_episodes, num_agents)`` episode returns.
    """
    return _episode_returns(
        env, lambda obs: _shared_policy_actions(env, policy, obs), seed
    )


def evaluate_expert_households(
    env: MARLEnv, experts: list[Expert], seed: int = 1234
) -> NDArray:
    """Run every episode of ``env`` once with the experts (same episodes as
    ``evaluate_households``).

    Returns
    -------
    NDArray
        ``(num_episodes, num_agents)`` episode returns.
    """

    def reset_experts() -> None:
        for expert in experts:
            expert.reset()

    return _episode_returns(
        env, lambda obs: expert_actions(env, experts), seed, reset_experts
    )


def _set_async_error(thread_id: int, error: type[BaseException] | None) -> None:
    """Raise ``error`` in a running thread; ``None`` cancels one not raised yet."""
    ctypes.pythonapi.PyThreadState_SetAsyncExc(
        ctypes.c_ulong(thread_id), None if error is None else ctypes.py_object(error)
    )


def check_stage_budget(
    thread_id: int, finished: threading.Event, lock: threading.Lock, max_time: float
) -> None:
    """Stop the training thread if it has not ``finished`` after ``max_time`` seconds.

    Runs in its own thread, next to ``train``. Repeats every second in case the
    interruption is lost (e.g. raised inside a destructor).
    """
    timeout = min(max_time, threading.TIMEOUT_MAX)
    while not finished.wait(timeout):
        with lock:
            if finished.is_set():
                return
            _set_async_error(thread_id, BudgetExceededError)
        timeout = 1.0


def _returned_pairs(node: ast.AST) -> Iterator[list[ast.expr]]:
    """Yield the ``[a, b]`` of every ``return a, b``, skipping nested functions."""
    for child in ast.iter_child_nodes(node):
        if isinstance(
            child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
        ):
            continue
        if (
            isinstance(child, ast.Return)
            and isinstance(child.value, ast.Tuple)
            and len(child.value.elts) == 2
        ):
            yield child.value.elts
        yield from _returned_pairs(child)


def _lookup(expr: ast.expr, variables: dict[str, Any]) -> Any:
    """Value of a plain or dotted name (``agent``, ``trainer.policy``), else ``None``."""
    if isinstance(expr, ast.Name):
        return variables.get(expr.id)
    if isinstance(expr, ast.Attribute):
        return getattr(_lookup(expr.value, variables), expr.attr, None)
    return None


def _held_result(frame: FrameType) -> tuple[Any, dict]:
    """Return the ``(policy, paths)`` held by a ``train`` call that was stopped.

    They are the variables named in its last ``return <policy>, <paths>``, whatever
    their names. Falls back to the ``policy`` argument and to no paths.
    """
    variables = dict(frame.f_locals)
    try:
        source = textwrap.dedent(inspect.getsource(frame.f_code))
        pairs = list(_returned_pairs(ast.parse(source).body[0]))
    except (OSError, SyntaxError, IndexError):
        pairs = []
    policy, paths = (
        (_lookup(e, variables) for e in pairs[-1]) if pairs else (None, None)
    )
    if not callable(getattr(policy, "act", None)):
        policy = variables.get("policy")
    return policy, paths if isinstance(paths, dict) else {}


def _train_stage(
    train_fn: TrainFn, env: MARLEnv, config: BaseAlgorithmConfig, seed: int, policy: Any
) -> tuple[Any, dict, str | None]:
    """Run ``train_fn`` within the budget of ``config``.

    Returns ``(policy, paths, exhausted)``: what ``train_fn`` returned and ``None``
    or, if it had to be stopped, what it held and the budget that ran out.
    """
    reserve = min(RETURN_RESERVE, 0.2 * config.max_time)
    train_config = replace(config, max_time=config.max_time - reserve)
    env.max_steps = config.max_steps

    thread_id, finished, lock = (
        threading.get_ident(),
        threading.Event(),
        threading.Lock(),
    )

    def release() -> None:
        with lock:
            finished.set()
            _set_async_error(thread_id, None)

    result, traceback, exhausted = None, None, "time budget"
    try:
        threading.Thread(
            target=check_stage_budget,
            args=(thread_id, finished, lock, config.max_time),
            daemon=True,
        ).start()
        try:
            result = train_fn(env, train_config, seed, policy)
        except BudgetExceededError as stop:
            traceback = stop.__traceback__.tb_next  # the frame of train_fn
            exhausted = str(stop) or exhausted
        finally:
            release()
    except BudgetExceededError:  # time ran out while leaving train_fn
        release()

    if result is not None:
        return *result, None
    if traceback is not None:
        policy, paths = _held_result(traceback.tb_frame)
        return policy, paths, exhausted
    return policy, {}, exhausted


def carry_policy(policy: Any, max_bytes: int = MAX_POLICY_BYTES) -> tuple[Any, int]:
    """Pickle and unpickle ``policy``, as between two graded stages.

    Returns the restored copy and its pickled size. Only what the policy object
    holds survives; environments cannot be pickled, so a policy that references
    one fails here.
    """
    try:
        blob = pickle.dumps(policy)
    except Exception as error:
        raise TypeError(
            "The policy returned by train() must be picklable and must not hold "
            f"a reference to the environment: {error}"
        ) from error
    if len(blob) > max_bytes:
        raise ValueError(
            f"The pickled policy is {len(blob) / 1e6:.1f} MB; "
            f"the limit is {max_bytes / 1e6:.0f} MB."
        )
    return pickle.loads(blob), len(blob)


def run_curriculum(
    train_fn: TrainFn,
    config: BaseAlgorithmConfig,
    train_config: dict,
    val_config: dict,
    seed: int = 0,
    houses: Sequence[str] | None = None,
    max_policy_bytes: int = MAX_POLICY_BYTES,
    eval_seed: int = 1234,
    verbose: bool = True,
) -> CurriculumResult:
    """Train one policy over a sequence of households, one household per stage.

    Parameters
    ----------
    train_fn : TrainFn
        ``train(env, config, seed, policy)`` returning ``(policy, paths)``.
    config : BaseAlgorithmConfig
        Hyperparameters; ``max_steps`` and ``max_time`` are per stage. Each stage
        receives a copy with ``stage`` set to its index.
    train_config, val_config : dict
        Environment configs for training and evaluation (see ``split_validation``).
    seed : int, default=0
        Seed of the first stage; stage ``k`` uses ``seed + STAGE_SEED_STRIDE * k``.
    houses : Sequence[str] | None, default=None
        Households to train on, in order. Defaults to the households of
        ``train_config``. Households of ``val_config`` that are not listed are
        evaluated without being trained on.
    max_policy_bytes : int, default=MAX_POLICY_BYTES
        Limit of the pickled policy carried between stages.
    eval_seed : int, default=1234
        Seed of the evaluation episodes.
    verbose : bool, default=True
        Print one line per stage.

    Notes
    -----
    A ``train_fn`` still running after ``config.max_steps`` steps or
    ``config.max_time`` seconds is stopped and the curriculum goes on with the policy
    it holds: the variable on its ``return`` line or, if not set yet, its ``policy``
    argument. If there is none, the stage has NaN returns and the next one receives
    ``policy=None``.

    PyTorch runs with ``NUM_THREADS`` threads during the curriculum, as in grading,
    so stage times match the graded ones.
    """
    houses = list(houses) if houses is not None else list(train_config["prosumers"])
    val_env = MARLEnv(val_config)
    eval_houses = list(val_env.agent_ids)
    if missing := sorted(set(houses) - set(eval_houses)):
        raise ValueError(f"Stage households missing from val_config: {missing}")

    threads = torch.get_num_threads()
    torch.set_num_threads(NUM_THREADS)
    try:
        policy, rows, reports = _run_stages(
            train_fn,
            config,
            train_config,
            val_env,
            houses,
            seed,
            max_policy_bytes,
            eval_seed,
            verbose,
        )
    finally:
        torch.set_num_threads(threads)

    return CurriculumResult(
        policy=policy,
        stage_houses=houses,
        eval_houses=eval_houses,
        returns=np.stack(rows),
        stages=reports,
    )


def _run_stages(
    train_fn: TrainFn,
    config: BaseAlgorithmConfig,
    train_config: dict,
    val_env: MARLEnv,
    houses: list[str],
    seed: int,
    max_policy_bytes: int,
    eval_seed: int,
    verbose: bool,
) -> tuple[Any, list[NDArray], list[StageReport]]:
    """Train and evaluate stage by stage; see ``run_curriculum``."""
    policy, rows, reports = None, [], []
    for k, house in enumerate(houses):
        env = make_stage_env(train_config, house)
        stage_config = replace(config, stage=k)
        start = perf_counter()
        policy, paths, exhausted = _train_stage(
            train_fn, env, stage_config, seed + STAGE_SEED_STRIDE * k, policy
        )
        seconds = perf_counter() - start
        if exhausted and verbose:
            held = "no policy yet" if policy is None else "its current policy"
            print(
                f"Stage {k + 1}/{len(houses)} ({house}): {exhausted} consumed, "
                f"training stopped; continuing with {held}."
            )

        if exhausted and policy is None:
            policy_bytes = 0
            rows.append(np.full(val_env.num_agents, np.nan, dtype=np.float32))
        else:
            policy, policy_bytes = carry_policy(policy, max_policy_bytes)
            rows.append(evaluate_households(val_env, policy, eval_seed).mean(axis=0))
        reports.append(StageReport(house, env.step_count, seconds, policy_bytes, paths))
        if verbose:
            print(
                f"Stage {k + 1}/{len(houses)} ({house}): {env.step_count} steps, "
                f"{seconds:.1f} s, policy {policy_bytes / 1e6:.2f} MB, "
                f"mean validation return {rows[-1].mean():.1f}"
            )
    return policy, rows, reports
