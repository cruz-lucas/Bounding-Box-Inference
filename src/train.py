"""Training script for the BBI agent in the GoRight environment.

Supports multiple models, seed-parallel training, and integrated
logging via MLflow (offline) and JSONL for HPC compatibility.
"""

import multiprocessing as mp
import traceback
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gin
import gymnasium as gym
import mlflow
import numpy as np
import structlog

from bbi.agents.agent import BoundingBoxPlanningAgent
from bbi.logging.batch import finish_batch, start_batch, trial_key
from bbi.logging.jsonl_logger import JSONLLogger
from bbi.models import ModelBase, PerfectModel
from bbi.recovery import Plan
from bbi.utils import EpisodeMetrics, TrainingConfig
from bbi.utils.mlflow_utils import setup_experiment, setup_mlflow
from bbi.utils.model_registry import load_model

logger = structlog.get_logger()


def run_episode(
    env: gym.Env,
    agent: BoundingBoxPlanningAgent,
    model: ModelBase,
    config: TrainingConfig,
    episode_seed: int,
    training: bool = True,
) -> Tuple[EpisodeMetrics, Dict]:
    """Run a single training or evaluation episode.

    Args:
        env (gym.Env): _description_
        agent (BoundingBoxPlanningAgent): _description_
        model (_type_): _description_
        config (TrainingConfig): _description_
        episode_seed (int): _description_
        training (bool, optional): _description_. Defaults to True.

    Returns:
        Tuple[EpisodeMetrics, Dict]: _description_
    """
    metrics = EpisodeMetrics()
    obs, _ = env.reset(seed=episode_seed)

    epsilon = 1.0 if training else 0.0

    for step in range(config.n_steps):
        action = agent.act(obs, epsilon)
        next_obs, reward, terminated, truncated, _ = env.step(action)

        # The status in obs is the previous status of next_obs. Observations have an offset, so
        # take the intensity from the discrete state.
        prev_status = (
            config.status_intensities[agent._round_obs(obs)[1]]
            if isinstance(model, PerfectModel)
            else None
        )

        td_error = (
            agent.update(
                obs=obs,
                action=action,
                next_obs=next_obs,
                reward=float(reward),
                model=model,
                prev_status=prev_status,
            )
            if training
            else None
        )

        metrics.update(
            action=action,
            reward=float(reward),
            discount=config.discount,
            step=step,
            td_error=td_error,
        )

        obs = next_obs
        if terminated or truncated:
            break

    return metrics, {}


@gin.configurable
def run_training(
    config: TrainingConfig, max_workers: Optional[int] = None, n_seeds: int = 1, start_seed: int = 0
) -> None:
    """Run seed-parallel training with MLflow + JSONL logging.

    Args:
        config (TrainingConfig): Base training configuration.
        max_workers (Optional[int], optional): Max parallel processes to use. Defaults to None.
        n_seeds (int, optional): Number of independent training seeds to run. Defaults to 1.
        start_seed (int, optional): Starting value for seed range. Defaults to 0.

    Raises:
        RuntimeError: If a seed failed. The other seeds complete first.
    """
    if max_workers is None:
        max_workers = mp.cpu_count()

    logger.info("starting_multiprocess_training", max_workers=max_workers, n_seeds=n_seeds)

    configs = [
        TrainingConfig(**{**config.to_dict(), "seed": seed})
        for seed in range(start_seed, start_seed + n_seeds)
    ]

    # Seeds that create the experiment at the same time can fail, so create it before they start.
    setup_experiment(config)
    batch_dir = start_batch(config, [cfg.seed for cfg in configs])
    run_batch(configs, batch_dir, max_workers)


def resume_training(plan: Plan, max_workers: Optional[int] = None) -> Optional[Path]:
    """Run the trials of a recovery plan again, with their own seeds, in a new batch.

    Hold recovery.lock on the batches of the plan from its creation to the end of this call.

    Args:
        plan (Plan): Plan from recovery.plan.
        max_workers (Optional[int], optional): Max parallel processes to use. Defaults to None.

    Returns:
        Directory of the new batch, or None when no trial needs to run.

    Raises:
        RuntimeError: If a trial failed. The other trials complete first.
    """
    if not plan.reruns:
        return None
    if max_workers is None:
        max_workers = mp.cpu_count()

    # JSON stores the shape as a list.
    config = TrainingConfig(
        **{**plan.config, "obs_shape": tuple(plan.config["obs_shape"]), "seed": 0}
    )
    configs = [TrainingConfig(**{**config.to_dict(), "seed": seed}) for _, seed, _ in plan.reruns]
    logger.info("resuming_training", max_workers=max_workers, n_seeds=len(configs))

    setup_experiment(config)
    batch_dir = start_batch(
        config, [cfg.seed for cfg in configs], resumes=plan.batches, directory=plan.directory
    )
    run_batch(configs, batch_dir, max_workers)
    return batch_dir


def run_batch(configs: List[TrainingConfig], batch_dir: Path, max_workers: int) -> None:
    """Train each configuration in a started batch, then record the status of the batch.

    Raises:
        RuntimeError: If a seed failed. The other seeds complete first.
    """
    logger.info("batch_started", batch_dir=str(batch_dir))

    failed_seeds = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        future_to_seed = {
            executor.submit(train_single_seed, cfg, batch_dir): cfg.seed for cfg in configs
        }

        for future in as_completed(future_to_seed):
            seed = future_to_seed[future]
            try:
                future.result()
                logger.info("seed_training_completed", seed=seed)
            except Exception as e:
                logger.error("seed_training_failed", seed=seed, error=str(e))
                failed_seeds.append(seed)

    finish_batch(batch_dir, "failed" if failed_seeds else "completed")
    if failed_seeds:
        raise RuntimeError(f"Training failed for seeds {sorted(failed_seeds)}")


def train_single_seed(config: TrainingConfig, batch_dir: Path) -> None:
    """Train a single seed instance of the agent, as one attempt of a trial.

    Args:
        config (TrainingConfig): _description_
        batch_dir (Path): Directory of the batch, from start_batch.
    """
    identity = {
        "batch_id": batch_dir.name,
        **trial_key(config.discount, config.variant, config.seed),
        "attempt_id": uuid.uuid4().hex,
    }
    jsonl_logger = JSONLLogger(batch_dir / "records.jsonl")

    try:
        run_id = setup_mlflow(config, identity)
        jsonl_logger.log({"record": "attempt_start", **identity, "mlflow_run_id": run_id})
        rng = np.random.default_rng(seed=config.seed)

        logger.info("training_started", seed=config.seed)
        env = gym.make(
            id=config.environment_id,
            show_status_ind=config.show_status_ind,
            show_prev_status_ind=config.show_prev_status_ind,
        )

        agent = BoundingBoxPlanningAgent(
            state_shape=config.obs_shape,
            num_actions=2,
            step_size=config.step_size,
            discount_rate=config.discount,
            epsilon=1.0,
            horizon=config.max_horizon,
            initial_value=config.initial_value,
            seed=int(rng.integers(low=0, high=int(1e10))),
            uncertainty_type=config.uncertainty_type,
            tau=config.tau,
        )

        model = load_model(
            config.model_type,
            num_prize_indicators=env.unwrapped.num_prize_indicators,
            env_length=config.obs_shape[0],
            status_intensities=config.status_intensities,
            seed=int(rng.integers(low=0, high=int(1e10))),
            show_status_ind=config.show_status_ind,
            show_prev_status_ind=config.show_prev_status_ind,
        )
        model.reset()

        for episode in range(config.n_episodes):
            train_metrics, _ = run_episode(
                env,
                agent,
                model,
                config,
                episode_seed=int(rng.integers(low=0, high=int(1e10))),
                training=True,
            )
            eval_metrics, _ = run_episode(
                env,
                agent,
                model,
                config,
                episode_seed=int(rng.integers(low=0, high=int(1e10))),
                training=False,
            )

            step = (episode + 1) * config.n_steps
            metrics = {
                **train_metrics.to_dict(prefix="train/"),
                **eval_metrics.to_dict(prefix="eval/"),
                "episode": episode + 1,
                "env_step": step,
                "seed": config.seed,
            }

            mlflow.log_metrics(metrics, step=step)
            jsonl_logger.log({"record": "episode", **identity, **metrics})

            logger.info("episode_completed", episode=episode + 1, step=step)

        logger.info("training_completed", seed=config.seed)
        mlflow.end_run()
        # Last, because this record is the only proof of a complete attempt.
        jsonl_logger.log({"record": "attempt_end", **identity, "status": "completed"})

    except BaseException as e:  # At exit, MLflow marks a run that Ctrl-C left open as finished.
        # The worker process also trains other seeds, and an open run would stop them.
        mlflow.end_run(status="FAILED")
        # Without the message, which can have a local path.
        jsonl_logger.log(
            {"record": "attempt_end", **identity, "status": "failed", "error": type(e).__name__}
        )
        logger.error(
            "training_failed", seed=config.seed, error=str(e), traceback=traceback.format_exc()
        )
        raise
