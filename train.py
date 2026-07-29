import asyncio
import logging
import os

from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH, GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS

from miles.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from miles.utils import object_store
from miles.utils.arguments import parse_args
from miles.utils.async_utils import eager_create_task
from miles.utils.audit_utils.process_identity import MainProcessIdentity
from miles.utils.data import remove_rollout_data_refs
from miles.utils.debug_utils.periodic_py_spy import maybe_start_periodic_pyspy_dump
from miles.utils.ft_utils.control_server.server import start_control_server
from miles.utils.ft_utils.mini_ft_controller import maybe_start_mini_ft_controller
from miles.utils.logging_utils import configure_logger
from miles.utils.misc import should_run_periodic_action
from miles.utils.tracking_utils.tracking import finish_tracking, init_tracking

logger = logging.getLogger(__name__)


async def train(args):
    configure_logger(args, source=MainProcessIdentity())
    maybe_start_periodic_pyspy_dump()
    # allocate the GPUs
    pgs = create_placement_groups(args)
    object_store.init_instance(args, contribute_segment=False)
    init_tracking(args)

    # create the rollout manager, with sglang engines inside.
    # need to initialize rollout manager first to calculate num_rollout
    rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])

    # create the actor and critic models
    actor_model, critic_model = await create_training_models(args, pgs, rollout_manager)

    if args.control_server_port:
        start_control_server(
            actor_model=actor_model,
            rollout_manager=rollout_manager,
            port=args.control_server_port,
            ft_components=args.ft_components,
        )

    maybe_start_mini_ft_controller(args)

    if args.offload_rollout:
        await rollout_manager.onload_weights.remote()

    # always update weight first so that sglang has the loaded weights from training.
    await actor_model.update_weights()

    if args.check_weight_update_equal:
        await rollout_manager.check_weights.remote(
            action="compare",
            allow_quant_error=args.check_weight_update_allow_quant_error,
            selector=args.check_weight_update_selector,
            skip_list=args.check_weight_update_skip_list,
        )

    if args.offload_rollout:
        await rollout_manager.onload_kv.remote()

    # special case for eval-only
    if args.num_rollout == 0 and args.eval_interval is not None:
        await rollout_manager.eval.remote(rollout_id=0)

    async def offload_train():
        if getattr(args, "colocate_critic", False):
            # Colocate-critic: each model auto-sleeps inside train(), so there is
            # no explicit offload to do here.
            return
        if args.offload_train:
            if args.use_critic:
                await critic_model.offload()
                if rollout_id >= args.num_critic_only_steps:
                    await actor_model.offload()
            else:
                await actor_model.offload()
        else:
            await actor_model.clear_memory()

    async def save(rollout_id, force_sync=False):
        force_sync = force_sync or rollout_id == args.num_rollout - 1
        if (not args.use_critic) or (rollout_id >= args.num_critic_only_steps):
            await actor_model.save_model(rollout_id, force_sync=force_sync)
        if args.use_critic:
            await critic_model.save_model(rollout_id, force_sync=force_sync)
        await rollout_manager.save.remote(rollout_id)

    # train loop.
    # note that for async training, one can change the position of the sync operation(ray.get).
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        if args.eval_interval is not None and rollout_id == args.start_rollout_id and not args.skip_eval_before_train:
            await rollout_manager.eval.remote(rollout_id)

        rollout_data_ref = await rollout_manager.generate.remote(rollout_id)

        if args.offload_rollout:
            offload_tags = [GPU_MEMORY_TYPE_CUDA_GRAPH]
            if "kv_cache" in args.offload_rollout_level:
                offload_tags.append(GPU_MEMORY_TYPE_KV_CACHE)
            if "weight" in args.offload_rollout_level:
                offload_tags.append(GPU_MEMORY_TYPE_WEIGHTS)
            await rollout_manager.offload.remote(tags=offload_tags)

        if args.use_critic:
            if getattr(args, "colocate_critic", False):
                # Colocate-critic: submit the critic first (returns Ray ObjectRefs),
                # then submit the actor with those refs as external_data. Ray
                # auto-resolves the dependency: the actor won't wake_up until the
                # critic has finished and slept, preventing both models from being
                # resident on the shared GPUs at once (which would OOM).
                value_refs = critic_model.submit_train(rollout_id, rollout_data_ref)
                if rollout_id >= args.num_critic_only_steps:
                    actor_refs = actor_model.submit_train(
                        rollout_id, rollout_data_ref, external_data=value_refs
                    )
                    await asyncio.gather(*actor_refs)
                else:
                    await asyncio.gather(*value_refs)
            else:
                critic_task = await eager_create_task(critic_model.train(rollout_id, rollout_data_ref))
                if rollout_id >= args.num_critic_only_steps:
                    await actor_model.train(rollout_id, rollout_data_ref)
                await critic_task
        else:
            await actor_model.train(rollout_id, rollout_data_ref)
        remove_rollout_data_refs(args, rollout_data_ref)

        external_save = args.save_trigger_sentinel is not None and os.path.exists(args.save_trigger_sentinel)
        if external_save or should_run_periodic_action(
            rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout
        ):
            await save(rollout_id, force_sync=external_save)
            if external_save:
                os.remove(args.save_trigger_sentinel)

        await offload_train()

        # Colocate-critic critic-only warmup: the actor is not trained, so its
        # weights (and thus the rollout-engine weights) are unchanged — skip the
        # expensive weight sync and eval. This gate is scoped to colocate_critic
        # so the separated-critic path keeps its original behavior exactly.
        colocate_critic_only = getattr(args, "colocate_critic", False) and rollout_id < args.num_critic_only_steps

        if not colocate_critic_only:
            if args.offload_rollout:
                await rollout_manager.onload_weights.remote()
            await actor_model.update_weights(rollout_id=rollout_id)
            if args.offload_rollout:
                await rollout_manager.onload_kv.remote()
        elif args.offload_rollout and args.colocate:
            # Sync-colocate critic-only: engines were offloaded for critic training,
            # so they must be onloaded with a proper weight sync before the next
            # generate() — a bare onload without update_weights corrupts CUDA graphs.
            await rollout_manager.onload_weights.remote()
            await actor_model.update_weights(rollout_id=rollout_id)
            await rollout_manager.onload_kv.remote()

        if not colocate_critic_only:
            if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
                await rollout_manager.eval.remote(rollout_id)

        if (
            args.debug_exit_after_rollout is not None
            and (rollout_id - args.start_rollout_id + 1) >= args.debug_exit_after_rollout
        ):
            logger.info(
                "debug_exit_after_rollout=%d reached at rollout_id=%d, exiting",
                args.debug_exit_after_rollout,
                rollout_id,
            )
            break

    await rollout_manager.dispose.remote()


if __name__ == "__main__":
    args = parse_args()
    try:
        asyncio.run(train(args))
    finally:
        finish_tracking()
