#!/usr/bin/env bash

set -xeuo pipefail
# Detached docker exec does not inherit the interactive CANN environment.
# Pin this launch to the installed toolkit used by torch_npu in this container.
CANN_DIR=/usr/local/Ascend
source $CANN_DIR/ascend-toolkit/set_env.sh
set +u
source $CANN_DIR/nnal/atb/set_env.sh --cxx_abi=1
set -u

CUSTOM_TRANSFORMER_OP_API_LIB="${ASCEND_HOME_PATH}/python/site-packages/cann_ops_transformer"
if [[ ! -d "${CUSTOM_TRANSFORMER_OP_API_LIB}" ]]; then
    echo "ERROR: cann_ops_transformer custom operator library was not found at ${CUSTOM_TRANSFORMER_OP_API_LIB}." >&2
    exit 1
fi
export LD_LIBRARY_PATH="${CUSTOM_TRANSFORMER_OP_API_LIB}:${LD_LIBRARY_PATH:-}"

########################### user-adjustable ###########################
# DEVICE is auto-detected by probing torch_npu; override only for special cases.
# if [[ -z "${DEVICE:-}" ]]; then
#     if python3 -c 'import torch_npu' >/dev/null 2>&1; then
#         DEVICE=npu
#     else
#         DEVICE=gpu
#     fi
# fi
DEVICE=npu
# if ! getent passwd "$(id -u)" >/dev/null 2>&1; then
#     echo "ma-user:x:$(id -u):$(id -g)::/tmp:/bin/bash" >> /etc/passwd 2>/dev/null || true
# fi
# export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor_${USER}"
# export TRITON_CACHE_DIR="/tmp/triton_cache_${USER}"
# python3 -c "import torch_npu; print(torch_npu.npu.is_available())"
INFER_BACKEND=${INFER_BACKEND:-vllm}
PROJECT_NAME=${PROJECT_NAME:-GRPO-DeepSeekV4}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-GRPO-DeepSeekV4-Flash}
NDEVICES_PER_NODE=${NDEVICES_PER_NODE:-}
NNODES=${NNODES:-4}

# Keep only the first NUM_HIDDEN_LAYERS blocks of the real weights for a smoke run.
NUM_HIDDEN_LAYERS=${NUM_HIDDEN_LAYERS:-4}


RAY_DATA_HOME="/efs_rl/z00886395"
# MODEL_PATH="/efs_rl/l50062496/ex/DeepSeek-V4-Flash"
MODEL_PATH="/data/sfs/bucket-devai/z00886395/models/DeepSeek-V4-Flash-BF16"
CKPTS_DIR=${CKPTS_DIR:-"${RAY_DATA_HOME}/ckpts/${PROJECT_NAME}/${EXPERIMENT_NAME}"}
TRAIN_FILE="/efs_rl/z00886395_2/datasets/dapo-math-17k.parquet"
TEST_FILE="/efs_rl/z00886395/datasets/aime-2024.parquet"

# export VLLM_VERSION=0.23.0
export HYDRA_FULL_ERROR=1
export TRANSFORMERS_VERBOSITY=error

# export DSV4_DSA_SHAPE_DEBUG=1
# export VERL_DSV4_MOE_DEBUG=1
export ASCEND_GLOBAL_LOG_LEVEL=2
export FSDP_TURBO_VALIDATE_SPARSE_FLASH_MLA=${FSDP_TURBO_VALIDATE_SPARSE_FLASH_MLA:-1}
export FSDP_TURBO_CMP_MASK_MODE_WITHOUT_KV=${FSDP_TURBO_CMP_MASK_MODE_WITHOUT_KV:-3}
export LD_PRELOAD="/efs_rl/z00886395_2/jemalloc/jemalloc-5.3.0/lib/libjemalloc.so.2"

FSDP_TURBO_REPO=${FSDP_TURBO_REPO:-}
VERL_DIR=${VERL_DIR:-}
export FSDP_TURBO_REPO VERL_DIR

if [[ ! -f "${VERL_DIR}/verl/trainer/runtime_env.yaml" ]]; then
    echo "ERROR: VERL workspace was not found under ${VERL_DIR}." >&2
    exit 1
fi
WORKING_DIR=${WORKING_DIR:-"${VERL_DIR}"}
RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/verl/trainer/runtime_env.yaml"}
export PYTHONPATH="${FSDP_TURBO_REPO}:${VERL_DIR}:${PYTHONPATH:-}"
DSV4_ROTARY_PATCH_APPLIED=0

########################### end user-adjustable ###########################

########################### derived defaults ###########################
n_devices_per_node=${NDEVICES_PER_NODE:-8}
fsdp_size=${FSDP_SIZE:-8}
ep_dispatcher=eager

max_prompt_length=$((1024 * 2))
max_response_length=$((1024 * 20))
max_model_len=$((max_prompt_length + max_response_length))
max_num_batched_tokens=4096
GEN_TP=${GEN_TP:-4}
GEN_DP=${GEN_DP:-8}
GEN_EP=${GEN_EP:-32}
SP_SIZE=${SP_SIZE:-1}
KV_CP_SIZE=${KV_CP_SIZE:-4}
EP_SIZE=${EP_SIZE:-64}
TP_SIZE=${TP_SIZE:-1}
FSDP_SIZE=${FSDP_SIZE:-}

case "${DEVICE}" in
    gpu)
        ;;
    npu)
        # Respect the outer launcher's per-node socket allocation. Defaults
        # keep this entry runnable by itself.
        export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-1500}
        export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-52000-59999}
        export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-61000-65000}
        export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
        n_devices_per_node=16
        fsdp_size=64
        ep_dispatcher=all2all
        ;;
    *)
        echo "Unsupported DEVICE=${DEVICE}. Expected 'gpu' or 'npu'." >&2
        exit 1
        ;;
esac

########################### shared turbo config values ###########################
ACTOR_TURBO="actor_rollout_ref.actor.fsdp_config.turbo_config"
REF_TURBO="actor_rollout_ref.ref.fsdp_config.turbo_config"

# DeepSeekV4 is a pure-text model: no model.visual.* blocks.
FSDP_APPLY_MODULES='{model.embed_tokens:{},'\
'model.layers.\{*\}:{},'\
'lm_head:{}}'

HOOK_MODULES="['model.layers.{*}']"
EXPERT_APPLY_MODULES="['model.layers.{*}.mlp.experts']"
RECOMPUTE_PLAN="['model.layers.{*}']"

MODULE_PATCHES="[]"
ULYSSES_FUNCTION_PATCHES="[]"

########################### parameter arrays ###########################

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False

    algorithm.rollout_correction.rollout_is=token
    algorithm.rollout_correction.rollout_is_threshold=2.0
    algorithm.rollout_correction.rollout_is_batch_normalize=False
    algorithm.rollout_correction.rollout_rs=token_k1
    'algorithm.rollout_correction.rollout_rs_threshold="0.5_2.0"'
    algorithm.rollout_correction.bypass_mode=False

    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.train_batch_size=128
    data.max_prompt_length=${max_prompt_length}
    data.max_response_length=${max_response_length}
    data.filter_overlong_prompts=False
    data.filter_overlong_prompts_workers=0
    data.truncation='left'
    data.shuffle=True
    # ++data.apply_chat_template_kwargs.enable_thinking=True
)

MODEL=(
    actor_rollout_ref.model.path=${MODEL_PATH}
    actor_rollout_ref.model.trust_remote_code=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=False
    # Load the real DeepSeek-V4-Flash weights but keep only the first
    # NUM_HIDDEN_LAYERS transformer blocks (smoke-run down-size).
    # +actor_rollout_ref.model.ignore_mismatched_sizes=True
    +actor_rollout_ref.model.override_config.attn_implementation=eager
    +actor_rollout_ref.model.override_config.use_sparse_flash_attn=True
    +actor_rollout_ref.model.override_config._experts_implementation=eager
    # +actor_rollout_ref.model.override_config.num_hidden_layers=${NUM_HIDDEN_LAYERS}
    # +actor_rollout_ref.model.override_config.num_hash_layers=3
    # +actor_rollout_ref.model.override_config.n_routed_experts=256
    # actor_rollout_ref.model.external_lib=examples.deepseekv4.register_dcp_loader
    actor_rollout_ref.model.use_fused_kernels=True
    +actor_rollout_ref.model.override_config.use_fused_lightning_indexer=True
    "+actor_rollout_ref.model.override_config.sfa_op_backends='{\"mhc_pre_sinkhorn\":\"ascendc\",\"mhc_post\":\"ascendc\",\"clipped_swiglu\":\"ascendc\",\"rope\":\"ascendc\",\"rms_norm\":\"ascendc\"}'"
)

ACTOR=(
    "++${ACTOR_TURBO}.ops.mhc_pre_sinkhorn=ascendc"
    "++${ACTOR_TURBO}.ops.mhc_post=ascendc"
    "++${ACTOR_TURBO}.ops.clipped_swiglu=ascendc"
    "++${ACTOR_TURBO}.ops.rope=ascendc"
    "++${ACTOR_TURBO}.ops.rms_norm=ascendc"
    "++${ACTOR_TURBO}.ops.lightning_indexer_v2=ascendc"
    "++${ACTOR_TURBO}.ops.sparse_flash_mla=ascendc"
    "++${ACTOR_TURBO}.ops.inplace_rope=eager"
    "++${ACTOR_TURBO}.ops.partial_rope=eager"
    "++${ACTOR_TURBO}.ops.einsum=eager"
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.optim.optimizer_impl=fsdp_turbo.memory.swap_optimizer
    actor_rollout_ref.actor.optim.optimizer=AdamWSwap
    'actor_rollout_ref.actor.optim.override_optimizer_config={resident_states_ratio:0.0,param_prefetch:False,chunk_numel:4194304,mem_fraction_static:0.8}'
    actor_rollout_ref.actor.ppo_mini_batch_size=128
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.kl_loss_coef=0.01
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384
    actor_rollout_ref.actor.fsdp_config.model_dtype=fp32
    actor_rollout_ref.actor.strategy=fsdp_turbo
    +actor_rollout_ref.actor.fsdp_config.router_replay.mode=R3
    '+actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.router_replay_plan.apply_modules=["model.layers.{*}.mlp"]'
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.router_replay_plan.num_experts=256
    +actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.router_replay_plan.routes_pre_sharded=True
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=fp32"
    "${ACTOR_TURBO}.distributed.fsdp_plan.param_dtype=bf16"
    "${ACTOR_TURBO}.distributed.fully_shard_parallel_size=${fsdp_size}"
    "${ACTOR_TURBO}.distributed.expert_parallel_size=${EP_SIZE}"
    "${ACTOR_TURBO}.distributed.tensor_parallel_size=${TP_SIZE}"
    "+${ACTOR_TURBO}.model.use_sparse_flash_attn=True"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.apply_modules=${FSDP_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.hook_modules=${HOOK_MODULES}"
    "+${ACTOR_TURBO}.distributed.ep_plan.apply_modules=${EXPERT_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.ep_plan.dispatcher=${ep_dispatcher}"
    "+${ACTOR_TURBO}.distributed.ep_plan.use_fused_ops=True"
    "+${ACTOR_TURBO}.distributed.ep_plan.use_swiglu=True"
    "+${ACTOR_TURBO}.distributed.ep_plan.reuse_dispatch_splits=True"
    # "+${ACTOR_TURBO}.model.skip_weight_load=True"
    # "+${ACTOR_TURBO}.distributed.ep_plan.fixed_router=True"
    "+${ACTOR_TURBO}.memory.recompute=True"
    "++${ACTOR_TURBO}.distributed.cp_plan.kv_allgather_native=True"

    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=1"
    "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=1"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.prefetch_wait_a2a=True"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.backward_prefetch_on_moe_input=True"
    "+${ACTOR_TURBO}.distributed.ep_plan.enable_efsdp_prefetch=True"

    # FSDPTurbo CP
    "${ACTOR_TURBO}.distributed.ulysses_parallel_size=${SP_SIZE}"
    "++${ACTOR_TURBO}.distributed.kv_allgather_parallel_size=${KV_CP_SIZE}"
    "+${ACTOR_TURBO}.distributed.cp_plan.ulysses_function_patches=${ULYSSES_FUNCTION_PATCHES}"

    "${ACTOR_TURBO}.distributed.expert_fully_shard_parallel_size=1"
    "+${ACTOR_TURBO}.memory.recompute_plan=${RECOMPUTE_PLAN}"
    "+${ACTOR_TURBO}.module_patches=${MODULE_PATCHES}"
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=False
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.offload_policy=True
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    # ++actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.pin_memory=False
)

# REF=(
#     actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
#     actor_rollout_ref.ref.strategy=fsdp_turbo
#     actor_rollout_ref.ref.fsdp_config.model_dtype=fp32
#     actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
#     actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=12288

#     "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_forward_prefetch=0"
#     "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.num_to_backward_prefetch=0"
#     "actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=fp32"
#     "${REF_TURBO}.distributed.fsdp_plan.param_dtype=bf16"
#     "${REF_TURBO}.distributed.fully_shard_parallel_size=${fsdp_size}"
#     "${REF_TURBO}.distributed.expert_parallel_size=${EP_SIZE}"
#     "${REF_TURBO}.distributed.tensor_parallel_size=${TP_SIZE}"
#     "+${REF_TURBO}.model.use_sparse_flash_attn=True"
#     "+${REF_TURBO}.distributed.fsdp_plan.apply_modules=${FSDP_APPLY_MODULES}"
#     "+${REF_TURBO}.distributed.fsdp_plan.hook_modules=${HOOK_MODULES}"
#     "+${REF_TURBO}.distributed.ep_plan.apply_modules=${EXPERT_APPLY_MODULES}"
#     "+${REF_TURBO}.distributed.ep_plan.dispatcher=${ep_dispatcher}"
#     # "+${REF_TURBO}.model.skip_weight_load=True"
#     # "+${REF_TURBO}.distributed.ep_plan.fixed_router=True"
#     "+${REF_TURBO}.memory.recompute=False"
#     "${REF_TURBO}.distributed.expert_fully_shard_parallel_size=1"
#     "++${REF_TURBO}.distributed.cp_plan.kv_allgather_native=True"

#     # FSDPTurbo CP
#     "${REF_TURBO}.distributed.ulysses_parallel_size=${SP_SIZE}"
#     "++${REF_TURBO}.distributed.kv_allgather_parallel_size=${KV_CP_SIZE}"
#     "+${REF_TURBO}.distributed.cp_plan.ulysses_function_patches=${ULYSSES_FUNCTION_PATCHES}"

#     "+${REF_TURBO}.module_patches=${MODULE_PATCHES}"
#     actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True
#     actor_rollout_ref.ref.entropy_from_logits_with_chunking=True
#     actor_rollout_ref.ref.use_torch_compile=False
#     actor_rollout_ref.ref.fsdp_config.use_torch_compile=False
#     actor_rollout_ref.ref.fsdp_config.offload_policy=False
#     actor_rollout_ref.ref.fsdp_config.param_offload=True
#     # ++actor_rollout_ref.ref.fsdp_config.turbo_config.distributed.fsdp_plan.pin_memory=False
# )

ROLLOUT=(
    actor_rollout_ref.rollout.name=${INFER_BACKEND}
    actor_rollout_ref.rollout.ignore_eos=False
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP}
    actor_rollout_ref.rollout.data_parallel_size=${GEN_DP}
    actor_rollout_ref.rollout.expert_parallel_size=${GEN_EP}
    actor_rollout_ref.rollout.gpu_memory_utilization=0.70
    actor_rollout_ref.rollout.n=8
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=12288
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.max_num_batched_tokens=${max_num_batched_tokens}
    # Bound KV cache planning to the configured prompt + response budget.
    actor_rollout_ref.rollout.max_model_len=${max_model_len}
    actor_rollout_ref.rollout.enable_prefix_caching=True
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode="FULL_DECODE_ONLY"
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.enable_rollout_routing_replay=True
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes="[4,8,12,16,24,32,48,56,64]"

    # Match the four-layer actor override when constructing the rollout model.
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.hf_overrides.num_hidden_layers=${NUM_HIDDEN_LAYERS}
    +actor_rollout_ref.rollout.engine_kwargs.vllm.max_num_seqs=128
    # async scheduling + TP>1 + sampling causes intermittent corrupted decode logits
    # (train/infer logprob divergence); keep it off for DSV4 rollout.
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=False
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes=2147483648
    actor_rollout_ref.rollout.load_format="safetensors"
    +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.weight_nz_mode=0
    ++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_V2_MODEL_RUNNER=\"1\"
    # actor_rollout_ref.rollout.disable_log_stats=False
    # ++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_LOGGING_LEVEL=INFO
    # skip.rollout_tq.enable=True
    # skip.rollout_tq.dump_dir=/efs_rl/z00886395/rollout_cache/full
    # 'skip.rollout_tq.steps=[1,2,3,4,5,6,7,8,9,10]'
    # skip.rollout_tq.action=cache
)

TRAINER=(
    trainer.critic_warmup=0
    trainer.logger=['console']
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.n_gpus_per_node=${n_devices_per_node}
    trainer.nnodes=${NNODES}
    trainer.balance_batch=False
    trainer.resume_from_path=checkpoints/
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
    trainer.total_epochs=500
    trainer.total_training_steps=500
    trainer.use_v1=True
    trainer.v1.trainer_mode=colocate_async
    # trainer.v1.sampler.max_off_policy_threshold=2
    # trainer.v1.sampler.max_off_policy_strategy=wait
    # trainer.rollout_data_dir=/efs_rl/z00886395/rollout_cache/full/rollout_responses
    # 推理侧dump开关
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config={dump_config_path:"${MSPROBE_INFER_CONFIG}"}
    # actor_rollout_ref.actor.profiler.enable=True
    # actor_rollout_ref.actor.profiler.tool=precision_debugger
    # global_profiler.tool=precision_debugger
    # global_profiler.save_path=${LOG_DIR}/msprobe_train
    # global_profiler.global_tool_config.precision_debugger.config_path=/efs_rl/z00886395/codes/verl/msprobe_tensor_l0.json
    # global_profiler.global_tool_config.precision_debugger.stages=[actor_update]
    # global_profiler.global_tool_config.precision_debugger.strict=True
    # actor_rollout_ref.actor.profiler.save_path=${LOG_DIR}/msprobe_train
    # actor_rollout_ref.actor.profiler.tool_config.precision_debugger.config_path=/efs_rl/z00886395/codes/verl/msprobe_tensor_l0.json
    # actor_rollout_ref.actor.profiler.tool_config.precision_debugger.stages=[actor_update]
)

start_time=$(date -u -d '+8 hours' +'%Y%m%d_%H%M%S')
PROF=(
    # global_profiler.tool=torch_memory
    # global_profiler.steps="[1,2]"
    # global_profiler.save_path=/efs_rl/z00886395/profiling/${start_time}_memory
    # actor_rollout_ref.actor.profiler.enable=True
    # actor_rollout_ref.actor.profiler.all_ranks=False
    # actor_rollout_ref.actor.profiler.ranks="[0]"
    # #actor_rollout_ref.actor.profiler.tool_config.npu.discrete=True
    # #actor_rollout_ref.actor.profiler.tool_config.npu.contents=['npu','cpu']
    # #actor_rollout_ref.actor.profiler.tool_config.npu.level=level1
    # #actor_rollout_ref.actor.profiler.tool_config.npu.analysis=False
    # global_profiler.global_tool_config.torch_memory.trace_alloc_max_entries=100000
    # global_profiler.global_tool_config.torch_memory.stack_depth=32

    global_profiler.tool=npu
    global_profiler.steps="[5]"
    global_profiler.save_path=/efs_rl/z00886395/profiling/${start_time}_profiling
    actor_rollout_ref.actor.profiler.enable=True
    actor_rollout_ref.actor.profiler.all_ranks=False
    actor_rollout_ref.actor.profiler.ranks="[0]"
    actor_rollout_ref.actor.profiler.tool_config.npu.discrete=True
    actor_rollout_ref.actor.profiler.tool_config.npu.contents=['npu','cpu','memory','module','stack']
    actor_rollout_ref.actor.profiler.tool_config.npu.level=level1
    actor_rollout_ref.actor.profiler.tool_config.npu.analysis=True
)

case "${DEVICE}" in
    gpu)
        ;;
    npu)
        ROLLOUT+=(
            +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
        )
        ;;
    *)
        echo "Unsupported DEVICE=${DEVICE}. Expected 'gpu' or 'npu'." >&2
        exit 1
        ;;
esac


########################### launch ###########################
# DeepSeek V4 training must not use torch grouped_mm on Ascend.  That path
# currently causes ACL vector-core/invalid-GM-address failures during FSDP
# recompute.  Fail early if this safety override is accidentally removed.

set +e
PYTHONUNBUFFERED=1 python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${REF[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    # "${PROF[@]}" \
    "$@"
train_status=$?
set -e

exit "${train_status}"
