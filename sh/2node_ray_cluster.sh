pkill -9 python
ray stop --force

# CANN env
CANN_DIR=/usr/local/Ascend
source $CANN_DIR/ascend-toolkit/set_env.sh
source $CANN_DIR/nnal/atb/set_env.sh
export TRANSFORMERS_VERBOSITY=error
export VLLM_ASCEND_TASK_QUEUE_ENABLE=1

export CUDA_DEVICE_MAX_CONNECTIONS=1
export VLLM_USE_V1=1
export VERL_SKIP_VLLM_QUANT_PATCHES=1
export VLLM_VERSION=0.30.0
export PYTORCH_NPU_ALLOC_CONF="max_split_size_mb:512"

export HF_DEACTIVATE_ASYNC_LOAD=1
export RAY_memory_usage_threshold=0.98
export MALLOC_CONF=${MALLOC_CONF:-dirty_decay_ms:0,muzzy_decay_ms:0,background_thread:true}

export HYDRA_FULL_ERROR=1
export ASCEND_GLOBAL_LOG_LEVEL=2
export FSDP_TURBO_VALIDATE_SPARSE_FLASH_MLA=${FSDP_TURBO_VALIDATE_SPARSE_FLASH_MLA:-1}
export VERL_ACTOR_MEMORY_CAPTURE=${VERL_ACTOR_MEMORY_CAPTURE:-1}
export VERL_VLLM_SLEEP_LEVEL=${VERL_VLLM_SLEEP_LEVEL:-2}
export PYTHONPATH="${PYTHONPATH:-}"

export PYTHONPATH=/mnt/share/y00943488/turbo-v4-a5/env/vllm-ascend:${PYTHONPATH}
export PYTHONPATH=/mnt/share/y00943488/turbo-v4-a5/env/verl:${PYTHONPATH}
export PYTHONPATH=/mnt/share/y00943488/turbo-v4-a5/env/FSDPTurbo:${PYTHONPATH}

export VERL_DIST_TIMEOUT_SECONDS=7200
export HCCL_CONNECT_TIMEOUT=1500
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1


# 修改为当前需要跑的用例路径
DEFAULT_SH=/mnt/share/y00943488/turbo-v4-a5/env/verl/sh/2node_full_fused.sh
echo "Use $DEFAULT_SH"

ulimit -n 32768

NNODES=2
NPUS_PER_NODE=8
# 修改为对应主节点IP
MASTER_ADDR="172.27.11.107"
export RAY_ADDRESS=${RAY_ADDRESS:-$MASTER_ADDR:6766}
# 修改为当前节点的通信网卡
SOCKET_IFNAME="data0.172"
export HCCL_SOCKET_IFNAME="data0.172"
export GLOO_SOCKET_IFNAME="data0.172"
# 获取当前IP
CURRENT_IP=$(ifconfig $SOCKET_IFNAME | grep -Eo 'inet (addr:)?([0-9]{1,3}\.){3}[0-9]{1,3}' | awk '{print $NF}')
if [ "$MASTER_ADDR" = "$CURRENT_IP" ]; then
# 主节点启动
ray start --head --port 6766 --dashboard-host=$MASTER_ADDR --node-ip-address=$CURRENT_IP --dashboard-port=8260 --resources='{"NPU": '$NPUS_PER_NODE'}'

while true; do
    ray_status_output=$(ray status)
    npu_count=$(echo "$ray_status_output" | grep -oP '(?<=/)\d+\.\d+(?=\s*NPU)' | head -n 1)
    npu_count_int=$(echo "$npu_count" | awk '{print int($1)}')
    device_count=$((npu_count_int / $NPUS_PER_NODE))

    # 判断device_count 是否与 NNODES 相等
    if [ "$device_count" -eq "$NNODES" ]; then
        echo "Ray cluster is ready with $device_count devices (from $npu_count NPU resources), starting Python script."
        ray status
        LOG_ROOT=/mnt/share/y00943488/turbo-v4-a5/log
        mkdir -p "$LOG_ROOT" || exit 1
        LOG_DIR=$(mktemp -d "$LOG_ROOT/$(date +%Y%m%d_%H%M%S)-XXXXXX") || exit 1
        export LOG_DIR
        cp -- "$0" "$DEFAULT_SH" "$LOG_DIR/" || exit 1
        bash "$DEFAULT_SH" 2>&1 | tee "$LOG_DIR/train.log"
        train_status=${PIPESTATUS[0]}
        if [ "$train_status" -ne 0 ]; then exit "$train_status"; fi
        break
    else
        echo "Waiting for Ray to allocate $NNODES devices. Current device count: $device_count"
        sleep 5
    fi
done
else
# 子节点尝试往主节点注册 ray 直到成功
while true; do
    # 尝试连接 ray 集群
    ray start --address="$MASTER_ADDR:6766" --resources='{"NPU": '$NPUS_PER_NODE'}' --node-ip-address=$CURRENT_IP

    # 检查连接是否成功
    ray status
    if [ $? -eq 0 ]; then
        echo "Successfully connected to the Ray cluster!"
        break
    else
        echo "Failed to connect to the Ray cluster. Retrying in 5 seconds..."
        sleep 5
    fi
done
fi

sleep 600