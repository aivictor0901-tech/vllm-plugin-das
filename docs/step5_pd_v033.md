# Step5 PD 分离部署（vLLM 0.33）

在各节点容器的 /workspace/step5/pd_split_new 目录下，按表执行各自的命令。容器需能访问同一版 /workspace/vllm-plugin-das、启动脚本和权重。新脚本用 PYTHONPATH 加载仓库中的 adapter_extension/src 和模型代码，依赖镜像已安装的 hcu_adapter 及 das_hcu_step5_config 扩展入口。

| 节点 | 角色 | 命令 |
| --- | --- | --- |
| a12r1n04 | P，PP 0 | bash p_new.sh 0 |
| a12r1n05 | P，PP 1 | bash p_new.sh 1 |
| a12r1n19 | D，主节点 | bash d1_new.sh |
| a12r1n20 | D，从节点 | bash d2_new.sh |

P 和 D 均使用 --language-model-only，避免新版 D 端仅将 image 限制设为 0 时仍初始化其他模态。普通请求走 PD 代理。对 P 设置 do_remote_decode 的请求必须只生成 1 个 token。两端保持 fp8_e4m3、64 token 页、NHD 和关闭前缀缓存。D 最多支持 266240 个 token，P 的上限为 131073，端到端输入还要符合 P 的限制。

## P 端启动检查

保持 worker_cls 默认值，由 HCU Adapter 选择 hcu_adapter.bridges.vllm_worker.Worker。Step5Runner 只接管开启 PCP 的 Step5 PD 生产端。手动指定自定义 Worker 会使 Adapter 拒绝执行加载后的回调。

p_new.sh 在启动 vLLM 前检查 DTK 的 libamdhip64.so 和 libgalaxyhip.so.5 是否指向同一个文件。仅在两者一致时预加载前者，便于 vLLM 0.33 识别 Torch 选中的 HIP 运行库，并让 AITER JIT 扩展能找到 HIP 符号。

## 历史改动与 0.33 对接

下列提交号来自旧仓库 vllm-plugin-das-gt/vllm-plugin-das，按脚本需要移植。HCU_STEP5_PD=1 在新版扩展中启用模型、量化和请求检查。

| 旧提交 | 在当前部署中的用途 |
| --- | --- |
| ad9c011、155cfaa、6bffcf2、9d19b88 | P 侧 PCP8、EP8、PP2，按 PP 阶段分配 DSA 状态，使用 BF16 索引和受上下文限制的旋转位置缓存。保留 HCU Adapter 的 Worker，通过 runner 工厂选择 Step5Runner，复用 MRV2 的请求切分及隐藏状态还原。 |
| 078c124、5ef424b、68ad5fb | Mooncake 适配 PP、PCP 和异构 TP，向量化收集 NHD 页，传递 DSA 摘要及未完整区域。每个 PP 阶段由 PCP rank 0 发送。 |
| 6b5ca63、e25ca91、822cb8c、ed73c21 | 加载混合 INT4/INT8 权重，适配 W4A8 专家、DeepEP LL 和 BF16 例外层。 |

模型的 get_kv_cache_groups 固定目标层的分组方式。P 的两个阶段合计 92 层，D 的 92 个目标层按相同顺序接收。D 的 3 个 MTP 层放在独立的本地组。DSA 图宽由最大上下文和实际缓存容量决定，避免依赖旧 runner 在超过 8736 个区域时切换执行模式。

DeepGEMM 的扩展必须与 Torch 的 ABI 匹配。加载失败时，日志会显示 Using packed BoltOps W4A8，D 侧仍使用 DeepEP LL。性能和多机传输需要实机验证。

## CPU 回归测试

在新仓库根目录运行以下命令。测试覆盖状态交接、PCP 还原、SWA、量化分派及缓存开销，不会启动服务。

```bash
PYTHONPATH="$PWD/adapter_extension/src:$PWD" python -m pytest -q \
  tests/vllm033/test_step5_{pd,ct_w4a8,pcp_memory,swa_pcp_contract}.py -k 'not cuda'
```
