# SGLang 接入差异

补丁面向已接入四节点精确验证、打包 K 布局和 AWQ 组元数据的实验性 SGLang 树。kernel 的独立构建从仓库根目录执行。

依次应用：

1. `wide-combined.patch` 接入 6/7 节点的注意力和 AWQ 投影。
2. `ordered-wide-gdn.patch` 接入宽树的有序卷积与 GDN 状态验证。
3. `wide-graph-metadata-lifetime.patch` 在目标图捕获内重新生成长前缀索引和树路径。

环境变量 `SGLANG_GFX90A_TREE_HEAD_BANDS=1` 启用宽树路径。`SGLANG_GFX90A_AWQ_WIDE_DIR` 指向构建后的动态库目录。使用 `git apply --check` 检查现有分支的接口和前置补丁。三份差异尚未整理成可直接应用于上游主分支的补丁集。

图捕获回归的关键是复用同一个元数据对象预热，随后捕获并切换输入长度。若准备张量只在预热阶段计算，重放会读旧前缀。若预热缓冲区已回收，则可能发生设备非法读。重置后，首层在图内记录元数据构建。

## 多路 GDN 与 V 缓存实验

- `compact-batched-gdn.patch` 为 2–8 路录入 FP32 门控并在接受后重放选中的 BF16 状态。单路继续使用专用快照。它依赖已接入原生线性缓存与预处理 GDN 的实验树，显式设置 `MI210_GFX90A_NATIVE_GDN_REPLAY=1` 后按硬件和图形状启用。
- `folded-value-sidecar.patch` 在上述实验树的指定注意力层增加按槽维护的 FP16 V 视图，保留原始 FP8 缓存。它需要实验树中的批量按头分块 QK 及连续物理槽描述，使用 `MI210_GFX90A_ONE_FOLDED_V=1` 启用。KV 池上限为 2,096,384 个 token，分配按实际池容量计算。两张 MI210 已在 2,016,512-token 池通过分配、图捕获和八路短对话回放。
- 这两项补丁是已有实验树的后续差异。先在具备相应接口的分支运行 `git apply --check`。已在同一双卡候选通过组装及启动，尚未整理成上游可直接应用的补丁。两份补丁依次撤回时先撤销 V 视图。
- 逐位对照、隔离启动与单路 PV 计数器汇总见 [compact-gdn-and-pv.json](../results/compact-gdn-and-pv.json)。

## 冷预填充 FP8 写入

`prefill-fp8-store.patch` 扩展实验树中已有的按槽精确 FP8 KV 写入。显式启用 `MI210_GFX90A_PREFILL_FP8_STORE=1` 后，在相同缓存类型、张量形状、步距和缩放条件下支持最多 4,096 个输入位置。保留原有 KV 写入开关 `MI210_GFX90A_BITWISE_KV_STORE=1` 作为前置条件。两卡在 9、283 和 4,096 行分别核对普通 K/V、打包 K 及折叠 V，共 30 个缓冲逐位一致。

八路配置可同时应用 V 视图与 FP8 写入补丁，先应用 V 视图。两张 MI210 用这组补丁完成了八路短对话流式回放。

## 多路 TP2 通信实验

`batch-verify-tp2-ar.patch` 为已有的 gfx90a 图内 FP16 XGMI 路径加入 14、28、42、56 行的连续张量。补丁保留图捕获、两卡 XGMI、FP16 和隐藏维度 5120 的原有约束，使用 `SGLANG_GFX90A_BATCH_VERIFY_TP2_AR=1` 显式开启。

用归档的 FP16 激活测试图内生产、通信和消费。在两张 MI210 上，56 行的完整算子组合由每次 50.90–51.06 μs 降到 31.76–32.04 μs。归并值和下游输出在四种形状都逐位一致。[算子数据](../results/batch-verify-tp2-ar.json)

在同一双卡候选上固定八条真实短请求的入队分组，只切换通信算子。两张卡均捕获了 56 行 XGMI 路径。两次清缓存和两次热回放的 32 组跨版输出均逐位匹配。前三轮的八路共同解码时长由 3.85–3.89 s 降到 3.65–3.69 s，每路中位速率约增 5.5%–6.5%。第四轮对照出现较长间隔，保留原样。两版各自的两次清缓存回放均有两路的 logprob 与 top-5 出现位差。该实验覆盖 58–70 token 输入与固定 128 token 输出。[真实短请求数据](../results/batch-verify-tp2-real-dialogues.json)

## 单路近满窗 QK 与 PV 融合实验

在每个 split 的同一工作组内生成 QK 分数并按原 FP32 顺序计算 softmax 与 PV。树尾预先计算两个分数 tile，供跨 tile 的祖先掩码使用。两个 MI210 上的 96 组对照在树尾分数、PV 分片、LSE 和归并输出上逐位一致。最快融合版在 255,106-token 归档的单层耗时为 2.34–2.35 ms，配对的分离路径为 1.07–1.10 ms。服务继续选择分离路径。相关计时仅覆盖算子回放。[single-qk-pv-fusion.json](../results/single-qk-pv-fusion.json)

将 K 预展开为匹配同一 FP32 MFMA 的折叠 FP16 位型，两卡分别穷举 256 个 FP8 编码，并在 192 组对照中检查 QK 分数、PV 分片、LSE 与归并输出，均逐位一致。最快布局采用物理槽分条和每工作组四个 QK tile，近满窗单层为 1.18–1.22 ms，配对对照为 1.07–1.12 ms。继续使用原打包 FP8 K。[single-folded-k.json](../results/single-folded-k.json)

V 缓存实验把两次字节拆位改成 gfx90a 的 `v_perm_b32`。两张卡分别穷举完整 65,536 个字节对，并检查它们在每个 32 位字的两个位置。240 组 QK、PV、LSE 与归并对照逐位一致。最快全编码方案每层 1.38–1.41 ms，归档全部有限值时的专用方案为 1.31–1.33 ms。同组现有折叠 FP16 路径为 1.07–1.10 ms，继续采用现有路径。[single-pv-byte-permute.json](../results/single-pv-byte-permute.json)

## 单路复用已分配的折叠 V

`singleton-folded-value.patch` 在 `folded-value-sidecar.patch` 后应用。设置 `MI210_GFX90A_SINGLETON_FOLDED_V=1` 后，单路 6/7 验证节点可复用已分配并已注册的折叠 FP16 V 视图。该分派复用原物理槽、分片和归并路径，无需新增 V 缓冲。视图缺失或存在活动的直接层传输时继续走 FP8。

用两张 MI210 回放归档 V 与分数。255,106-token 原始槽序的单层 PV 和归并由 0.769–0.772 ms 降至 0.710–0.716 ms。16 组对照覆盖 6/7 节点、碎片物理槽、较短长度、槽位写入后刷新及直接层传输回退。PV 分片、LSE 和最终 FP16 输出逐位一致。[算子数据](../results/singleton-folded-value.json)

## 单路多层折叠 V 的容量实验

按每层 262,145 个低位物理槽设置折叠 V。七层合计每卡约 1.75 GiB。算子实验从已有连续区间描述符生成覆盖标记。发现碎片、超界槽或树尾祖先未覆盖时，按整请求走原 FP8 分派。

在同一份 255,106-token 归档的两张 MI210 上，完整覆盖时 PV 和归并从 0.770–0.776 ms 降到 0.724–0.729 ms。树尾超界时，回退版从 0.769–0.774 ms 增到 0.774–0.787 ms。32 组的 PV 分片、LSE、FP16 输出都逐位一致。结果附带最初的工作组空算和修正后的逐分片混合分派对照。该候选仍在算子阶段。[实测数据](../results/singleton-compact-folded-value.json)

## 单路原始 FP8 K 的连续块分派实验

单路目标验证用 PV 已验过的连续物理槽区间计算 128-token 块的基址。分片边界、碎片和树尾保留原索引。保持 K 的原始存储、FP32 MFMA 顺序和分数布局。

双卡 112 组 QK 分数逐位一致。255,106-token 归档中，选中的 QK 内核从 0.447–0.471 ms 降至 0.425–0.448 ms。同图连续执行四次 QK、PV 和归并，复用一次元数据，32 组检查逐位一致。首轮一组 32,768-token 回放耗时上升，复跑两卡四组均缩短，样本全部保留。[实测数据](../results/singleton-affine-raw-qk.json)

两项单路候选已合并成 `singleton-affine-and-folded-v.patch`，对包含折叠 V 注册和 `gfx90a_batch_qk_affine.roots_from_pv` 的运行树应用通过。补丁已包含原单路折叠 V 修改。设置 `MI210_GFX90A_SINGLETON_AFFINE_QK=1` 和 `MI210_GFX90A_SINGLETON_FOLDED_V=1` 分别启用两项分派。整模型验证仍待完成。

组合补丁在双卡通过四层归档算子回放。四次调用中只给一层注册折叠 V，另外三层保持 FP8。255,106-token 近满窗四次注意力由 5.379–5.442 ms 降至 5.300–5.348 ms。32,768-token 回放的四组组合多耗 3–41 μs，当前保留为可选补丁。

在组合后应用 `fuse-singleton-root-builder.patch`，单路连续块校验会在原树索引构建时完成，去掉一次独立派发。跨分片仍可逐块检查 128 个物理槽，树尾走原索引。双卡附加回放逐一对照 CPU 的基址检查，并验证分数、PV 分片、LSE 和输出。近满窗同图又少约 9–18 μs，短窗相对上一候选少约 2–12 μs。结果仅覆盖归档算子，整模和生产仍待验证。[双卡回放数据](../results/singleton-combined-pv-width.json)


## 近满窗验证图耗时和八路准入

用 `python -m mi210_longctx.verify_trace_budget rank0.trace.json.gz rank1.trace.json.gz` 从 SGLang ROCm profiler 导出中筛选目标验证图。两次历史采集共匹配 40 张单卡图。各采集与 TP rank 的中位图耗时为 35.65–36.13 ms，PV 为 11.85–11.93 ms，QK 为 5.01–5.13 ms，AWQ 四类投影为 10.75–11.44 ms。这些是一段历史 GPU 验证图的耗时。[分阶段数据](../results/near-window-verify-budget.json)

兼容层之前按 262,144 token 每槽计算，2,096,384 个 KV 槽只能公布七路。候选扩到 2,097,408 个 KV 槽，在此容量继续分配原有的折叠 V，并按每路 14 个 EAGLE 预留检查容量，同一后端仍只允许一路冷预填充。有短请求排队时优先留槽。离线测试已验证八个独立槽位。双 MI210 服务启动时两卡都分配了目标 KV 容量，兼容桥和网关都报告八个长窗槽位。真实八路重叠解码的吞吐待实测。[准入回放](../results/near-window-eight-admission.json)

可在 SGLang 前的兼容桥使用 [eight-slot-bridge.patch](eight-slot-bridge.patch)。它根据 EAGLE 预留公布槽数，并在客户端于上游响应头前断开时取消转发、释放槽位。隔离测试使用模拟 HTTP 传输，验证八槽占满、第九路限流、断连后可立即重新分配，以及八条流结束后槽位全部回收。

## 真实近满窗流量计时

`near-window-decode-observer.patch` 在 SGLang 的 tokenizer manager 交接点统计 250,000–260,000 输入 token 的流式请求。设置 `SGLANG_NEAR_WINDOW_DECODE_METRICS=1` 后，完成时输出 `NearWindowDecode` 日志，包含首 token、缓存命中数、解码速率，以及有充分时间重叠时的八路逐路计数。日志只含计数及时间，不保存正文、token ID 或请求标识。启用此补丁需要服务重启，CPU 回放已通过。该结果反映服务内部交接时间，客户端可见速度和输出逐位一致性由端到端回放另行验证。[计时逻辑测试](../results/near-window-decode-observer.json)

回放真实归档可设置 `--min-input-tokens 250000 --max-input-tokens 260000 --require-cold-first --verify-output`。前两项在发请求前核对长度，冷启动检查要求所有首轮流均明确回报零个缓存 token。

## 单路受限容量打包 K

在 255,106-token 归档中，受限打包缓存可覆盖 1,992 个已经证明连续且满足对齐条件的 128-token 块。其余块和短请求保留原 FP8 读取。两张 MI210 的 40 组回放均逐位一致。近满窗四次注意力，分支调用版比配对原实现多约 49–70 μs，共用 FP32 矩阵乘版多约 127–157 μs。保留原 FP8 K 分派。[双卡结果](../results/singleton-compact-packed-k.json)

## AWQ 整块跳过筛查

运行 `python -m mi210_longctx.awq_tile_screen CHECKPOINT --groups-per-projection 4` 可在 CPU 上检查原 AWQ 权重，按组比较每个原码与所配零点。原模型的 400 个投影各取中间四组、检查全部输出列，共覆盖 7,798,784 个 16×16 块。样本中没有整块为零。去掉采样参数会尝试完整读取检查点。[汇总](../results/awq-exact-zero-tiles.json)

`python -m mi210_longctx.check_admission` 只通过 GET 检查后端 KV 和 EAGLE 预留、兼容桥槽位及网关长请求上限。用于确认八路切换后的容量条件。

## 按 KV 长度选择单路验证图

先应用 `singleton-affine-and-folded-v.patch` 和 `fuse-singleton-root-builder.patch`，再应用 `singleton-length-graph.patch`。设置 `MI210_GFX90A_SINGLETON_LENGTH_GRAPH=1` 后，符合双 MI210、六或七节点 EAGLE 目标验证条件时，只额外捕获一张单路长窗图。原有两个优化开关仍分别控制 K 和 V。已有 CPU 长度达到 250,000 token 才选择长窗图。短窗、八路、其他图类型和缺少 CPU 长度的情况使用原图，选择时无需读取 GPU 标量。

两张 MI210 的四次归档算子链近满窗从 5.364–5.455 ms 降到 5.295–5.358 ms，32K 保持原图。包括碎片和长短切换，共 112 个输出或中间张量逐位一致。额外算子图观测约多占 106 MiB/卡，整模型启动和端到端吞吐仍待验证。[回执](../results/singleton-length-graph.json)

## 原 FP8 KV 的接纳树提交

在具备折叠 V 副本的双 MI210 实验树上应用 `raw-accepted-tree-commit.patch`，再设置 `MI210_GFX90A_RAW_TREE_COMMIT=1`。这条路径限单路六或七节点 EAGLE 树与 16 层 NHD FP8 KV。一个核完成所有接纳 KV 搬移、目标层折叠 V 更新、预测 ID 和隐藏态重排。其它缓存布局、校验模式及不支持的形状走原提交。

两张 MI210 的 12 组算子回放中，418 个有效 KV、折叠 V、预测 ID 和隐藏态张量逐位一致。七节点的 HIP Graph 提交阶段从 33.24–41.32 μs 降到 11.25–13.36 μs。整模型速度仍待真实请求验证。[回放数据](../results/raw-accepted-tree-commit.json)

## 八槽服务中的单路 MTP 补写

应用 `singleton-mtp-tail.patch` 后，设置 `MI210_GFX90A_TRIM_DRAFT_EXTEND=1` 可在已启用 `MI210_GFX90A_ACCEPTED_DRAFT_ATTENTION=1` 的双 MI210 八槽配置中裁剪单路图。KV 仍写入原六或七个节点。前缀注意力只算最多四个可接纳行，词表只投影最后接纳行。复用原批量图、输出缓冲和缓存格式。

两张 MI210 的 40 组算子回放中，120 个有效输出及中间张量逐位一致。七节点约 253,949-token 前缀的注意力从 1.622–1.628 ms 降到 1.205–1.230 ms。另用 CPU 验证六、七节点和单路、多路图选择，整模启动与真实流量验证待完成。[双卡回执](../results/singleton-mtp-tail.json)

在 `singleton-mtp-tail.patch` 后应用 `singleton-mtp-post-select.patch`，再加 `MI210_GFX90A_MTP_POST_SELECT=1` 可把单路注意力后的 O 投影、MLP 和最终归一化也缩至最后接纳的一行。需原 Qwen MTP 的 FP16 未量化投影。单路只计算一次选行，仍提交全部原 KV 槽，原多路图保持其形状。

使用原权重和归档激活的双卡 RCCL 算子回放，单路七节点后半段 0.469→0.417 ms，64 组共 768 个有效张量逐位一致。候选整模启动与真实流量还待验证。[回执](../results/singleton-mtp-post-select.json)

在 `singleton-mtp-post-select.patch` 后应用 `singleton-mtp-selected-prefix.patch`，设置 `MI210_GFX90A_MTP_SELECT_PREFIX=1`。单路图从设备上的接纳计数直接取得最后一行，FP16 QK 和 PV 只处理这一行，按原分片位置执行 FP32 有序归并，保留六或七个草稿节点的 KV 写入。

两张 MI210 的 160 组归档算子回放覆盖 1–4 个接纳 token、碎片、短窗和非有限尾部。480 个受消费张量逐位一致。253,949-token 七节点注意力从 1.213–1.237 ms 降到 1.037–1.043 ms。该数据来自算子图，完整服务吞吐仍待验证。[回执](../results/singleton-mtp-selected-prefix.json)

## 目标验证 PV 的概率缩放

用两张 MI210 的归档分数和 V 实测 PV 与分片归并。将原 FP8 查表恢复到未缩放值后，去掉概率的 256 倍补偿，10 组 7 节点回放逐位一致。近 255K 连续槽的单层结果在一张卡上快约 9 μs，另一张卡上慢约 1 μs。折叠 FP16 V 同样做等价变换，20 组逐位一致，但近窗慢约 50 μs。生产候选保留原缩放。[对照数据](../results/target-pv-unscaled-operands.json)

## 六、七行目标验证的 AWQ 权重流

将 `wide-awq-stream.patch` 应用于已支持 gfx90a 宽 AWQ、半对权重和打包组元数据的 SGLang 源树。用以下命令从本仓库的 `integration/native/awq-wide` 构建库。将 `SGLANG_GFX90A_AWQ_WIDE_STREAM_DIR` 指向输出库目录。Gate/SiLU 直接生成下投影需要的激活布局，注意力投影预取下一组权重。矩阵和权重码维持原格式，原模型的 TP2 归约入口继续接收相同形状。

```sh
cd integration/native/awq-wide
hipcc -O3 -fPIC -shared --offload-arch=gfx90a -ffp-contract=off gate8_stream.hip -o libwide_awq_stream.so
export SGLANG_GFX90A_AWQ_WIDE_STREAM_DIR="$PWD"
```

复测经过当前 SGLang 量化层入口，两张 MI210 的 72 个输出逐位一致。按实测三层及原模型调用数加权，七行各约 10.37–10.53→9.41–9.47 ms。此数值合计投影算子耗时，端到端待真实流量验证。[双卡回执](../results/production-wide-awq-stream.json)

## 双 MI210 整合版上线验证

实际生产启动后，两个 TP rank 各记录七个捕获标记，覆盖长窗目标验证图、单行草稿前缀与 MTP 尾部，以及四类 AWQ 流式分派。后端、兼容桥和接入网关的健康请求均为 HTTP 200。实配每 rank 2,097,408 个 FP8 KV 槽，允许 8 个最多 262,144 token 的请求。原 FP8 树提交的开关已进入生产进程，实际请求派发仍待观测。上线检查只发 GET，近 255K 请求解码吞吐仍待真实回放。[上线回执](../results/production-integrated-capture.json)

## 近满窗解码回执验收

用 `mi210_longctx.dialogue_speed` 从同一组已授权的真实请求分别采集参照版和候选版的单路、八路回执。四次采集均使用 `--min-input-tokens 250000 --max-input-tokens 260000 --require-cold-first --verify-output`，八路使用相同的独立请求或批次准入方式。

```sh
python -m mi210_longctx.verify_dialogue \
  --candidate-single candidate-single.json --candidate-batch candidate-eight.json \
  --reference-single reference-single.json --reference-batch reference-eight.json
```

验收命令只读本地回执。它核对每路正常结束、冷首轮零缓存、热轮缓存命中、相同输入与生成限制，以及 token ID、logprob 和 top-5 指纹。八路按全体共同解码区间逐路计算，任一流低于要求、缺少共同区间或输出不一致都会失败。单路门槛为超过 100 token/s，八路为共同区间中每路超过 40 token/s。采集文件保留在授权环境中。

## 八槽配置的单路 XGMI 发布

在已应用 `wide-awq-stream.patch` 且启用 gfx90a 原生 FP16 TP2 归约的服务上应用 `wide-xgmi-eight-slot.patch`。设置 `SGLANG_GFX90A_WIDE_TP2_AR=1`，适用的六、七行 AWQ 输出直接写入已注册发布缓冲的前八行，归约只读取有效行。八路仍使用同一缓冲的 56 行和原分派。仅在匹配的图捕获和 TP 组启用。

两张 MI210 使用原权重和归档激活回放 24 次投影、归约和残差归一化。七行从 1.539–1.587 ms 降到 0.904–0.944 ms。交替复用八路 56 行缓冲也逐位一致，总计比对 672 个张量。若每轮 128 次调用都适用，按算子数据估算可省 3.38–3.43 ms。整模型新候选仍待真实回放。[双卡数据](../results/wide-xgmi-eight-slot.json)

## 八槽服务中的单路 GDN 门控

在已有有序树卷积、批量 GDN 重放和六/七节点验证的实验树上应用 `prepared-gdn-eight-slot.patch`。设置 `MI210_GFX90A_PREPARED_GDN=1` 后，单路图共享祖先位置，卷积同时输出 FP32 门控。验证保留逐节点 BF16 状态舍入。其他批量和形状沿用原有分派。

在两张 MI210 上用归档状态、原 AWQ 检查点和归档激活对照生产算子。跨两种宽度、五种树形和两张卡共 20 张图，输出、卷积状态、候选状态及父节点位置逐位一致。七节点的 48 层 GDN 从 1.98–2.01 ms 降到 0.92–1.49 ms。真实近满窗的端到端速度待测。[算子回执](../results/prepared-gdn-eight-slot.json)

## AWQ 下投影原位码重排

在已应用单路 TP2 直写和宽行 AWQ 的实验树上，应用 `inplace-awq-down.patch`。在 `integration/native/awq-wide` 构建下投影库，并把 `SGLANG_GFX90A_AWQ_INPLACE_CODES_LIB` 设为生成文件的路径。

```sh
hipcc -O3 -fPIC -shared --offload-arch=gfx90a -ffp-contract=off codepair.hip -o libawq_codepair.so
```

启动时直接重排已有 4-bit 权重的码位，批量反量化读取同一个缓冲。原隔离实现的副本相当于每卡 1.33 GiB。归档回放中，七行含 24 次投影、XGMI 归约和归一化的图由 0.889–0.893 ms 降到 0.840–0.841 ms。1–8、16、48 和 56 行的实际分派均逐位匹配。这是算子和分派回执，仍待整模型启动和真实近满窗回放。[双卡实测](../results/inplace-awq-down.json)

## TP2 树验证结果的单次广播

在已有六、七节点 EAGLE 树验证的运行树上应用 `verify-packet-eight-slot.patch`，设置 `MI210_GFX90A_VERIFY_PACKET=1`。预测 token、接纳路径与计数共用一个 INT32 缓冲，由 rank 0 一次广播。双卡 C API 在当前设备 stream 广播，备用路径走一次原进程组广播。一个 Triton 核随后写 bonus token 和序列长度。原树验证和 logprob 逻辑沿用。

双 MI210 用归档 token 与树元数据回放。1、2、4、8 路及六、七节点的 1,280 项对照逐位一致。七节点的树验证、广播和元数据阶段，单路从 0.678–0.697 ms 降到 0.303–0.332 ms，八路从 0.606–0.608 ms 降到约 0.290–0.291 ms。以上时段从已有目标候选 ID 开始，整体请求吞吐待实测。[双卡回执](../results/verify-packet-eight-slot.json)

AWQ 原位码重排和单次广播已合并上线。两张 MI210 的启动日志均确认原位下投影、XGMI 直写和原有图分派，兼容桥和网关枚举八个 262,144-token 槽。广播开关已在运行进程核实，首次真实请求分派仍待观测。启动在本地监听就绪后冻结调度与分词进程的静态 GC 对象。
