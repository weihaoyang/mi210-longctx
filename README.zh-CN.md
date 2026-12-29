<p align="center">
  <img src="assets/mi210-banner.webp" alt="两颗计算芯片通过铜色和蓝色走线连接的示意图" width="100%">
</p>

<h1 align="center">MI210 长上下文推理算子</h1>
<p align="center">为 AMD Instinct MI210 优化 SGLang 长上下文推测解码的 HIP 与 Triton 算子。</p>
<p align="center"><a href="#快速开始">快速开始</a> · <a href="#性能实测">性能实测</a> · <a href="integration/README.md">SGLang 接入</a> · <a href="README.md">English</a></p>

| 单路解码 | 八路同时解码，每路 | 255K 前缀注意力 |
| :---: | :---: | :---: |
| **122.86 token/s** | **24.71–30.57 token/s** | **1.07–1.10 ms/层** |
| [283-token 真实对话](results/real-dialogue-single.json) | [每路输入 58–70 token](results/real-dialogue-eight.json) | [归档算子回放](results/single-pv-byte-permute.json) |

整模型实测使用两张 MI210、原 Qwen3.8 27B Huihui AWQ 检查点、FP8 E4M3 KV 和 `TP=2`。已部署的八路配置支持 **262,144 token** 上下文，通过了文本和图片流式检查。接近 255K 输入时，单路 100 token/s 和八路每路 40 token/s 仍待真实请求端到端验证。

## 快速开始

在配有 ROCm 和 ROCm PyTorch 的 Linux 上，用一张 `gfx90a` 卡跑投影检查。测试使用固定输入，无需模型权重。双 MI210 实验使用 ROCm 7.2.4。

```bash
git clone https://github.com/weihaoyang/mi210-longctx.git
cd mi210-longctx
bash scripts/build.sh
python -m mi210_longctx.smoke
```

检查覆盖 6/7 行 FP16 输出逐位对照、单/双分片累加和零填充。接入 SGLang 还需要带 AMD Gluon 后端的 Triton。补丁面向包含前置改动的实验性 SGLang 树，接入说明中列出了补丁顺序、开关及 `git apply --check` 检查方法。[接入说明](integration/README.md)

## 性能实测

单路冷解码从 **54.73 提升到 122.86 token/s**，四组配对的 token ID、logprob 和 top-5 全部一致。八路独立请求的解码有所提速，冷首字等待也变长，整链路对照存在输出差异。XGMI 实验单独对比了通信改动。[单路数据](results/real-dialogue-single.json) · [八路数据](results/real-dialogue-eight.json) · [XGMI 数据](results/batch-verify-tp2-real-dialogues.json)

<details>
<summary>完整 A/B 数据、冷首字与输出对照</summary>

| 负载 | 对照 | 候选 | 数据 |
| --- | ---: | ---: | --- |
| 单路真实对话，输入 283 token，冷缓存，返回 logprob | 54.73 token/s | **122.86 token/s** | [单路回放](results/real-dialogue-single.json) |
| 八路独立 HTTP，每路输入 58–70 token，共同解码期间的每路速率 | 8.17–10.67 token/s | **24.71–30.57 token/s** | [八路回放](results/real-dialogue-eight.json) |
| 八路真实短请求一次入队，只切换 RCCL 和 XGMI，每路速率的中位数 | 27.22–28.00 token/s | **28.99–29.53 token/s** | [前三轮及完整数据](results/batch-verify-tp2-real-dialogues.json) |

- **单路。** 一次冷请求和三次热回放的 token ID、logprob、top-5 全部逐位一致。优化版三次热解码为 126.67–127.38 token/s。[单路回放](results/real-dialogue-single.json)
- **八路独立请求。** 冷首 token 从 2.99–3.21 s 增至 17.49–18.87 s。32 组跨版对照中，5 组 token ID 匹配，logprob 和 top-5 均未逐位匹配。各轮的预填充分组有变化。[八路回放](results/real-dialogue-eight.json)
- **只换通信算子。** 将同八条请求一次入队后，RCCL 与 XGMI 的 32 组配对在 token ID、logprob 和 top-5 上全部匹配。两版各自的冷复跑仍有两路 logprob 和 top-5 出现位差。结果保留了第四轮较慢的 RCCL 样本。[通信对照](results/batch-verify-tp2-real-dialogues.json)

</details>

## gfx90a 算子改动

- **AWQ 投影。** 条带布局的 HIP 算子覆盖 6–7 个验证位置。七行投影按调用量加权从 14.71 降到 9.80 ms。[实测](results/operators.json)
- **长上下文注意力。** FP8 K 打包、按头分块 QK、有序 FP32 PV 累加，在选定层维护折叠 FP16 V 视图。[255K 前缀回放](results/single-pv-byte-permute.json)
- **Gated DeltaNet。** 保存 FP32 门控，按接受路径重放 BF16 状态。八路配置 48 层每卡净省 1.94 GiB 临时显存。[实测](results/compact-gdn-and-pv.json)
- **双卡通信。** 在 HIP Graph 捕获 FP16 XGMI 归约。56 行的生产、归约和消费合计从约 51 降到 32 µs。[实测](results/batch-verify-tp2-ar.json)

<details>
<summary>图捕获、FP8 预填充与融合实验</summary>

HIP Graph 内重新生成前缀元数据，使从 1 token 捕获的图在两张卡上回放 254,979-token 前缀时，FP16 错误元素数降到零。精确 FP8 缓存写入在支持的布局中可一次处理最多 4,096 个预填充位置。[图捕获回归](results/graph-capture-reset.json) · [接入说明](integration/README.md)

仓库也保留了逐位正确但较慢的实验。例如，QK 和 PV 融合在 96 组对照中结果一致，同一份近满窗归档上每层耗时为 2.34–2.35 ms，分离路径为 1.07–1.10 ms。[融合回放](results/single-qk-pv-fusion.json)

</details>

## 回放真实对话

在仓库根目录执行，连接本地测试实例的 SGLang 原生 `/generate` 流式接口。使用获准回放的 `messages` 或 `input_ids` 归档。使用 `messages` 时，客户端需安装 `transformers`，并传入服务端所用的本地 tokenizer。

```bash
python -m mi210_longctx.dialogue_speed \
  --base-url http://127.0.0.1:30000 \
  --model /path/to/local/tokenizer \
  --archive /path/to/private-conversation.json \
  --verify-output
```

测八路近满窗时，提供恰好八条不同且获准回放的请求。支持 JSON 数组、含 `requests` 数组的对象及 JSONL。加上 `--parallel 8 --min-input-tokens 250000`，核对报告中的每路实际输入长度和服务可用的 KV 容量。默认每路发独立 HTTP 请求，`--atomic-admission` 则把八路合在一次请求里入队，用于诊断调度。

报告给出首 token 延迟、从首个含 token 的 SSE 帧之后计算的解码速率，以及计入等待首 token 的整请求速率。八路重叠速率只计入八路都在解码期间各自收到的 token。正常结束的非空响应若只收到一帧或接收时间戳相同，仍保留输出哈希和客户端延迟，解码速率为空而非零；解码中位数标明有效样本数，缺少共享解码窗口不得通过吞吐门槛。以 `cached_tokens` 判断实际前缀命中，并在冷缓存 A/B 的每次冷测前清理缓存。`--verify-output` 会为 token ID、logprob 和 top-5 输出生成哈希，供跨次对照。[回放客户端](mi210_longctx/dialogue_speed.py)

## 参与贡献

提交性能数据时请带上显卡和 ROCm 版本、SGLang 版本、TP 数、输入长度、缓存命中、并发数和配对耗时。提交算子改动时，请附上覆盖的形状和输出对照。分享测量值和匹配计数，对话正文留在本地。

项目采用 Apache-2.0。SGLang 归属说明见 NOTICE。[许可证](LICENSE) · [NOTICE](NOTICE)

## 可复现 A/A 与 A/B 验收

[公开合成负载与复测协议](docs/REPRODUCIBLE_BENCHMARK.md)：统一输入、模型/运行时标识与调度配置，定位第一处输出差异，分阶段统计性能。CPU 测试仅验证回放工具，不代表新的 GPU 性能实测。

### 原生库构建复现

使用 `bash scripts/build_wide.sh` 可构建已公开的 AWQ 流式与 code-pair 两个原生库。
在独立 ROCm 7.2.4 环境中，两者重新编译后的 SHA-256 均与归档运行库一致。
本次仅验证构建，不执行 GPU 推理，不代表完整 SGLang 补丁链或长上下文性能已通过验收。
[构建凭据](results/native-build-reproduction.json) · [验收协议](docs/REPRODUCIBLE_BENCHMARK.md)

### 独立单卡 AWQ code-pair 验证

在一张空闲 MI210（ROCm 7.2.4）上独立启动两次合成测试，8×8704 与 8704×5120 投影通过主机打包参考、FP16 位级对比、零填充及七行解析参考。设备耗时中位数分别为 44.56→38.80 µs 和 44.24→39.20 µs（降低 12.9% 和 11.4%），打包耗时单独统计。首次解析参考有 960 个带符号零的位差，数值差异为零；修正零权重列的预期累加符号，未放宽位级对比。[原始样本和失败记录](results/awq-codepair-independent-gpu.json)。构建原生库后执行 `python -m mi210_longctx.codepair_smoke --build-dir build/wide --iterations 10`。仅为热态合成算子性能，不代表端到端模型吞吐或精度。

另做了一次不计时的 ROCm 7.2.4 profiler 诊断：同一合成样例实际执行了非配对与配对投影核各 8 次、转码核 7 次，23 次目标调度均可关联到同一进程的 HIP 启动记录，输出仍位级一致。[执行回执及原始追踪哈希](results/awq-codepair-standalone-dispatch.json)。这证明独立算子实际执行，不代表 SGLang 集成后各卡的请求级执行，也不作为新测速数据；后续按[集成执行验收](docs/DISPATCH_DIAGNOSTIC.md)验证。
