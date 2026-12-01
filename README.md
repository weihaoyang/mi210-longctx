# MI210 Long Context Kernels

面向 AMD Instinct MI210（gfx90a）的长上下文推理算子。项目实现少量验证 token 的 AWQ 投影、打包 FP8 K 的按头分块 QK、沿用原累加顺序的 PV，以及 CUDA/HIP 图捕获时的长前缀元数据重建。

## 构建和验证

需要 Linux、支持 gfx90a 的 ROCm、ROCm PyTorch 和带 AMD Gluon 后端的 Triton。在两张 MI210 上采集的实验使用 ROCm 7.2.4。构建和单卡冒烟检查无需模型权重。

```bash
bash scripts/build.sh
python -m mi210_longctx.smoke
```

冒烟检查以固定输入验证 6/7 行投影和零填充，覆盖单分片和双分片累加。验证结果逐位比较 FP16 输出。原始部署中的完整模型对比所用数据单独留存，仓库附带汇总数值。

## 已测结果

| 项目 | 对照 | 候选 | 验证范围 |
| --- | ---: | ---: | --- |
| 7 行 AWQ 投影加权耗时 | 14.71 ms | 9.80 ms | 两个 TP 分片的六类投影，按模型实际调用次数加权 |
| 7 行 QK 每层耗时 | 0.454 ms | 0.407 ms | 相同 FP8 缓存，保留 FP32 MFMA 运算顺序 |
| 7 行 QK + PV + 归约每层耗时 | 2.085 ms | 1.209 ms | 两份长窗口归档，使用按头分块的原始 K 版本 |
| 254,979 输入 token 单路热解码 | 66.78 token/s | 待测 | 四节点参考服务三次 SSE 热跑中位数 |

宽投影和近期打包 K 的算子比较共计 312 和 240 组逐位一致。图捕获修复在两份独立 TP 归档中，将从短窗切换到 254,979 token 时的错误 FP16 元素数分别从 21,501 和 21,503 降至零。宽版修复后的端到端吞吐仍待验证，100 token/s 是目标。

## 目录

- `native/` 和 `mi210_longctx/` 提供 HIP 内核、激活打包与本地冒烟检查。
- `integration/` 提供实验分支的 SGLang 接入差异。按该目录说明使用。
- `results/` 提供算子测量摘要与图捕获回归的汇总记录。

本项目中的 SGLang 接入工作基于 [SGLang](https://github.com/sgl-project/sglang)。许可证见 [LICENSE](LICENSE)，来源和差异范围见 [NOTICE](NOTICE)。

## 实测真实对话

把获准回放的对话保存在本地 JSON 文件中。文件可以提供按聊天顺序排列的 `messages`，也可以直接提供 `input_ids`。使用正在服务的同款 tokenizer 和启用了流式输出的 SGLang 实例。

```bash
python -m mi210_longctx.dialogue_speed \
  --base-url http://127.0.0.1:30000 \
  --model /path/to/local/tokenizer \
  --archive /path/to/private-conversation.json
```

客户端报告首次出 token 的延迟，以及首帧和末帧之间的实际输出 token/s。首帧可能返回多个 token，速率计算会扣除首帧已返回的 token。首轮与随后三轮分开报告，每轮保留输入、缓存与输出 token 数。生成正常遵守 EOS。请以实际缓存命中数区分热回放和冷请求。近满窗验收要求记录实际输入长度。

八路回放使用 `--parallel 8 --min-input-tokens 250000`，归档需恰好包含八条独立记录。支持 JSON 数组、带 `requests` 数组的 JSON 和逐行 JSON。每轮同时发出八个请求，只在八路均已收到首帧且都尚未结束的时间段内计算各路速率。若八路解码没有重叠，报告的重叠时间为零，重叠速率为空。

用 `--atomic-admission` 可让同一批独立输入通过一个 HTTP 请求入队，诊断预填充分组对输出和吞吐的影响。报告标出入队方式。两个模式都可配合 `--verify-output`，线上独立 HTTP 并发测量使用默认模式。

在双 MI210 隔离服务用一条真实短对话回放。输入 283 token，每轮输出 256 token。对照配置首次首 token 为 10.11 s、解码 34.47 token/s。命中 256 个前缀 token 时，三轮解码中位 57.61 token/s，首 token 为 0.37–0.44 s。优化版冷预填充原先卡在通用 KV 写入。切换到精确 FP8 写入后，冷首 token 2.89 s，解码 127.02 token/s。三次复跑分别为 51.72、131.77 和 131.83 token/s。首轮复跑中途出现约 3 秒长尾。此次对话尚未覆盖近满窗。汇总见 [real-dialogue-single.json](results/real-dialogue-single.json)。

另一次带输出校验的对照覆盖同一个冷请求和三次热回放。两版的 token ID、logprob、top-5 逐项一致，优化版热回放为 126.67–127.38 token/s。客户端可用 `--verify-output` 在相同服务协议下生成这些字段的哈希。对外的汇总仅记录对照结果和时延。

双卡另用八条真实短消息回放。每路输入 58–70 token，固定输出 256 token 并返回 top-5。四轮共同解码期间，每路由对照的 8.17–10.67 提升到 24.71–30.57 token/s。优化版冷首 token 为 17.49–18.87 s，对照为 2.99–3.21 s。32 组配对中，5 组 token ID 匹配，logprob 和 top-5 均未通过逐位对照。两版各自重复也有输出变化，观察到预填充分组会改变。数据见 [real-dialogue-eight.json](results/real-dialogue-eight.json)。近 255K 的速度与精度仍待实际长请求验证。
