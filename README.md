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
