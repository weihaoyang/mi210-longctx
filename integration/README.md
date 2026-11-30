# SGLang 接入差异

补丁面向已接入四节点精确验证、打包 K 布局和 AWQ 组元数据的实验性 SGLang 树。kernel 的独立构建从仓库根目录执行。

依次应用：

1. `wide-combined.patch` 接入 6/7 节点的注意力和 AWQ 投影。
2. `ordered-wide-gdn.patch` 接入宽树的有序卷积与 GDN 状态验证。
3. `wide-graph-metadata-lifetime.patch` 在目标图捕获内重新生成长前缀索引和树路径。

环境变量 `SGLANG_GFX90A_TREE_HEAD_BANDS=1` 启用宽树路径。`SGLANG_GFX90A_AWQ_WIDE_DIR` 指向构建后的动态库目录。使用 `git apply --check` 检查现有分支的接口和前置补丁。三份差异尚未整理成可直接应用于上游主分支的补丁集。

图捕获回归的关键是复用同一个元数据对象预热，随后捕获并切换输入长度。若准备张量只在预热阶段计算，重放会读旧前缀。若预热缓冲区已回收，则可能发生设备非法读。重置后，首层在图内记录元数据构建。
