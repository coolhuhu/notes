# Tensor Parallel

在 LLM 推理中，Tensor Parallel（TP，张量并行）是指将模型的一些权重拆分到多个 GPU 上执行，主要解决以下两种情形的问题：

- 是单个 GPU 显存无法容纳或稳定服务单个模型推理；例如，对于 Qwen3-Omni-A3B bf16 的模型，它无法在 5090-32G GPU 上运行，至少需要 4 块才能以 TP 的方式运行起来。

- 单卡计算能力无法满足性能要求。

## 理解 TP 实现原理

矩阵乘法满足以下性质：

$$
XW=X[W_0\mid W_1]=[XW_0\mid XW_1]
$$

$$
XW=[X_0\mid X_1]\begin{bmatrix}
W_0\\
W_1
\end{bmatrix}=X_0W_0+X_1W_1
$$

令：

$$
X=\begin{bmatrix}1&2&3&4\end{bmatrix}
$$

$$
W=\begin{bmatrix}
1&2&3&4\\
5&6&7&8\\
9&10&11&12\\
13&14&15&16
\end{bmatrix}
$$

那么：

$$
XW=\begin{bmatrix}90&100&110&120\end{bmatrix}
$$

将 $W$ 按列划分为 $W_0$ 和 $W_1$ :

$$
W_0=
\begin{bmatrix}
1&2\\
5&6\\
9&10\\
13&14
\end{bmatrix}
$$

$$
W_1=
\begin{bmatrix}
3&4\\
7&8\\
11&12\\
15&16
\end{bmatrix}
$$

那么 $XW_0=[90, 100]$ ， $XW_1=[110, 120]$ ，将两者 concat 起来，即 $XW=X[W_0\mid W_1]=[XW_0\mid XW_1]$

将 X 按列划分 $X=[X_0\mid X_1]$ ， $X_0=[1,2]$ ， $X_1=[3,4]$

将 $W$ 按行划分：

$$
W=\begin{bmatrix}
W_0\\
\hline
W_1
\end{bmatrix}
$$

$$
W_0=
\begin{bmatrix}
1&2&3&4\\
5&6&7&8
\end{bmatrix}
$$

$$
W_1=
\begin{bmatrix}
9&10&11&12\\
13&14&15&16
\end{bmatrix}
$$

那么 $X_0W_0=[11, 14, 17, 20]$ ， $X_1W_1=[79, 86, 93, 100]$ ，将两者逐元素相加，即：

$$
XW=[X_0\mid X_1]\begin{bmatrix}
W_0\\
W_1
\end{bmatrix}=X_0W_0+X_1W_1
$$

---

TP 就是利用上述矩阵乘法的性质，将模型的一部分权重（即矩阵 $W$）按列划分（Column Parallel）或按行划分（Row Parallel）到不同的 GPU 上进行并行计算，然后通过 GPU 之间的通信，将每个 GPU 上计算的部分结果同步到参与并行计算的 GPU 上，然后得到完整的计算结果。

Column Parallel 被称为按输出维度切，Row Parallel 被称为按输入维度切。这需要结合 Liner 层中的权重存放 shape 来理解。TODO

|                  | Column Parallel         | Row Parallel                 |
| ---------------- | ----------------------- | ---------------------------- |
| 权重切分         | 沿输出维度切            | 沿输入维度切                 |
| 输入 X           | 通常每张 GPU 都有完整 X | 每张 GPU 只需要自己的 X 分片 |
| 局部输出         | 只包含部分输出特征      | 包含所有输出特征的部分贡献   |
| 输出形状（TP=2） | `[B, Out/2]`            | `[B, Out]`                   |
| 合并方式         | Concat                  | Sum                          |
| 常用通信         | AllGather（按需）       | AllReduce                    |
| Bias             | 按输出维度分片          | 求和后添加一次               |
| 典型场景         | QKV、MLP Up/Gate        | Attention O、MLP Down        |

为什么 Column Parallel 的典型场景是 QKV、MLP Up/Gate，Row Parallel 的典型场景是 Attention O-Project、MLP Down？[以 mini-sglang 为例讲解推理服务中的 TP 实现](#以-mini-sglang-为例讲解推理服务中的-tp-实现) 小节中会说明到。

总结如下：
- Column Parallel：每张 GPU 计算不同的输出特征。
- Row Parallel：每张 GPU 共同计算相同输出特征的不同贡献。

## Linear TP 计算示例

[tensor_parallel.py](../code/mp/tensor_parallel.py) 是一个简单的 Linear TP 计算示例，实现了上述例子的 Column Parallel 和 Row Parallel 计算。

## 以 mini-sglang 为例讲解推理服务中的 TP 实现

要实现 TP 计算，首先要拆权重，即将模型权重拆分到不同的 GPU 上；其次是拆计算，即输入如何拆分到不同的 GPU 上计算，不同 GPU 上的部分计算结果如何合并成完整的计算结果。本小节将以 mini-sglang 中的 Qwen3-0.6B 模型为例，讲解真实的推理服务中，TP 计算是如何实现的？

### 权重如何切分

在开启 TP 的情况下，模型的权重在模型初始化的过程中就切分到不同的 GPU 上。引擎会根据传入的 tp-size 的大小来初始化对应数量的进程，每个进程执行相似的权重加载逻辑和计算逻辑来实现 TP 计算。

```python
@dataclass(frozen=True)
class DistributedInfo:  # should not export from here
    rank: int   # 编号，一般为 0 到 tp_size - 1
    size: int   # tp size

    def is_primary(self) -> bool:
        return self.rank == 0
```

rank 也即理解为一组 TP 计算的 GPU 组中的 GPU 编号。若 tp size 为 4，那么启动 4 个进程管理 4 块 GPU，其 rank 值为 0 到 3，通过进程并行的方式实现 TP 的计算。因为 TP 计算使得每块 GPU 上计算的结果都是不完整的，需要将参与 TP 计算的 GPU 组中每块 GPU 上的计算结果与组内的其他 GPU 上的结算结果进行同步，一般通过广播的形式，使得每块 GPU 上都获取到组内其他 GPU 上的计算结果，这样参与 TP 计算的每块 GPU 最终通过广播的形式都获取到了完整的计算结果。最后，一般将 rank = 0 的 GPU 将最终的计算结果以某种方式传递出去。

```python
# server_args.tp_info is DistributedInfo 类实例
world_size = server_args.tp_info.size
for i in range(world_size):
    new_args = replace(
        server_args,
        # 更新每个进程的 rank
        tp_info=DistributedInfo(i, world_size),
    )
    mp.Process(
        target=_run_scheduler,
        args=(new_args, ack_queue),
        daemon=False,
        name=f"minisgl-TP{i}-scheduler",
    ).start()
```

根据 tp size 启动对应的进程后，每个进程在初始化过程中会加载模型权重，加载过程中以某种方式只加载部分权重参数到自己进程所管理的 GPU 上。

```python
# engine.py __init__
set_rope_device(self.device)
with torch.device("meta"), torch_dtype(config.dtype):
    self.model = create_model(config.model_config)
self.model.load_state_dict(self._load_weight_state_dict(config))
```