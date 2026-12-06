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

Column Parallel 也被称为按输出维度切，Row Parallel 也被称为按输入维度切。这需要结合 Liner 层中的权重的 shape 来理解。对于 [torch.nn.Linear(in_features, out_features, bias)](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Linear.html)，其内部至少有一个参数（即 tensor） weight，若传入的 `bias=True`，则还会有一个 bias 参数。weight 这个 tensor 的 shape 为 `(out_features, in_features)`，Linear 的矩阵计算公式为：$`y=xW^T+b`$，其中 $x$ 的 shape 为 `(*, in_feature)`。根据 Linear 的计算公式，weight 在计算时，需要先进行转置，转置后 shape 变为 `(in_features, out_features)`，此时我们就可以对应到 “Column Parallel 也被称为按输出维度(out_features)切，Row Parallel 也被称为按输入维度切(in_features)”。又因为 weight 的实际 shape 为 `(out_features, in_features)`，所以 Column Parallel 从 `dim 0` 切，Row Parallel 从 `dim 1` 切。下文的 [权重如何切分](#权重如何切分) 小节会讲到。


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

在开启 TP 的情况下，模型权重会在模型加载权重的过程中切分到不同的 GPU 上。引擎会根据传入的 tp-size 的大小来初始化对应数量的进程，每个进程执行相似的权重加载逻辑和计算逻辑来实现 TP 计算。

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

具体地，每个进程先创建模型结构实例，然后再加载模型权重文件。在 Qwen3 的模型结构定义中，模型权重的初始化形式如下，通过 `torch.empty` 进行权重的“占位符”，然后在 `with torch.device("meta")` 上下文管理器的包装下，在创建模型结构实例时，不会产生对应的真实权重，而是通过 `load_state_dict` 方法的调用执行 TP 场景下的权重加载。

```python
# layers/linear.py
class _LinearTPImpl(BaseOP):
    """Real implementation of a linear layer with tensor parallelism."""

    def __init__(
        self,
        full_isize: int,
        full_osize: int,
        local_isize: int,
        local_osize: int,
        has_bias: bool,
    ):
        self.full_input_size = full_isize
        self.full_output_size = full_osize
        self.local_input_size = local_isize
        self.local_output_size = local_osize
        self.weight = torch.empty(local_osize, local_isize)
        self.bias = torch.empty(local_osize) if has_bias else None
```

在 mini-sglang 中，model 以及 model 的子模块都直接或间接继承 `BaseOP` 类，可以查看 `models/qwen3.py`。`model.load_state_dict` 方法的调用，将切分好的模型权重（load_weight 方法中实现模型权重的 TP 切分）递归的赋值给 model 中的各个子模块。

几个编码细节在这里提一下:

- 通过类继承的方式，使得 `model.load_state_dict` 方法的调用能够通过 `self.__dict__` 的递归遍历，访问到 model 的所有属性，也即能够遍历到所有的权重属性。

- 将模型结构初始化和模型权重加载进行解耦分离，使得引擎能够方便的处理 TP、DP 等模型加载场景。

- 使用流式迭代器加载模型权重，降低 CPU 内存峰值。`load_weight` 返回的是一个 iterator。

```python
# layers/base.py
class BaseOP:
    ...

    def load_state_dict(
            self,
            state_dict: _STATE_DICT,
            *,
            prefix: str = "",
            _internal: bool = False,
        ) -> None:
        for name, param in self.__dict__.items():
            if name.startswith("_"):
                continue
            if isinstance(param, torch.Tensor):
                item = state_dict.pop(_concat_prefix(prefix, name))
                setattr(self, name, item)
            elif isinstance(param, BaseOP):
                param.load_state_dict(
                    state_dict, prefix=_concat_prefix(prefix, name), _internal=True
                )

# engine/engine.py
def _load_weight_state_dict(self, config: EngineConfig) -> Dict[str, torch.Tensor]:
    if config.use_dummy_weight:
        ...
    else:
        return {k: v.to(self.dtype) for k, v in load_weight(config.model_path, self.device)}

# models/weight.py
def load_weight(model_path: str, device: torch.device) -> Iterator[Tuple[str, torch.Tensor]]:
    ...
```

`load_weight` 方法会执行实际的模型权重 TP 切分。具体地，遍历每个模型权重文件，获取每个权重文件中存储的权重名（tensor name）和权重值（即 tensor），然后根据权重名调用 `_shard_tensor` 方法进行 tensor 的切分，只保留存储在该进程所管理的 GPU 显存上的部分 tensor。qwen3-0.6B 模型中 tensor name 如下所示：

```python
# qwen3-0.6B 模型权重名
lm_head.weight
model.embed_tokens.weight
model.layers.0.input_layernorm.weight
model.layers.0.mlp.down_proj.weight
model.layers.0.mlp.gate_proj.weight
model.layers.0.mlp.up_proj.weight
model.layers.0.post_attention_layernorm.weight
model.layers.0.self_attn.k_norm.weight
model.layers.0.self_attn.k_proj.weight
model.layers.0.self_attn.o_proj.weight
model.layers.0.self_attn.q_norm.weight
model.layers.0.self_attn.q_proj.weight
model.layers.0.self_attn.v_proj.weight
model.layers.1.input_layernorm.weight
model.layers.1.mlp.down_proj.weight
model.layers.1.mlp.gate_proj.weight
model.layers.1.mlp.up_proj.weight
model.layers.1.post_attention_layernorm.weight
model.layers.1.self_attn.k_norm.weight
model.layers.1.self_attn.k_proj.weight
model.layers.1.self_attn.o_proj.weight
model.layers.1.self_attn.q_norm.weight
model.layers.1.self_attn.q_proj.weight
model.layers.1.self_attn.v_proj.weight
...
```

`load_state_dict` 方法中使用通过 `state_dict.pop(_concat_prefix(prefix, name))` 匹配到模型权重名，然后调用 `setattr(self, name, item)` 设置 TP 切分后的模型权重。下面详细讲解一下 `load_weight` 方法，看看其是如何进行 TP 切分的。

```python
# models/weight.py:load_weight
for file in tqdm(files, desc="Loading weights", disable=not tp_info.is_primary()):
    with safetensors.safe_open(file, framework="pt", device=str(device)) as f:
        for name in f.keys():
            ...
            raw = f.get_tensor(name)
            name = name.removeprefix("language_model.")
            tensor = _shard_tensor(name, raw, tp_info.rank, tp_info.size, config.num_kv_heads)
            del raw

            if (info := _get_merge_info(name)) is None:
                out = (name, tensor)
            else:
                merged_key, slot, all_slots = info
                merge_buf.setdefault(merged_key, {})[slot] = tensor
                if not all(s in merge_buf[merged_key] for s in all_slots):
                    continue
                parts = [merge_buf[merged_key][s] for s in all_slots]
                del merge_buf[merged_key]
                out = (merged_key, torch.cat(parts, dim=0))
            ...
            yield out[0], out[1]
```

1. 依次处理每个模型文件，对于较大参数量的模型，会将模型权重拆分到多个文件进行保存。

2. 处理单个模型文件中的权重。
    
    如下遍历语句，在从磁盘中加载模型文件时，每遍历一个 (name, tensor) 时，会将 tensor 直接加载到该进程所管理的 GPU 上。
    ```python
    with safetensors.safe_open(file, framework="pt", device=str(device)) as f:
        for name in f.keys():
            ...
    ```

3. `_shard_tensor` 方法对加载的 raw tensor 进行分片。然后返回分片后的 tensor，`del raw` “删除” raw tensor。 分片方法的细节，下面展开介绍。

4. 将同一层相同模块中切片后的 `q_proj`、`k_proj`、`v_proj` 权重 concat 为 `qkv_proj`，`gate_proj`、`up_proj` concat 为 `gate_up_proj`。例如，将 `model.layers.0.self_attn.q_proj.weight`、`model.layers.0.self_attn.k_proj.weight`、`model.layers.0.self_attn.v_proj.weight` concat 为 `model.layers.0.self_attn.qkv_proj.weight`，将 `model.layers.0.mlp.gate_proj.weight`、`model.layers.0.mlp.up_proj.weight` concat 为 `model.layers.0.mlp.gate_up_proj.weight`。

    为什么这么做？通过将小矩阵乘法合并为一次大矩阵乘法，减少 kernel 的 launch，提高 GPU 的利用率。

    Q、K、V 的三次矩阵乘法合并为一次大矩阵乘法：

$$
Q=XW_q
$$

$$
K=XW_k
$$

$$
V=XW_v
$$

$$
XW_{qkv}=X[W_q\mid W_k\mid W_v]=[XW_q\mid XW_k\mid XW_v]
$$

---

```python
def _shard_tensor(key: str, value: torch.Tensor, r: int, n: int, num_kv_heads: int):
    """Extract rank r's shard from a single tensor. Returns a contiguous copy."""
    if any(key.count(sub) for sub in _SPLIT_DIM_0):
        is_kv_proj = any(key.count(sub) for sub in (".k_proj", ".v_proj"))
        if is_kv_proj and num_kv_heads is not None and num_kv_heads < n:
            # K/V 投影，且 KV head 数少于 TP 数：按 head 选择并复制 (GQA)
            head_dim = value.shape[0] // num_kv_heads
            head_idx = r * num_kv_heads // n
            return value[head_idx * head_dim : (head_idx + 1) * head_dim].clone()
        return value.chunk(n, dim=0)[r].clone()
    elif any(key.count(sub) for sub in _SPLIT_DIM_1):
        return value.chunk(n, dim=1)[r].clone()
    elif key.count("lm_head") or key.count("embed_tokens"):
        num_embeddings = value.shape[0]
        num_embeddings_per_partition = div_ceil(num_embeddings, n)
        vocab_start_idx = r * num_embeddings_per_partition
        vocab_end_idx = min((r + 1) * num_embeddings_per_partition, num_embeddings)
        return value[vocab_start_idx:vocab_end_idx, :].clone()
    else:
        return value
```

权重切分方式如下：

1. 如下类型进行 Column Parallel 切分；

    ```python
    _SPLIT_DIM_0 = [".q_proj", ".k_proj", ".v_proj", ".gate_proj", ".up_proj"]
    ```

    在 Column Parallel 切分情景下，还需要额外考虑 kv head 的数量少于 tp size 的情况，这种情况常对应于分组查询注意力机制（GQA）。举一个例子，kv head 的数量为 8，q head 数量为 16，每两个 q head 共用一个 kv head。若 tp size 为 16，每个 rank 上的 GPU 保存一个 q head 的权重，此时 kv head 数量小于 tp size，为了使得每个 rank 上的 q 都能和其对应部分的 kv 进行 attention 计算，需要将 kv head 切分并复制到 GPU 上。
    
    ```txt
    rank0 -> (q_0, kv_0),
    rank1 -> (q_1, kv_0),
    rank2 -> (q_2, kv_1),
    rank3 -> (q_3, kv_1),
    ...
    ...
    rank14 -> (q_14, kv_7),
    rank15 -> (q_15, kv_7),
    ```

2. 如下类型进行 Row Parallel 切分；

    ```python
    _SPLIT_DIM_1 = [".o_proj", ".down_proj"]
    ```

3. `lm_head` 或 `embed_tokens` 在 token 维度按 tp size 切分；

4. 不在上述情形的，不切分；

---

**为什么是按照上述方式进行权重的 TP 切分？**

TP 的目的是将模型权重拆分到多张GPU上，使得一张GPU放不下的模型权重可以通过拆分的方式在多张GPU上进行并行计算并协同得到结果，TP 切分需要保证矩阵计算的正确性，因此，模型中的哪个模块需要进行切分，怎样切分，需要从模型各子模块之间的推理逻辑依赖进行考虑。下面仍然以 mini-sglang 中的 Qwen3-0.6B 为例，从 input_ids 输入模型开始，说明为什么 TP 是按照上述逻辑切分权重。

Qwen3-0.6 的计算逻辑如下：
```python
VocabParallelEmbedding

DecoderLayer(28层)
    RMSNormFused

    Qwen3Attn(x)
        qkv_proj.forward(x)
        o = attn.forward(qkv)
        return o_proj.forward(o)

    RMSNormFused

    Qwen3MLP(x)
        gate_up = gate_up_proj.forward(x)
        y = act_fn(gate_up)
        return down_proj.forward(y)

RMSNormFused
```

---

**为什么 `lm_head` 或 `embed_tokens` 在 token 维度按 tp size 切分？**

模型的输入是 input_ids，第一步就是把 input_ids 转换为 embedding 矩阵。以 Qwen3-0.6B 和 Qwen3.8-2.4T-A95B 为例，Qwen3-0.6B 的 vocab_size 是 151,936，embedding_dim 是 1024，参数量约 155.6M，bfloat16 精度的话需要约 0.31GB 显存；Qwen3.8-2.4T-A95B 的 vocab_size 是 248,320，embedding_dim 是 8192，参数量约 2.034B，bfloat16 精度的话需要约 4.07GB 显存。若 embedding 权重不进行切片，则每张 GPU 上都要保存一份完整的 embedding 权重，模型越大，显存重复占用浪费就越多。

```python
# models/qwen3.py:Qwen3Model.forward
def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
    x = self.embed_tokens.forward(input_ids)
    ...

# layers/embeddings.py:VocabParallel.forward
def forward(self, x: torch.Tensor) -> torch.Tensor:
    from minisgl.kernel import indexing

    y = indexing(
        weights=self.weight,
        indices=x,
        vocab_range=self.vocab_range if self.tp_size > 1 else None,
    )

    return self._comm.all_reduce(y) if self.tp_size > 1 else y
```

模型的 embedding 权重的 shape 为 (vocab_size, embedding_dim)，embeding 的 TP 切分方式是按照 token 维度，也即 vocab_size 维度进行切分，每个 rank 上保留一个连续范围的 embedding，输入的 input_id 在各个 rank 上进行查找，若某个 rank 上没有查找到 token id，则返回全零值的 embedding，然后所有 rank 进行一次 all reduce 通信计算，这样所有的 rank 上都具备了输入 input_id 转换后的 embedding。

---

**选用 Column Parallel 和 Row Parallel 方式切分的依据是什么？**

以 Qwen3Attn 中的计算逻辑为例，解释为什么 [".q_proj", ".k_proj", ".v_proj"] 按照 Column Parallel 切分计算， [".o_proj"] 按照 Row Parallel 切分计算。

正如 ["理解 TP 实现原理"](#理解-tp-实现原理) 中解释的矩阵分块乘法的性质，q_proj、k_proj、v_proj 计算分别得到 q、k、v 的输入是完整未切分的输入，q_proj、k_proj、v_proj 按照 Colunm 进行了切分，因此经过计算后，得到的 q、k、v 是部分输出，即得到的 q、k、v 是按照输入维度切分的部分输出。q、k、v 进行 attention 公式计算后，得到的仍然是按照输入维度切分的部分输出。q、k、v attention 计算的结果还要进行一次 o_proj 变换，而此时的 o_proj 的输入是按照输入维度切分的后，因此 o_proj 按照 Row 进行切分后进行一次 all reduce，GPU组上的每块 GPU 就又获取到了相同的结果。这样先按照 Column 切分计算后的输出刚好适合做为按照 Row 切分的输入，在保证了计算正确性的同时，减少一次 GPU 间的通行。

同理，Qwen3MLP 中 gate_up_proj 和 down_proj 的切分逻辑也是相同的。

---

**为什么有些模块不切分？**

input_id 转换为 embedding 后，其 shape 为 (input_id_len, embedding_dim)，然后进入多层 DecoderLayer 计算。在 DecoderLayer 中，第一步先对输入进行一次 RMSNormFused 计算，因为 RMSNormFused 计算需要计算每个 input id 的 hidden 矩阵的均方根值，而均方根值的计算不利于利用矩阵分块乘法的特性，因此 TP 不切 RMSNormFused 模块中的权重。

其他在 TP 场景下不切分的模块和 RMSNormFused 模块逻辑相同。

---

