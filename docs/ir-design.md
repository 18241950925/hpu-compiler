# HPU 编译器 IR 规范

本文给出首版方言的类型、操作、降级边界和评审样例。`mlir` 代码块使用 MLIR 通用操作语法，便于在方言实现前检查语法和 SSA 结构。`text` 代码块中的下标、循环和数学运算用来说明降级结果。首批可执行路径是 CKKS 三节点图和独立 NTT 内核；其余方案的例子约束后续实现的语义。[整体架构、工具接口和交付边界](architecture.md)

## 1. 密文方案层 hpufhe

模块内的 `hpufhe.context` 是具名不可变符号。它保存方案、环维数 N、有序数据素数 Q、固定特殊素数 P、变换根、顶层 digit 分组和算法版本。BFV/BGV 还声明明文模数 t；BFV 另有逐层辅助基。层级以活动 Q 的**个数** L 表示，活动基总是 `Q[0:L]`。L=1 为最低层，V1 的 chain index 在导出时根据上下文映射。模数位置是数学身份，HPU 的 MOD_ID 在目标合法化时才分配。

| 表示 | 必备信息 | 校验和推导 |
| --- | --- | --- |
| 密文 `ct` | 上下文符号、密钥家族、L、分量数；CKKS 带正有限 f64 scale，BGV 带可逆的模 t correction factor，BFV 无此字段 | 方案和密文运算域由上下文决定。首版 CKKS/BGV 的方案边界采用 NTT 域，BFV 采用系数域。可在多项式层显式变换 |
| 明文 `pt` | 上下文、编码形态；CKKS 另需层级和 scale，准备为特定层级的明文记录该层及域 | 类型检查按消费操作选择正确明文语义。例如 BFV 加明文所需的缩放与乘明文的提升分别处理 |
| 评估密钥 `key` | 上下文、密钥家族、用途、算法版本；Galois key 另带元素 | `relin` 表示从该家族的 s² 到 s。上下文确定 Q/P、根、原始 digit 索引；绑定时核对 key 描述符。密钥字节由具名函数参数提供 |
| 输出 | 有序函数返回值和各自唯一的导出名 | 只有导出根可被外部观察。元数据视图和底层值可共享系数存储；多个逻辑结果保留各自元数据 |

所有操作产生新的不可变 SSA 值。阶段边界运行局部类型检查、上下文符号解析和整函数 verifier。上下文中的 Q/P 素数互异，根满足 `ψ^N = −1 mod q` 和 `ψ^(2N) = 1 mod q`，N 是二次幂。Hybrid 分组连续、非空、完整覆盖顶层 Q；P 的乘积大于最大组乘积。降层时截断顶层分组、跳过空组，保留原始 key 索引与固定 P。模数表容量、参数槽数等与目标相关的限制延后检查。[Hybrid KeySwitch 数学约定](../../inline-asm/doc/architecture/HPU_HYBRID_KEYSWITCH.md)

| 操作 | 首版语义 |
| --- | --- |
| `add / sub` | 二元密文要求相同上下文、密钥家族、L 和兼容的分量数。首版 CKKS 上层接口要求 scale 数值相等；需要修改解释比例时显式使用 `set_scale`。BGV 在因子不同时生成系数平衡步骤 |
| `multiply` | 首个实现接收两个二分量密文、产生三分量。CKKS scale 按 binary64 相乘，BGV 输出因子为两个输入因子之积模 t，BFV 采用本方案的缩放与基转换。重线性化由独立操作表达 |
| `relinearize` | 三分量及匹配的 relin key → 同上下文、同 L、同方案元数据的二分量密文 |
| `rescale` | CKKS，L≥2。对各分量做除末模数的就近舍入，输出 L−1；scale 除以该模数。首版允许二或三分量 |
| `mod_switch` | 显式指定相邻目标层。BFV 用舍入除末模数，BGV 用模 t 修正并更新输出因子。两者保留分量数 |
| `set_scale` | CKKS 元数据视图，共享输入系数；scale 必须正、有限且在活动基允许的范围内。此操作不会对多项式执行乘法或舍入 |

结果类型由操作推导；文本显式提供的类型须与推导结果一致。浮点计算采用 IEEE binary64 最近偶数舍入，scale 运算结果还须通过活动模数位宽检查。未实现的操作在指定流水线中给出操作名和阶段错误，不隐式插入密文管理操作。

### CKKS 应用输入

下例的 Q、P、两个 digit 和 N 取自基线的 `ckks_n8192_d2` 参数组合。根按 Q 后接 P 排列，分别取对应素数下最小的正本原 2N 次根。两个输入的 scale 均为 2³⁵。三个中间结果的 scale 依次为 2⁷⁰、2⁷⁰ 和 `binary64(2⁷⁰ / 2147205121)`，最后一个类型有三个活动 Q。样例中的 `A` 是绑定时使用的同一密钥家族。

```mlir
!input = !hpufhe.ct<@ck, "A", 4, 2, 3.4359738368e10>
!prod  = !hpufhe.ct<@ck, "A", 4, 3, 1.1805916207174113e21>
!relin = !hpufhe.ct<@ck, "A", 4, 2, 1.1805916207174113e21>
!out   = !hpufhe.ct<@ck, "A", 3, 2, 5.498271260491332e11>
!key   = !hpufhe.key<@ck, "A", "relin", "hybrid-rns-v1">
module {
  "hpufhe.context"() {
    sym_name = "ck", scheme = "ckks", degree = 8192 : i64,
    q = array<i64: 2146713601, 2146959361, 2147074049, 2147205121>,
    p = array<i64: 2147352577, 2146418689, 2146336769>,
    roots = array<i64: 21619, 170004, 349502, 118713, 44302, 151114, 129103>,
    digit_sizes = array<i64: 2, 2>, keyswitch = "hybrid-rns-v1"
  } : () -> ()
  func.func @chain(%x: !input {hpufhe.bind_name = "x"},
                   %y: !input {hpufhe.bind_name = "y"},
                   %rk: !key {hpufhe.bind_name = "rk"})
      -> (!out {hpufhe.export_name = "result"}) {
    %m = "hpufhe.multiply"(%x, %y) : (!input, !input) -> !prod
    %r = "hpufhe.relinearize"(%m, %rk) : (!prod, !key) -> !relin
    %z = "hpufhe.rescale"(%r) : (!relin) -> !out
    return %z : !out
  }
}
```

## 2. 多项式层 hpupoly

`hpupoly.ring` 声明 N、有序模数表及每个可变换模数的本原根。数学环为 `Z_q[X]/(X^N+1)`。`!hpupoly.rns<@ring, [i…], domain>` 是特定有序基上的一个环元素，类型中的索引引用模数表；单 limb 是该类型的单元素基实例。用于模 t 的辅助系数运算只要求模环，加 NTT 时才要求存在已声明的合法根。NTT 值的数学第 k 项约定为在 `ψ^(2k+1)` 处取值，逆变换恢复系数。不同根的 NTT 值在类型检查和变换消除时也须区分；另选根采用不同的环描述符。机器实际以什么顺序存储 k 由下一层决定。

| 操作 | 输入和结果 | 合法性或效果 |
| --- | --- | --- |
| `select_limbs / assemble` | 保序抽取子基；把同域、同环的单 limb 按指定顺序组成有序基 | 检查 limb 身份、唯一性和次序；抽取一个 limb 不执行除法 |
| `add / sub / mul_pointwise` | 同环同基同域逐项运算 | 密文的环乘法在 NTT 域展开为逐点乘；系数域逐项乘仅表示对应位置相乘 |
| `ntt / intt`、`automorphism` | 系数 ↔ 规范化 NTT；自同构定义为 `X ↦ X^g`，g 在模 2N 下可逆 | 正逆消除要求同环、同基、同根及匹配的归一化；自同构保留 g，供目标选择重排或改根实现 |
| `extend_basis` | 系数域，从有序子基扩到目标基；模式为 `canonical` 或 `unreduced_crt` | 前者取标准 CRT 代表元，后者用下面的未整体约减 CRT 和。原基上的 residue 相同，新增 limb 上的结果可不同 |
| `divide_round / divide_mod_t` | 系数域，按指定的被丢弃基乘积 D 执行除降，输出保留基 | `divide_round` 在整个 D 上舍入一次；`divide_mod_t` 用模 t 修正。两者均要求 D 在各保留模数下可逆，后者还要求 D 在 t 下可逆 |

方案降级将密文拆为有序的多项式分量。外部参数用唯一的 `bind_name` 标识；MLIR 打印器可自由重命名 SSA 值。函数参数的密文分量和 key 分片转换为类型化的多项式输入，绑定清单保留“源参数、原 digit、分量、limb”关系；函数返回值同样携带重组密文所需的元数据。密钥内容继续来自外部只读绑定。常量按数学身份去重，含根、方向及归一化的常量须完整比较身份。

### 三节点图的数学展开

以下每个变量为不可变值。`Q'` 表示活动 Q 去掉最后一项；`Q ∥ P` 表示有序拼接。分量乘积和密钥乘加均在 NTT 域，跨模数的基转换在系数域。下表可用来逐阶段核对上例的每个导出 limb。

| 上层操作 | 多项式程序 | 结果 |
| --- | --- | --- |
| `%m = multiply(x,y)` | 对活动 Q 上的每个 limb 计算 `m0=x0*y0`，`m1=x0*y1+x1*y0`，`m2=x1*y1` | 三个 Q 基 NTT 多项式 |
| `%r = relinearize(m,rk)` | `v=intt(m2)`。对原 digit d 的活动分组 G 抽取 v 的 limb，以 `unreduced_crt` 扩到 Q ∥ P，再 NTT。对 j=0,1，分别累加 `acc[j] += ntt(extended[d]) * rk[d,j]`。取 `k[j]=ntt(divide_round(intt(acc[j]), D=prod(P)))`，得 `r[j]=m[j]+k[j]` | 两个 Q 基 NTT 多项式，scale 保持 2⁷⁰ |
| `%z = rescale(r)` | 对 j=0,1 取 `z[j]=ntt(divide_round(intt(r[j]), D=q_last))`，结果基为 Q'；把更新后的 scale 写入输出签名 | 两个 Q' 基 NTT 多项式，共六个导出 limb |

对一组 G，令 `H=prod(G)`、`H_i=H/q_i`。`unreduced_crt` 对新增模数 m 输出 `Σ ((x_i * inv(H_i,q_i)) mod q_i) * H_i mod m`。和式在扩基前保留全部倍数 H，原组内直接使用对应 residue。例如 G=(3,5)、residue=(1,2) 时和为 10+12=22，标准代表元为 7；扩到模 7 分别得到 1 和 0。这个小算术例子可以独立检出错误的基转换折叠。

对正奇数 D，`divide_round` 令 `r=x mod D` 取 [0,D)，以 r 或 r−D 作中心代表元，再将差除以 D。以 `x=7,D=15` 及 `x=8,D=15` 为例，商分别为 0 和 1。多 P 共用这个舍入点，逐素数消去只能实现同一商。在 Q4 的例子中，顶层两组分别是 [0,1] 和 [2,3]；若在 Q3 重做 KeySwitch，第二组裁剪为 [2] 且仍读取原 key 索引 1。[数学参考和 HPU 分解](../../inline-asm/doc/architecture/HPU_HYBRID_KEYSWITCH.md)

### 算子开发者的独立入口

这段程序只声明一个数学环和一个系数多项式输入，复用相同的指令选择和资源规划。独立参考可取输入 `X`，数学 NTT 输出第 k 项必须为 `ψ^(2k+1) mod q`；反变换后仅系数 1 为一。常量多项式和全零输入不足以检测顺序错误。

```mlir
!coeff = !hpupoly.rns<@r, [0], "coeff">
!eval  = !hpupoly.rns<@r, [0], "ntt">
module {
  "hpupoly.ring"() {sym_name = "r", degree = 8192 : i64,
    moduli = array<i64: 2146713601>, roots = array<i64: 21619>} : () -> ()
  func.func @forward(%x: !coeff {hpupoly.bind_name = "x"})
      -> (!eval {hpupoly.export_name = "spectrum"}) {
    %y = "hpupoly.ntt"(%x) : (!coeff) -> !eval
    return %y : !eval
  }
}
```

## 3. HPU 目标层与资源规划

一个 `hpu` 方言包含虚拟和已分配两种合法阶段。目标配置固定 ISA、在线 PMUL 能力、NTT 数据 ABI、模板 K、模表保留行数 R 和可用 DDR 窗口。目标基本单位为 uint32 residue，1 line 为 64 个 word。目标检查器接受 128…65536 的二次幂 N、合法的模数上下文和可编码的 stage。模数选择由虚拟算术的显式属性驱动，具体 `PMODLD` 位置在调度之后确定。

| | 虚拟阶段 | 已分配阶段 |
| --- | --- | --- |
| 值与存储 | SSA 对象携带实际长度、模数、目标布局和用途。只读绑定、输出和临时值有独立身份。模板同时记录 N、q、根、方向、stage 或 pre/post 角色及 K | 固定顺序的命令块；每个操作数已绑定 0…63 对象号，每条 DMA 有可解析的 allocation、行偏移、行数和属性。回放可重建各时刻的 bank 和区间 |
| 指令选择 | 逐点算术、在线因子乘、NTT/INTT stage 是目标操作。NTT stage 与 PMAC 标记硬件读写同一逻辑槽的要求，在 SSA 上仍产生新值 | 选择具体 opcode、对象或立即数模式、活动模数、DLOAD mask/MOD/CP、DSTORE REL/CP、PFREE 和 PSYNC；完成全部重定位才编码 |
| 变换合法性 | 外部只读输入可多次消费。对已证明同一版本的相同区域允许读复用；逻辑输出和有别名的写入构成可观察边界 | `MemoryEffectOpInterface` 描述 DDR、对象表、当前模上下文及同步状态的读写。已分配流水线仅允许保序编码与重定位；回放器检查悬空槽引用和资源冲突，阶段 verifier 拒绝未解析对象 |

对要求同槽的操作，旧 SSA 值若仍有其他消费者，可先安排那些消费者，或生成等值副本再执行破坏性更新。副本的 cost 进入调度报告。每次读取以输入或最后一次支配写入为版本；发生区间重叠且无法证明值相等时保留顺序。输出根和输入快照可共用逻辑值，物理复用仍需满足所有读写的生命周期。[MLIR 操作定义](https://mlir.llvm.org/docs/DefiningDialects/Operations/) · [副作用与可推测性](https://mlir.llvm.org/docs/Rationale/SideEffectsAndSpeculation/)

在上面的 CKKS 图中，可沿 `result/c0/q0` 回溯目标操作。`m0[q0]` 由输入 x、y 的第 0 分量逐点 PMUL 产生。重线性化时，第一个 digit 的提升结果与 `rk[0,0,q0]` 逐点 PMUL 初始化累加值，第二个 digit 与 `rk[1,0,q0]` 通过 PMAC 累加。每次提升后的 NTT 结果还供 key 的第 1 分量读取，两个消费者共同决定其生命周期。消去 P 的步骤要读取 P 基上的余数，消去 q_last 的步骤还依赖 r[0] 的末 limb；只沿 q0 本地数据流调度会漏掉这两组依赖。最后一个正向 NTT 后才将 z[0,q0] 写到结果 span。其余五个导出 limb 按相同的类型和来源规则生成。

### 从数学 NTT 到最终命令

以独立内核的 q 为例，也适用于 CKKS 重线性化和 rescale 中的每个正变换。ABI 4 下，绑定器把自然序输入逐 limb 排成 `x_phys[j]=x[BR(j)]`；内部由降级跟踪布局。虚拟程序中间的 raw-stage 值记录方向、已完成的 stage 数及根，直到完整变换才可视作可用于逐点乘法的 canonical NTT 值。

```text
x0 = input(@x, coeff_br, q)
x1 = pmul_online(x0, template(q, psi, pre_br))
v  = x1
for s = 0 .. 12 inclusive:
    v = pntt_stage(v, template(q, psi, forward, s), s)
export(@spectrum, v, canonical_ntt_physical)
```

每张 stage 表和每张 pre/post 表都是两条 line 的 K=8 模板。在线 PMUL 以 BR 顺序的完整因子向量做精确打包，并逐元素展开检验。反变换按硬件 stage 顺序执行 PINTT，然后使用对应完整 post 因子（含 lazy-scale 修正、N 的逆与 inverse twist），得到 BR 系数。进出自然序的转换各在约定边界完成一次。已绑定的内部中间值无需返还 CPU。[NTT 数据 ABI 4](../../inline-asm/doc/reference/HPU_NTT_SOFTWARE_LAYOUT_ADAPTATION_20261024.md)

下面给出上述 NTT 内核的一种合法放置。表中区间均为 bank 内的 line，右端点不含；取空机、R=4、该 q 的 MOD_ID=0。为便于逐步回放，采用流式装入参数的原序候选。实际输入/输出 DDR 偏移由绑定清单给定。

| 命令或操作 | 状态变化 |
| --- | --- |
| DLOAD 模表到 p0，MOD=1、CP=0、mask=0x20；PMODLD 0 | 模表从 Bank 5 line 0 开始，保留区 [0,4)；选中 q |
| DLOAD 输入到 p1，128 line、mask=0x01；DLOAD pre 到 p2，2 line、mask=0x20、CP=1 | 输入进入 Bank 0 的 [0,128)，参数进入 Bank 5 的 [4,6) |
| PMUL p1,p1,p2，MODE=1；将 stage 0 模板重装到 p2 | 在线预乘复用 p1 的匹配长度目的。等上次参数使用完成后替换，模板保持只读 |
| PNTT p1,p2,0,0,0 | 旧 p1 在 Bank 0，新结果在 Bank 1 的 [0,128)。执行时两个区间同时有效，完成后 p1 指向 Bank 1 并回收旧区间 |
| 同样重装和执行 stage 1…12 | 每级先排除当前输入 bank，再按确定性规则选 bank。模板仍使用 p2；同一逻辑 p1 经历 13 次 stage |
| DSTORE p1 到输出，REL=1、CP=0；释放 p2 和 p0；PSYNC | 输出传输 128 line，成功后释放 p1。末尾同步，结果按 canonical NTT 布局读回 |

这段调度只含一次数据装入、一次数据写回、一次模表装入和 14 次模板装入。若模表实际装入 1 line，外部 DMA 的读写总量应为 `(128+128+1+14×2)×256 = 72,960 B`。实际长度与普通 bank 的向上取整容量分别统计。这个数字只描述表中内核，不代表整张 CKKS 图或其他调度的成本。

### 分配、回放及失败诊断

1. **确定调度候选。** 以导出根计算可达值和活跃区间，建立数据、别名、模上下文及屏障依赖。至少保留一个原拓扑序候选；优化候选可复用读取、转发中间结果和改变相互独立操作的次序。相同输入和目标须给出确定性结果。
2. **安排 DDR 与对象槽。** 只读值可从原 backing 重载，脏且仍活跃的值驱逐前须写回；最后一次读后可释放。临时 DDR 按不相交生命周期复用，导出区一直保留到外部读回。每个 DLOAD mask 只作用于本次装入，应用包策略中只有 `kind=twiddle` 的 DLOAD 设 CP=1，其余 DMA 的 CP=0。
3. **用真实 bank 模型判断可行性。** 普通 Bank 0…4 各 1024 line，保留 `C=128×next_pow2(ceil(actual_lines/128))` 的对齐连续区间。每个允许 bank 先取最低可行地址，再选持续读成本最小的 bank，并按该指令的 preference 循环次序打破并列。DLOAD 从 `obj%5` 起、普通新算术目的从 `dst%5` 起，PMAC 从旧累加 bank 的下一个起，NTT 从输入 bank 的下一个起并排除输入 bank。PMAC 读成本含旧目的，在线 PMUL 的两行模板只在启动时读取。默认 R=4 时 Bank 5 在保留区后共有 14 个共用参数槽，小对象从偶数行开始。目标模型也按配置 R 重算容量。
4. **提交与选择。** 回放覆盖 NTT/PMAC 的新旧区间共存、DLOAD 的原子替换、在途使用、DSTORE 成功后释放及窗口边界。运行失败的候选附上首条不可行命令及原因。对可行候选按最终 DMA 总字节、DMA 次数、指令数依次取最小，并列保留原序优先。最终选定程序再从空机独立回放，编码器只接收检查通过的已分配程序。

| 反例 | 期望结果与诊断位置 |
| --- | --- |
| N=65536，五个普通 bank 各驻留一个 1024-line 对象，对其中一个做 NTT | 还有空逻辑槽，stage 仍需要另一个完整 bank。规划器可驱逐无关值后重试；固定命令回放须指出 stage、输入 bank 和瞬时申请的 1024 line |
| mask 只允许某普通 bank，两个空闲的 128-line 单元互不相邻，DLOAD 申请 129 line | 需要 256-line 对齐连续区间。诊断列出 mask、实际/保留长度和占用区间 |
| R=4，已有 13 张 stage 表和 1 张 pre 表同时驻留，再以 mask=0x20 装入 post 表 | Bank 5 小对象区已满。规划器可释放已用模板或延后装入；固定命令诊断指出 2-line 请求及占用槽 |
| DSTORE 使用 REL=1，下一条命令仍引用已释放的同一槽；或 PMODLD 切换到错误 limb | 已分配阶段回放指出违反的对象生命周期或期望模上下文、源节点和命令序号 |

具体 opcode 的读成本、替换语义、R 范围和 DMA 编码以基线版本的手册为依据。[Bank 分配规则](../../inline-asm/doc/reference/HPU_BANK_ALLOCATION_GUIDE.md) · [HPU ISA](../../inline-asm/doc/reference/HPU_PROGRAMMING_MANUAL.md)

## 4. 用 BFV 和 BGV 反查抽象

| 情形 | 必须保留的语义 | 应当抓住的错误 |
| --- | --- | --- |
| BFV 相邻降层 | 对系数域密文逐分量执行 `divide_round(D=q_last)`。例如 x=q_last−1 时，舍入后的系数为 1 | 用 `select_limbs` 代替除降会保留旧 residue；多项式差分应在该 limb 报错。最低层继续降层在密文 verifier 即失败 |
| BFV 原始密文乘法 | 首版设计按层描述 B、m_sk、t 及比较消除版 BEHZ 所需的常量。基的身份来自该层上下文；乘积与后续重线性化各有结果类型 | 使用上一层 B 或缺 m_sk 应在算法展开时拒绝，附当前层和所需辅助模数。不得用一个固定辅助 limb 个数猜测所有层 |
| BGV 加法，t=65537，输入因子 1 和 2 | 选择可逆平衡倍数 a、b 使 `a·f_left ≡ b·f_right (mod t)`。此例取 a=2、b=1，计算 `2·left+right`，输出因子 2。一般情况使用基线 modified-SEAL 的确定性平衡选择以便逐字对拍 | 只更改标签会改变解密语义。用不同因子的非零输入同时检查系数和因子；不可逆输入因子在类型检查阶段拒绝 |
| BGV 降层及 Hybrid ModDown | D 分别为 q_last 或固定 P 乘积。取 r=x mod D，u=−r·D⁻¹ mod t（两者取标准非负代表元），在保留基上计算 `(x−r−D·u)/D`。BGV 方案降层另将因子更新为 `f·q_last⁻¹ mod t`；重线性化保留原密文因子 | 用 CKKS 的中心舍入代换时，模 t 参考应失败。测试 r=0、r=D−1 及多 P；区分外部密文层级变化和内部消去 P |

BFV 的 Q/P 位宽、逐层辅助基，以及 BGV 的平衡算法属于选定软件与硬件 profile；符号化和转换时保留准确参数。可先为这些条件建立类型及多项式级测试，再分别接入后端。[BFV 集成说明](../../inline-asm/doc/architecture/HPU_SEAL_INTEGRATION.md) · [BGV 平衡算法](../../inline-asm/src/scheme/bgv/basic_arithmetic.cpp) · [Hybrid 模 t 修正](../../inline-asm/doc/architecture/HPU_HYBRID_KEYSWITCH.md)

## 5. 实现时的回归入口

- **方言及 pass 测试**。每层文本 IR 做解析、打印、再解析；逐 pass 比较合法操作集合及类型。非法密钥家族、同基不同根、最低层 rescale、错误结果 scale、残留虚拟槽均应在对应阶段得到带源位置的诊断。绑定另测输入 limb 次序、密钥 digit 分组及数据长度不符。
- **数学及布局差分**。用独立大整数 CRT 检查扩基和两种除降，用独立负循环卷积检查 `ntt → mul_pointwise → intt`；加入不对称系数，检出重复 BR 和逆变换漏掉归一化。测试多 P 一次舍入，并检查 Q3 截断组保留原 key 索引。
- **资源与交付**。用上表的六步 NTT 回放检查 13 个 stage、14 次模板装入和实际传输字节。再用 CKKS 三节点图及显式中间导出对照优化前后结果、初始镜像、黄金数据隔离和 V1 包校验。把主机模型和硬件执行结果放在各自的验证字段。[端到端验收条件](architecture.md)
