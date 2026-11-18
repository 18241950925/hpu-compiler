# HPU 编译器架构

本设计面向两类使用者。应用开发者编写带有明确方案和参数的 CKKS、BFV 或 BGV 计算。算子开发者可以直接提交 RNS 多项式内核，例如给定环上的一次负循环 NTT。两种输入经过相同的目标合法化、资源分配和编码流程。本文定义首版接口和验收条件，方言、工具及流水线均处于设计阶段。[IR 规范与逐层算例](ir-design.md)

## 产品与目标契约

首个端到端用例是两个 CKKS 密文相乘，再依次显式执行重线性化和 rescale。编译期已知环维数、确切的模数与根、有序的活动基、密钥分组、输入类型和导出结果。密文系数和评估密钥内容在生成应用包时绑定。由此可以在没有加密样本的情况下编译和检查一张图，也可以给同一份静态程序绑定不同的合规数据。输入元数据改变时按新签名重新编译。

| 契约 | 首版决定 | 对外可观察结果 |
| --- | --- | --- |
| 构图 | 文本 MLIR 和调用同一组类型及 builder 的 C++ 接口；单入口、静态形状、无数据依赖控制流。函数参数声明输入，命名的函数返回值确定导出根 | 显式保留分支、多输出和共享值；CKKS 重线性化、rescale 与 scale 视图由程序指定 |
| 硬件 | 目标描述包含 `hpu-objects64-v1.2`、在线 PMUL MODE=1 能力、模表保留行数、K=8 参数模板及 NTT 数据 ABI 4 | 选定目标后能判定指令、布局、容量是否合法。只给 ISA 名无法确认在线 PMUL 能力 |
| 交付 | 延续 HPU application package schema V1、DMA 清单和目标侧 C 入口 | IT 可用既有校验器和装载流程。目标工具链编译 C，RTL 或板端读回由执行方记录 |
| 首批验证 | CKKS 贯通、独立 NTT 内核贯通；BFV 和 BGV 用各自的降层及元数据规则反查表达能力 | 设计覆盖的算子、实现可编译的算子、已在硬件执行的算子分别记录 |

目标基线取自 `inline-asm` 提交 `6375da38ea34e7543ae3b12ae5dabb6c81633ce0`。下文跨仓链接按两个仓库相邻检出组织。接口兼容的依据是版本化的 ISA、数据 ABI 和包格式。旧仓库的前端、IR、分配器以及 SEAL C++ 类型没有进入新编译器的模块接口。[硬件编程手册](../../inline-asm/doc/reference/HPU_PROGRAMMING_MANUAL.md) · [数据布局修订](../../inline-asm/doc/reference/HPU_NTT_SOFTWARE_LAYOUT_ADAPTATION_20261024.md) · [应用包 V1](../../inline-asm/doc/delivery/HPU_APPLICATION_PACKAGE_V1.md)

## 为什么设置这三层

旧后端擅长把已选定的目标操作放进有限的片上空间。它的 `OperatorProgram::Operation` 和 `VirtualInstruction` 都携带硬件指令，前者还可绑定 DMA。对资源调度，这些信息足够具体；对算法变换，完整 NTT 的根、基转换选用的 CRT 代表元、密文分量的含义都需要从指令序列反推。新设计让每项语义一直保留到最后一个需要它的阶段。[旧算子表示](../../inline-asm/include/hpu/compiler/operator_resources.hpp) · [旧资源表示](../../inline-asm/include/hpu/compiler/resource_ir.hpp)

HEIR 的硬件后端指南将多项式、模算术和 RNS 作为接入点。这里保留相同抽象尺度，并为目标硬件定义独立方言。采用现有方言前应逐操作比较结果语义。例如 HEIR 文档中 BFV 模式的 `bgv.modulus_switch` 是空操作，本项目 BFV 的相邻降层会对系数做除法及舍入。首版以独立 MLIR 项目构建，HEIR 作为语义对照。F1 的工作说明，在显式管理片上存储的 FHE 加速器中，访存规划值得成为可独立测量的编译阶段。[HEIR 后端设计](https://heir.dev/docs/guides/new_backend/) · [HEIR 的 BFV/BGV 语义](https://heir.dev/docs/dialects/bgv/) · [F1 原始论文](https://arxiv.org/abs/2109.05371)

## 编译主线

```mermaid
flowchart TD
    A["C++ builder 或密文 MLIR"] --> F["hpufhe · 方案操作和元数据"]
    F -->|展开方案算法| P["hpupoly · 数学域中的 RNS 和多项式"]
    K["多项式内核 MLIR"] --> P
    P -->|选择指令和数据布局| V["hpu · 虚拟对象程序"]
    T["目标描述"] --> V
    V -->|调度、活跃性、对象槽及 DDR 分配| M["hpu · 已分配命令"]
    T --> M
    M -->|静态回放、编码和重定位| E["指令流、内存计划、绑定清单"]
    E --> B["绑定实际输入并生成初始镜像"]
    D["输入、明文和评估密钥"] --> B
    B --> X["指令模型验证"]
    O["独立数学参考"] --> X
    X --> W["严格交付：写包及校验"]
```

每个阶段接受可打印的类型化输入；完整降级后由 conversion target 拒绝残留的上层操作。首版使用 MLIR 的 `builtin.module`、`func.func` 和单基本块 SSA。保留源操作位置和稳定的应用节点 ID，展开或合并操作时保留来源集合；这样同一条 DMA 能同时关联资源报告与原应用节点。通用 CSE、消死代码只对满足相应副作用和可推测性条件的操作开放。[MLIR Dialect Conversion](https://mlir.llvm.org/docs/DialectConversion/) · [MLIR 副作用模型](https://mlir.llvm.org/docs/Rationale/SideEffectsAndSpeculation/)

| 模块 | 输入 → 输出 | 负责的决定 |
| --- | --- | --- |
| 前端与方案检查 | 静态上下文、参数、返回值 → 已校验的 `hpufhe` | 检查密钥家族、层级、分量、scale 或 correction factor，推导结果类型。算法团队在此定义方案行为 |
| 数学降级 | `hpufhe` → `hpupoly`，多项式入口直接进入本层 | 选择方案指定的 KeySwitch、基转换和舍入过程；保留共享的变换、常量与有序 limb 关系 |
| 指令选择 | `hpupoly`、目标描述 → 虚拟 `hpu` 程序 | 展开 stage 与 pre/post，选择物理布局、指令变体及模板，生成常量和对外部数据的符号引用 |
| 调度与资源规划 | 虚拟程序、导出根和目标容量 → 已分配 `hpu` 程序及资源报告 | 分配物理对象号，安排加载、写回、spill/reload 和 scratch 复用，按目标规则预测 bank；输出带位置的不可行诊断 |
| 编码与重定位 | 通过回放的命令序列 → 指令字、逐条 DMA span、DDR 布局和输入输出签名 | 生成确定结果，保留命令到源节点的映射。涉及 CPU 寄存器的 DMA sideband 与指令同序 |
| 绑定与交付 | 编译结果、实际输入、参考结果 → 镜像、验证报告和 V1 包 | 核对签名、布局和内容长度，执行参考对拍、写入并复读校验。SEAL 依赖限于数据适配与独立参考 |

### 库和工具的接口

- **编译**。`compile(module, target, options)` 返回逻辑上不可变的编译产物。产物包含指令字、重定位后的 DMA 记录、有序内存分配、静态常量、符号绑定需求、输出的类型和物理位置，以及源节点映射。验证用的主机侧附件保留原始方案图和带节点边界的多项式展开，供独立参考与多项式解释器读取。资源成本独立于这次选择的输入样本。错误定位到源位置、阶段及期望约束。
- **绑定**。`bind(artifact, inputs)` 返回一次运行的初始镜像。绑定以参数名匹配，并检查上下文、密钥家族和用途、活动 Q、固定 P、digit 索引、布局、分量及方案元数据。绑定依据声明的外部布局做明确的边界转换。密钥家族来自可信的输入配对信息；同参数下的两个随机密钥家族无法仅凭密文系数区分。重复绑定分别持有自己的镜像。
- **验证和打包**。`verify(boundArtifact, reference)` 在主机上将方案节点的多项式展开结果及元数据与独立 modified-SEAL 参考逐项比较，再用指令模型回放最终指令及 DMA，逐字比较导出结果。验证用的节点快照留在主机，避免为观测中间值增加正式程序的写回。两次比较各有状态并定位首次不符的节点或指令和 limb。`writePackageV1(boundArtifact, verification, destination)` 核对报告与本次输入、编译产物的身份，严格交付须通过验证；先写临时目录，再按 V1 规则校验并发布到新路径。golden 来自独立参考，执行镜像中 output、workspace 初值为零。解密测试所用秘密密钥仅由测试夹具持有。
- **工具**。`hpu-opt` 读取文本 MLIR，可独立运行检查、降级、打印各阶段 IR。`hpu-compile` 驱动相同的 pass，编译模式接收静态程序和目标配置；应用包模式额外接收数据及参考适配器。直接的多项式内核可输出指令及绑定清单，以环算术参考进行验证；CKKS 应用走 V1 包兼容验收。两个工具共享同一方言注册表和流水线构造函数。

### V1 包的可观察接口

包生成器从编译结果一次性序列化 `program/`、`memory/`、`metadata/`、`golden/`、`oracle/` 和 `provenance/`。`package.json`、15 列 DMA 清单、两种目标侧 C 入口及 golden limb 的位置遵循原 schema。内存以 256 B 为行、每行 64 个小端 uint32；传给 CPU wrapper 的偏移与长度以行为单位。每条命令从已分配程序取一次对象号、span 和 CP，编码、CSV 与 wrapper 共用同一个值。额外的源位置信息放在编译诊断中。

DMA 的归属随编译保留。普通展开操作继承所属应用节点；共用的模表加载归入 V1 的 `$application`。跨节点共享读取归给首次实际消费它的节点，重载归给触发重载的节点，完整来源集合进入资源报告。结构相同但具名不同的输出可以指向同一个结果，清单按物理 limb 生成一份 golden，同时保留逻辑导出名。CKKS/BGV 的密文结果以 canonical NTT physical 表示，BFV 以 BR 系数表示。静态包校验检查 encoding、span、文件长度和引用，功能对拍另行记录；硬件通过状态只能由实际目标执行填写。[V1 清单和验证语义](../../inline-asm/doc/delivery/HPU_APPLICATION_PACKAGE_V1.md)

## 验收顺序

| 阶段 | 证据 | 通过条件 |
| --- | --- | --- |
| 设计评审 | CKKS 逐层展开、独立 NTT、BFV/BGV 反例和失败诊断 | 从类型及参数能推算每个结果；只看目标 IR 即可静态回放对象与 DDR。反例和数值样例见 IR 规范 |
| 独立内核 | 单 limb 的正变换、逆变换、往返及 NTT 域乘法再逆变换 | 分别与独立 NTT、负循环卷积比较；检查自然序/BR 边界、stage 数和模板完整展开，包括非对称输入 |
| CKKS 贯通 | 固定 N=8192、Q4、两 digit、相同输入及评估密钥的三节点图 | 数学参考核对每个节点及元数据，主机指令模型逐字比较导出密文，全槽解码最大绝对误差在指定夹具阈值内（本夹具取 `1e-2`），既有 `hpu_validate_package` 接受新包 |
| 资源与优化 | 原序基线与候选调度使用一致的目标、静态参数、输入、输出和 golden | 分别汇报 DLOAD/DSTORE 字节及次数、spill/reload、指令数和片上峰值；专门触发瞬时占用、bank 碎片和参数槽竞争。不以字节数推算板端周期 |
| 三方案反查 | BFV 的真实舍入降层与逐层辅助基，BGV 的因子平衡和模 t 降基 | 类型或显式操作携带所需规则，错误变换被相应层拒绝；记录待贯通算子和真实运行范围 |

首轮开发可用已安装的 MLIR 22.0.0git；构建记录分别登记实际 LLVM 源码修订和已用工具版本。后续实现按“方言与检查 → 多项式入口和后端 → CKKS 降级 → 严格 V1 交付”推进。每一步都可用文本 IR 单独重现错误。[IR 规范与评审用例](ir-design.md)
