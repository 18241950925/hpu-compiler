# HPU 编译器

当前实现提供 `hpufhe` 方案方言、`hpupoly` 数学方言、`hpu` 目标方言及 C++ builder。独立 NTT 内核、CKKS 三节点图以及 BFV、BGV 的相邻层 `mod_switch` 共用指令选择、资源规划和主机回放流程。[架构规划](docs/architecture.md) · [IR 规范](docs/ir-design.md)

## 构建和运行

使用与 MLIR 安装匹配的 C/C++ 工具链。验证环境为 MLIR `22.0.0git`，LLVM 源码修订 `367e3889fabcc3dcd3ee2d664d652ab6ec26854b`，Conda GCC `13.4.0` 与 GNU binutils `2.45`。下面的命令使用规划环境中现有的安装路径。

```sh
cmake -S . -B build-mlir \
  -DMLIR_DIR="$HOME/fhe/mlir-install/lib/cmake/mlir" \
  -DCMAKE_PREFIX_PATH="$HOME/miniconda3" \
  -DCMAKE_C_COMPILER="$HOME/miniconda3/bin/x86_64-conda-linux-gnu-cc" \
  -DCMAKE_CXX_COMPILER="$HOME/miniconda3/bin/x86_64-conda-linux-gnu-c++" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-mlir --parallel
ctest --test-dir build-mlir --output-on-failure

build-mlir/hpu-opt --hpu-verify-program test/fhe/ckks-chain.mlir
build-mlir/hpu-opt --hpu-verify-program test/poly/ntt.mlir
```

`--hpu-verify-program` 在 MLIR 操作校验后检查模块的唯一入口、单基本块、方言层级、签名中的符号引用和命名。每个输入及导出都需要对应方言的 `bind_name` 或 `export_name`。C++ 调用方可以链接 `HPUIR`，通过 `hpu::registerDialects` 注册同一组方言，并用生成的 `Op::create` 接口构图。[C++ 构图示例](test/BuilderTest.cpp)

## 首轮文本约定

- `hpufhe.set_scale` 使用 `scale`（f64），`hpufhe.mod_switch` 使用 `target_level`（i64）。BFV/BGV 上下文及 `hpupoly.divide_mod_t` 使用 `t`（i64）。[整数方案样例](test/fhe/integer-schemes.mlir)
- 明文类型的编码形态为 `"encoded"` 或 `"prepared"`。层级和域成对书写，CKKS 明文还需要 scale。BFV 的 `bfv_aux` 可按需声明所使用的层，每条记录含 `level`、`b`、`m_sk` 和按 B 后接 m_sk 排列的 `roots`。Galois key 记录 `[1, 2N)` 中的可逆元素。
- `hpupoly.ring` 的 `roots` 可省略，逐 limb 缺省根用 `0` 表示。除降将输入基中未出现在输出基的 limb 作为丢弃基。系数域可以使用只有模数的辅助 limb。[多项式操作样例](test/poly/operations.mlir)

## 编译独立 NTT 内核

```sh
build-mlir/hpu-compile test/poly/ntt.mlir --target test/target/abi4.json \
  --emit-ir -o build-mlir/ntt-demo

build-mlir/hpu-opt test/poly/ntt.mlir \
  --hpu-select='target-file=test/target/abi4.json' --mlir-print-debuginfo
build-mlir/hpu-opt build-mlir/ntt-demo/virtual.mlir --hpu-allocate
build-mlir/hpu-opt build-mlir/ntt-demo/allocated.mlir --hpu-replay
```

目标配置显式声明 ISA、在线 PMUL、ABI 4、K=8、模表保留行数及 DDR 窗口行数。调度按原拓扑序分配，持续跟踪对象生命周期和 bank 占用。模板共用一个参数槽，活跃值需要驱逐时按只读 backing 或 scratch 重载。[目标配置样例](test/target/abi4.json)

- `program.inst32` 为小端 32 位 HPU 指令，`memory.bin` 为 DDR 初始镜像。静态模式先写入常量，输入、输出和 scratch 初值为零。
- `manifest.json` 按机器指令顺序列出 DMA span、对象号、MOD/REL、CP 及源节点。偏移和长度以 256 B 为一行，DMA 的 CPU 寄存器为 x10/x11。
- 将 `--input=x=path/to/x.u32` 传给 `hpu-compile` 可在编译时绑定数据，每个输入名对应一个小端 uint32 文件。系数数组按自然序，NTT 数组按递增 k。绑定时转换为 ABI 4 布局。主机读取实际指令字和 DMA 数据，与独立的数学参考对拍，成功后输出物理布局的 `readback.bin`。C++ 调用方可使用 `compile`、`bind`、`verify` 及返回的自然序结果。[库接口](include/hpu/Target/Kernel.h)

N=8192 样例的原序调度包含 13 个 PNTT stage、14 次模板 DLOAD，共 35 条指令和 72,960 B DMA。主机回归覆盖正变换、独立逆变换、往返、负循环乘法及 N=65536 的 spill/reload。ISA 和数据布局以 `inline-asm` 的 `6375da38ea34e7543ae3b12ae5dabb6c81633ce0` 为基线。[后端回归](test/TargetTest.cpp)

## 编译和验证 CKKS 三节点图

```sh
build-mlir/hpu-opt test/fhe/ckks-chain.mlir --hpu-lower-ckks \
  --hpu-verify-program --mlir-print-debuginfo

build-mlir/hpu-compile test/fhe/ckks-chain.mlir --target test/target/abi4.json \
  --emit-ir -o build-mlir/ckks-demo
```

`--hpu-lower-ckks` 将密文拆为有序分量，按原 digit 编号裁剪活动 Q，固定 P 的全局索引。多项式层显式保留未整体约减的 CRT 扩基和一次多 P 舍入。 `--emit-ir` 同时生成 `polynomial.mlir`、`virtual.mlir` 和 `allocated.mlir`。 `hpupoly.ckks_node` 记录主机验证的节点边界，导出仍由函数返回值确定。[数学降级接口](include/hpu/IR/Ckks.h) · [多项式解释器](include/hpu/IR/Interpret.h)

CKKS 的输入名按 limb 展开，例如 `x/c0/q0` 和 `rk/d1/c0/q4`。清单中的 `scheme_port` 保留原参数或导出名、密钥家族、原 digit、分量、层级及 scale 等信息。输入文件使用数学 NTT 顺序，绑定器转换至 ABI 4。Q4 样例有 44 个输入 limb 和 6 个输出 limb。[样例](test/fhe/ckks-chain.mlir)

基线构建目录中的 modified-SEAL 可用于可选的差分测试。测试用同一批密文与评估密钥核对三个节点的系数和元数据，逐字核对编码读回，再解密比较全部槽。

```sh
cmake -S . -B build-mlir \
  -DHPU_MODIFIED_SEAL_DIR="$HOME/fhe/inline-asm/build-ckks-delivery/seal/cmake" \
  -DHPU_V1_VALIDATOR="$HOME/fhe/inline-asm/build-ckks-delivery/hpu_validate_package"
cmake --build build-mlir --parallel
ctest --test-dir build-mlir -R hpu-ckks --output-on-failure
```

## 编译 BFV 相邻层降层

```sh
build-mlir/hpu-opt test/fhe/bfv-mod-switch.mlir --hpu-lower-fhe
build-mlir/hpu-compile test/fhe/bfv-mod-switch.mlir --target test/target/abi4.json \
  --emit-ir -o build-mlir/bfv-mod-switch
ctest --test-dir build-mlir -R hpu-bfv --output-on-failure
```

`--hpu-lower-fhe` 根据入口密文的方案选择数学降级。BFV 接受密文输入和相邻层 `mod_switch`，每个分量在系数域用 `hpupoly.divide_round` 舍入除去最后一个活动 Q 模数。样例连续执行 Q3 → Q2 → Q1，并导出两次降层的密文。

输入文件按自然系数序组织，例如 `x/c0/q0` 是第一个分量在第一个数据模数下的 u32le 系数。绑定器将每个 limb 转成系数位反序，主机验收同时检查自然序结果和 DDR 中的物理布局。设置 `HPU_MODIFIED_SEAL_DIR` 后，`hpu-bfv-modified-seal` 使用独立的 `Evaluator::mod_switch_to_next` 核对两个层级的全部导出系数。[BFV 样例](test/fhe/bfv-mod-switch.mlir)

## 编译 BGV 相邻层降层

```sh
build-mlir/hpu-opt test/fhe/bgv-mod-switch.mlir --hpu-lower-fhe
build-mlir/hpu-compile test/fhe/bgv-mod-switch.mlir --target test/target/abi4.json \
  --emit-ir -o build-mlir/bgv-mod-switch
ctest --test-dir build-mlir -R hpu-bgv --output-on-failure
```

BGV 密文在入口和出口使用 NTT 域。每个分量经过 `INTT → divide_mod_t → NTT`，清单的 `scheme_port.correction_factor` 记录对应层级的因子。相邻降层丢弃一个 Q 模数，模 t 修正使用目标模数表，要求 `t` 在 HPU 模数范围 `[65537, 2^32 - 1]` 内。

样例从非 1 的因子开始，执行 Q3 → Q2 → Q1，并导出两个降层结果。基础回归覆盖丢弃 limb 的余数边界。设置 `HPU_MODIFIED_SEAL_DIR` 后，差分测试核对两个层级的 NTT 输出和 correction factor，并解密回放结果。[BGV 样例](test/fhe/bgv-mod-switch.mlir)

## ST 候选用例

配置上文的 modified-SEAL 后，用 `ctest --test-dir build-mlir -L st-candidate --output-on-failure` 运行六个候选用例。它们用固定输入对照 modified-SEAL，比较实际指令回放的输出和元数据，并检查解密结果。

| 用例 | 参数和覆盖范围 |
| --- | --- |
| [ckks-chain-n128](test/fhe/ckks-chain-n128.mlir) | N=128，四个单素数 digit，乘法 → 重线性化 → rescale |
| [ckks-chain-level3](test/fhe/ckks-chain-level3.mlir) | N=1024，从 Q3 开始，不同输入 scale，裁剪第二个 digit，输出 Q2 |
| [bfv-mod-switch-n8192](test/fhe/bfv-mod-switch-n8192.mlir) | N=8192，Q3 → Q2 → Q1，核对两级系数与 DDR 位反序 |
| [bfv-mod-switch-product](test/fhe/bfv-mod-switch-product.mlir) | N=128，输入是 modified-SEAL 生成的三分量乘积，Q4 → Q3 |
| [bgv-mod-switch-n8192](test/fhe/bgv-mod-switch-n8192.mlir) | N=8192，Q3 → Q2 → Q1，因子 51290 → 48900 → 12046 |
| [bgv-mod-switch-top](test/fhe/bgv-mod-switch-top.mlir) | N=128，t=786433，Q4 → Q3，因子 1 → 281588，同时导出输入和降层结果的别名 |

夹具通过回归后可以输出确定性输入和参考结果。把下列命令中的 MLIR 文件换成同方案的候选用例，即可在出包机器上重建数据。

```sh
build-mlir/test/hpu-ckks-seal-test test/fhe/ckks-chain-level3.mlir build-mlir/st-ckks-vectors
build-mlir/test/hpu-bfv-mod-switch-test test/fhe/bfv-mod-switch-product.mlir --seal build-mlir/st-bfv-vectors
build-mlir/test/hpu-bgv-seal-test test/fhe/bgv-mod-switch-top.mlir build-mlir/st-bgv-vectors
```

每个目录包含 `inputs.rsp`、输入和 `reference.json` 及其引用的参考数据。CKKS 参考可用于下文的严格 V1 打包。BFV 参考按自然系数序写入，BGV 参考按递增 k 的 NTT 顺序写入。整数用例可将 `@inputs.rsp` 传给普通 `hpu-compile`，生成指令、DDR 镜像、DMA 清单和主机读回。响应文件记录本机绝对路径，换机时可用相同夹具重新生成。

## 生成严格 V1 应用包

先用样例夹具生成密文、评估密钥和独立的 modified-SEAL 快照，再交给 `hpu-compile`。下面的命令使用两个新目录。导出数据包含密文和评估密钥，秘密密钥由夹具在内存中持有。

```sh
build-mlir/test/hpu-ckks-seal-test test/fhe/ckks-chain.mlir build-mlir/v1-demo-inputs

build-mlir/hpu-compile test/fhe/ckks-chain.mlir --target test/target/abi4.json \
  --package-v1 --reference build-mlir/v1-demo-inputs/reference.json \
  @build-mlir/v1-demo-inputs/inputs.rsp \
  --validator "$HOME/fhe/inline-asm/build-ckks-delivery/hpu_validate_package" \
  -o build-mlir/v1-demo
```

`--package-v1` 接受单个 CKKS 上下文和 V1 的四行模表保留配置。编译器逐项比较每个活跃节点的密钥家族、level、分量数、scale 和系数，再将实际指令与 DMA 回放得到的 DDR 输出同 oracle 的 NTT 物理数据逐字比较。验证报告绑定编译产物、输入和初始镜像。所有检查通过后，编译器在临时目录写包，调用既有校验器，然后原子发布到新路径。[验证与打包接口](include/hpu/Target/Delivery.h)

外部参考适配器可使用相同的 `--input=name=file` 输入及以下参考清单约定。

- `schema` 为 `hpu-ckks-modified-seal-reference`，`schema_version` 为 `1`。提供 `degree`、按 Q 后接 P 排列的 `key_moduli` 与 `roots`、顶层 `digit_sizes`，以及按 L=1 起递增的 `level_parms_ids`。每个 `parms_id` 由四个 uint64 组成。
- `input_sha256` 由参考适配器根据实际使用的输入计算。先写输入个数，再按绑定名的字节序排序，逐项写名字节长度、名字节、word 个数和 u32le words。个数及长度均为 u64le，摘要用小写十六进制表示。
- `nodes` 按源操作顺序列出活跃节点。每项提供从零开始的源操作序号 `node`、带方言前缀的 `operation`、`family`、`level`、`scale` 和 `components`。每个分量文件以活动 Q 的 limb 顺序存放 u32le，每个 limb 的 NTT evaluations 按递增 k 排列。相对路径以参考清单所在目录为基准。

包内 `program/` 提供文本 `.inst32`、`.cmd26`、DMA 清单以及动态和固定 span 的 C 入口。加载 `memory/hpu_mem_image.u32.bin` 后，按 `golden/golden_manifest.csv` 指定的行范围比较读回。结果和 workspace 在初始镜像中为零。每个物理输出 limb 有一份 oracle golden，逻辑导出及别名保留在操作图中。主机检查记录在 `oracle/report.json`，RTL 和板端字段由目标执行结果决定。
