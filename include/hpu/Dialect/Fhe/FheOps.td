#ifndef HPU_DIALECT_FHE_FHE_OPS
#define HPU_DIALECT_FHE_FHE_OPS

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def HpuFhe_Dialect : Dialect {
  let name = "hpufhe";
  let cppNamespace = "::hpu::fhe";
  let summary = "Statically typed FHE scheme operations";
  let useDefaultTypePrinterParser = 1;
}

class HpuFhe_Type<string name, string typeMnemonic>
    : TypeDef<HpuFhe_Dialect, name> {
  let mnemonic = typeMnemonic;
  let genVerifyDecl = 1;
}

def HpuFhe_Ciphertext : HpuFhe_Type<"Ciphertext", "ct"> {
  let summary = "Ciphertext tied to a context, key family, and active Q prefix";
  let parameters = (ins "::mlir::FlatSymbolRefAttr":$contextRef,
                        StringRefParameter<>:$family,
                        "int64_t":$level, "int64_t":$components,
                        OptionalParameter<"::mlir::Attribute">:$metadata);
  let assemblyFormat =
    "`<` $contextRef `,` $family `,` $level `,` $components (`,` $metadata^)? `>`";
}

def HpuFhe_Plaintext : HpuFhe_Type<"Plaintext", "pt"> {
  let summary = "Encoded or level-prepared plaintext";
  let parameters = (ins "::mlir::FlatSymbolRefAttr":$contextRef,
                        StringRefParameter<>:$encoding,
                        OptionalParameter<"::std::optional<int64_t>">:$level,
                        OptionalParameter<"::mlir::StringAttr">:$domain,
                        OptionalParameter<"::mlir::FloatAttr">:$scale);
  let assemblyFormat =
    "`<` $contextRef `,` $encoding (`,` $level^ `,` $domain (`,` $scale^)?)? `>`";
}

def HpuFhe_EvaluationKey : HpuFhe_Type<"EvaluationKey", "key"> {
  let summary = "External evaluation key with an explicit purpose";
  let parameters = (ins "::mlir::FlatSymbolRefAttr":$contextRef,
                        StringRefParameter<>:$family,
                        StringRefParameter<>:$purpose,
                        StringRefParameter<>:$algorithm,
                        OptionalParameter<"::std::optional<int64_t>">:$galoisElement);
  let assemblyFormat =
    "`<` $contextRef `,` $family `,` $purpose `,` $algorithm (`,` $galoisElement^)? `>`";
}

def HpuFhe_ContextOp : Op<HpuFhe_Dialect, "context",
                         [Symbol, HasParent<"::mlir::ModuleOp">]> {
  let summary = "Immutable scheme parameters";
  let arguments = (ins SymbolNameAttr:$sym_name, StrAttr:$scheme,
                       I64Attr:$degree, DenseI64ArrayAttr:$q,
                       DenseI64ArrayAttr:$p, DenseI64ArrayAttr:$roots,
                       DenseI64ArrayAttr:$digit_sizes, StrAttr:$keyswitch,
                       OptionalAttr<I64Attr>:$t, OptionalAttr<ArrayAttr>:$bfv_aux);
  let hasVerifier = 1;
}

class HpuFhe_CiphertextOp<string mnemonic, dag operands>
    : Op<HpuFhe_Dialect, mnemonic,
         [Pure, DeclareOpInterfaceMethods<InferTypeOpInterface>]> {
  let arguments = operands;
  let results = (outs HpuFhe_Ciphertext:$result);
}

class HpuFhe_BinaryOp<string mnemonic>
    : HpuFhe_CiphertextOp<mnemonic,
                          (ins HpuFhe_Ciphertext:$lhs, HpuFhe_Ciphertext:$rhs)>;

def HpuFhe_AddOp : HpuFhe_BinaryOp<"add">;
def HpuFhe_SubOp : HpuFhe_BinaryOp<"sub">;
def HpuFhe_MultiplyOp : HpuFhe_BinaryOp<"multiply">;
def HpuFhe_RelinearizeOp : HpuFhe_CiphertextOp<"relinearize",
    (ins HpuFhe_Ciphertext:$input, HpuFhe_EvaluationKey:$key)>;
def HpuFhe_RescaleOp : HpuFhe_CiphertextOp<"rescale",
    (ins HpuFhe_Ciphertext:$input)>;
def HpuFhe_ModSwitchOp : HpuFhe_CiphertextOp<"mod_switch",
    (ins HpuFhe_Ciphertext:$input, I64Attr:$target_level)>;
def HpuFhe_SetScaleOp : HpuFhe_CiphertextOp<"set_scale",
    (ins HpuFhe_Ciphertext:$input, F64Attr:$scale)>;

#endif
