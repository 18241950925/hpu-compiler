#ifndef HPU_DIALECT_TARGET_TARGET_OPS
#define HPU_DIALECT_TARGET_TARGET_OPS

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Hpu_TargetDialect : Dialect {
  let name = "hpu";
  let cppNamespace = "::hpu::target";
  let summary = "Virtual HPU objects and allocated commands";
  let useDefaultTypePrinterParser = 1;
}

class Hpu_TargetType<string name, string typeMnemonic>
    : TypeDef<Hpu_TargetDialect, name> {
  let mnemonic = typeMnemonic;
  let genVerifyDecl = 1;
}

def Hpu_Poly : Hpu_TargetType<"Poly", "poly"> {
  let summary = "A physical limb with an ABI layout and transform progress";
  let parameters = (ins "int64_t":$degree, "int64_t":$modulus, "int64_t":$root,
                        StringRefParameter<>:$layout, "int64_t":$completed);
  let assemblyFormat = "`<` $degree `,` $modulus `,` $root `,` $layout `,` $completed `>`";
}

def Hpu_Template : Hpu_TargetType<"Template", "template"> {
  let summary = "Two-line K=8 template identified by its mathematical role";
  let parameters = (ins "int64_t":$degree, "int64_t":$modulus, "int64_t":$root,
                        StringRefParameter<>:$kind, "int64_t":$stage);
  let assemblyFormat = "`<` $degree `,` $modulus `,` $root `,` $kind `,` $stage `>`";
}

class Hpu_Op<string mnemonic, list<Trait> traits = []>
    : Op<Hpu_TargetDialect, mnemonic, traits>;

def Hpu_InputOp : Hpu_Op<"input", [Pure]> {
  let arguments = (ins StrAttr:$name, StrAttr:$ring, I64Attr:$limb,
                       OptionalAttr<DictionaryAttr>:$port);
  let results = (outs Hpu_Poly:$result);
  let hasVerifier = 1;
}

def Hpu_FactorsOp : Hpu_Op<"factors", [Pure]> {
  let arguments = (ins OptionalAttr<I64Attr>:$scalar);
  let results = (outs Hpu_Template:$result);
  let hasVerifier = 1;
}

def Hpu_SplatOp : Hpu_Op<"splat", [Pure]> {
  let summary = "A polynomial limb filled with one canonical residue";
  let arguments = (ins I64Attr:$residue);
  let results = (outs Hpu_Poly:$result);
  let hasVerifier = 1;
}

def Hpu_ReduceOp : Hpu_Op<"reduce", [Pure]> {
  let summary = "Reduce BR coefficients into a different modulus";
  let arguments = (ins Hpu_Poly:$input, I64Attr:$node);
  let results = (outs Hpu_Poly:$result);
  let hasVerifier = 1;
}

class Hpu_TransformOp<string mnemonic> : Hpu_Op<mnemonic, [Pure]> {
  let arguments = (ins Hpu_Poly:$input, Hpu_Template:$parameters, I64Attr:$node);
  let results = (outs Hpu_Poly:$result);
  let hasVerifier = 1;
}

def Hpu_MulOnlineOp : Hpu_TransformOp<"mul_online">;
def Hpu_NttStageOp : Hpu_TransformOp<"ntt_stage">;
def Hpu_InttStageOp : Hpu_TransformOp<"intt_stage">;

def Hpu_PointwiseOp : Hpu_Op<"pointwise", [Pure, SameOperandsAndResultType]> {
  let arguments = (ins Hpu_Poly:$lhs, Hpu_Poly:$rhs, StrAttr:$kind, I64Attr:$node);
  let results = (outs Hpu_Poly:$result);
  let hasVerifier = 1;
}

def Hpu_ExportOp : Hpu_Op<"export", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins Hpu_Poly:$input, StrAttr:$name, StrAttr:$ring,
                       I64Attr:$limb, I64Attr:$node,
                       OptionalAttr<DictionaryAttr>:$port);
  let hasVerifier = 1;
}

def Hpu_BufferOp : Hpu_Op<"buffer", [Symbol, HasParent<"::mlir::ModuleOp">]> {
  let summary = "A relocated DDR allocation and optional constant payload";
  let arguments = (ins SymbolNameAttr:$sym_name, StrAttr:$kind,
                       I64Attr:$offset, I64Attr:$lines,
                       OptionalAttr<DenseI32ArrayAttr>:$data,
                       OptionalAttr<TypeAttr>:$parameter_type,
                       OptionalAttr<TypeAttr>:$value_type);
  let hasVerifier = 1;
}

def Hpu_BindingOp : Hpu_Op<"binding", [HasParent<"::mlir::ModuleOp">]> {
  let arguments = (ins StrAttr:$name, StrAttr:$ring, I64Attr:$limb,
                       StrAttr:$kind, FlatSymbolRefAttr:$buffer, TypeAttr:$value_type,
                       OptionalAttr<DictionaryAttr>:$port);
  let hasVerifier = 1;
}

def Hpu_CommandOp : Hpu_Op<"command",
      [DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "An allocated HPU command with an optional resolved DDR allocation";
  let arguments = (ins StrAttr:$opcode, DenseI64ArrayAttr:$args, I64Attr:$node,
                       OptionalAttr<FlatSymbolRefAttr>:$buffer,
                       OptionalAttr<TypeAttr>:$residue_type);
  let hasVerifier = 1;
}

#endif
