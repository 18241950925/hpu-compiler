#ifndef HPU_DIALECT_POLY_POLY_OPS
#define HPU_DIALECT_POLY_POLY_OPS

include "mlir/IR/AttrTypeBase.td"
include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def HpuPoly_Dialect : Dialect {
  let name = "hpupoly";
  let cppNamespace = "::hpu::poly";
  let summary = "Mathematical RNS polynomials";
  let useDefaultTypePrinterParser = 1;
}

def HpuPoly_Rns : TypeDef<HpuPoly_Dialect, "Rns"> {
  let mnemonic = "rns";
  let summary = "Polynomial over an ordered subset of a named ring's moduli";
  let parameters = (ins "::mlir::FlatSymbolRefAttr":$ringRef,
                        ArrayRefParameter<"int64_t">:$basis,
                        StringRefParameter<>:$domain);
  let assemblyFormat = "`<` $ringRef `,` `[` $basis `]` `,` $domain `>`";
  let genVerifyDecl = 1;
}

def HpuPoly_RingOp : Op<HpuPoly_Dialect, "ring",
                        [Symbol, HasParent<"::mlir::ModuleOp">]> {
  let summary = "Ordered moduli and optional primitive negacyclic roots";
  let arguments = (ins SymbolNameAttr:$sym_name, I64Attr:$degree,
                       DenseI64ArrayAttr:$moduli, OptionalAttr<DenseI64ArrayAttr>:$roots);
  let hasVerifier = 1;
}

class HpuPoly_RnsOp<string mnemonic, dag operands, list<Trait> traits = []>
    : Op<HpuPoly_Dialect, mnemonic, !listconcat([Pure], traits)> {
  let arguments = operands;
  let results = (outs HpuPoly_Rns:$result);
  let hasVerifier = 1;
}

class HpuPoly_UnaryOp<string mnemonic>
    : HpuPoly_RnsOp<mnemonic, (ins HpuPoly_Rns:$input)>;

class HpuPoly_BinaryOp<string mnemonic>
    : HpuPoly_RnsOp<mnemonic, (ins HpuPoly_Rns:$lhs, HpuPoly_Rns:$rhs),
                    [SameOperandsAndResultType]>;

def HpuPoly_SelectLimbsOp : HpuPoly_UnaryOp<"select_limbs">;
def HpuPoly_AssembleOp : HpuPoly_RnsOp<"assemble", (ins Variadic<HpuPoly_Rns>:$limbs)>;
def HpuPoly_AddOp : HpuPoly_BinaryOp<"add">;
def HpuPoly_SubOp : HpuPoly_BinaryOp<"sub">;
def HpuPoly_MulPointwiseOp : HpuPoly_BinaryOp<"mul_pointwise">;
def HpuPoly_NttOp : HpuPoly_UnaryOp<"ntt">;
def HpuPoly_InttOp : HpuPoly_UnaryOp<"intt">;
def HpuPoly_AutomorphismOp : HpuPoly_RnsOp<"automorphism",
    (ins HpuPoly_Rns:$input, I64Attr:$g), [SameOperandsAndResultType]>;
def HpuPoly_ExtendBasisOp : HpuPoly_RnsOp<"extend_basis",
    (ins HpuPoly_Rns:$input, StrAttr:$mode)>;
def HpuPoly_DivideRoundOp : HpuPoly_UnaryOp<"divide_round">;
def HpuPoly_DivideModTOp : HpuPoly_RnsOp<"divide_mod_t",
    (ins HpuPoly_Rns:$input, I64Attr:$t)>;

def HpuPoly_CkksNodeOp : Op<HpuPoly_Dialect, "ckks_node"> {
  let summary = "Host verification boundary for a CKKS result";
  let arguments = (ins Variadic<HpuPoly_Rns>:$components, I64Attr:$node,
                       StrAttr:$source_op, StrAttr:$family, F64Attr:$scale);
  let hasVerifier = 1;
}

#endif
