#include "IntegerSealOracle.h"
#include "TestVectors.h"

#include "hpu/Dialect/Fhe/Fhe.h"
#include "hpu/Target/Delivery.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <seal/seal.h>
#include <seal/util/ntt.h>

using namespace hpu::target;
using namespace hpu::fhe;
using mlir::func::FuncOp;

namespace hpu::test {
namespace {

void check(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <typename T> T require(llvm::Expected<T> result) {
  if (!result)
    throw std::runtime_error(llvm::toString(result.takeError()));
  return std::move(*result);
}

unsigned reversed(unsigned k, unsigned degree) {
  return llvm::reverseBits(k) >> (32 - llvm::Log2_32(degree));
}

uint64_t *limbWords(const Binding &binding, seal::Ciphertext &ciphertext,
                    ContextOp scheme, llvm::StringRef family) {
  const auto &port = binding.schemePort;
  auto component = port.getInteger("component");
  check(binding.ntt == ciphertext.is_ntt_form() &&
            binding.degree == ciphertext.poly_modulus_degree() &&
            binding.limb < ciphertext.coeff_modulus_size() &&
            binding.modulus == scheme.getQ()[binding.limb] && component &&
            *component >= 0 && size_t(*component) < ciphertext.size() &&
            port.getInteger("components") == int64_t(ciphertext.size()) &&
            port.getInteger("level") ==
                int64_t(ciphertext.coeff_modulus_size()) &&
            port.getString("family") == family &&
            (!binding.ntt || port.getInteger("correction_factor") ==
                                 int64_t(ciphertext.correction_factor())),
        "binding differs from modified-SEAL ciphertext metadata");
  return ciphertext.data(*component) + binding.limb * binding.degree;
}

void encryptInput(const seal::SEALContext &context, seal::KeyGenerator &keys,
                  const seal::Evaluator &evaluator, CiphertextType type,
                  seal::Plaintext &message, seal::Ciphertext &input) {
  const auto &parameters = context.first_context_data()->parms();
  size_t n = parameters.poly_modulus_degree();
  uint64_t t = parameters.plain_modulus().value();
  bool bgv = parameters.scheme() == seal::scheme_type::bgv;
  seal::Encryptor encryptor(context, keys.secret_key());
  if (type.getComponents() == 2) {
    message.resize(n);
    for (size_t i = 0; i < n; ++i)
      message[i] = (bgv ? 19 * i + 5 : 13 * i + 11) % t;
    encryptor.encrypt_symmetric(message, input);
  } else {
    check(!bgv && type.getComponents() == 3,
          "expected a two-component input or a three-component BFV product");
    seal::BatchEncoder encoder(context);
    std::vector<uint64_t> left(n), right(n), product(n);
    for (size_t i = 0; i < n; ++i) {
      left[i] = (7 * i + 3) % t;
      right[i] = (11 * i + 5) % t;
      product[i] = left[i] * right[i] % t;
    }
    seal::Plaintext plain;
    seal::Ciphertext other;
    encoder.encode(left, plain);
    encryptor.encrypt_symmetric(plain, input);
    encoder.encode(right, plain);
    encryptor.encrypt_symmetric(plain, other);
    evaluator.multiply_inplace(input, other);
    encoder.encode(product, message);
  }
  while (input.coeff_modulus_size() > size_t(type.getLevel()))
    evaluator.mod_switch_to_next_inplace(input);
  check(
      input.coeff_modulus_size() == size_t(type.getLevel()) &&
          input.size() == size_t(type.getComponents()) &&
          (!bgv ||
           input.correction_factor() ==
               uint64_t(
                   mlir::cast<mlir::IntegerAttr>(type.getMetadata()).getInt())),
      "fixture input shape or correction factor differs from modified-SEAL");
}

} // namespace

void checkIntegerModSwitch(const CompiledKernel &kernel,
                           const char *referenceDirectory) {
  auto source = kernel.source.get();
  auto entry = *source.getOps<FuncOp>().begin();
  check(entry.getNumArguments() == 1,
        "integer fixture requires one ciphertext");
  auto argument = entry.getArgument(0);
  auto type = mlir::cast<CiphertextType>(argument.getType());
  auto scheme = mlir::SymbolTable::lookupNearestSymbolFrom<ContextOp>(
      entry, type.getContextRef());
  auto inputName =
      entry.getArgAttrOfType<mlir::StringAttr>(0, "hpufhe.bind_name")
          .getValue();
  bool bgv = scheme.getScheme() == "bgv";
  check(bgv || scheme.getScheme() == "bfv", "expected a BFV or BGV fixture");
  seal::EncryptionParameters parameters(bgv ? seal::scheme_type::bgv
                                            : seal::scheme_type::bfv);
  parameters.set_poly_modulus_degree(scheme.getDegree());
  parameters.set_plain_modulus(scheme.getTAttr().getInt());
  std::vector<seal::Modulus> moduli;
  for (int64_t q : scheme.getQ())
    moduli.emplace_back(q);
  for (int64_t p : scheme.getP())
    moduli.emplace_back(p);
  parameters.set_coeff_modulus(moduli);
  parameters.set_keyswitch_config(scheme.getQ().size(),
                                  scheme.getDigitSizes().size());
  seal::prng_seed_type seed =
      bgv ? seal::prng_seed_type{3, 71, 107, 13, 29, 11, 33, 37}
          : seal::prng_seed_type{11, 23, 7, 31, 5, 13, 17, 19};
  parameters.set_random_generator(
      std::make_shared<seal::Blake2xbPRNGFactory>(seed));
  seal::SEALContext context(parameters, true, seal::sec_level_type::none);
  check(context.parameters_set(), "modified-SEAL rejected fixture parameters");
  if (bgv) {
    auto *tables = context.key_context_data()->small_ntt_tables();
    for (auto [index, root] : llvm::enumerate(scheme.getRoots()))
      check(tables[index].get_root() == uint64_t(root),
            "BGV fixture root differs from modified-SEAL");
  }

  seal::Evaluator evaluator(context);
  seal::KeyGenerator keys(context);
  seal::Plaintext message;
  llvm::DenseMap<mlir::Value, seal::Ciphertext> reference;
  auto &input = reference[argument];
  encryptInput(context, keys, evaluator, type, message, input);
  const auto &exe = kernel.executable;
  check(exe.inputs.size() == input.size() * input.coeff_modulus_size(),
        "unexpected integer input binding count");
  KernelData inputs;
  for (const auto &binding : exe.inputs) {
    check(binding.schemePort.getString("name") == inputName,
          "unknown integer input port");
    const auto *words = limbWords(binding, input, scheme, type.getFamily());
    auto &natural = inputs[binding.name];
    for (unsigned k = 0; k < binding.degree; ++k)
      natural.push_back(words[bgv ? reversed(k, binding.degree) : k]);
  }
  for (auto &op : entry.getBody().front().without_terminator()) {
    auto modSwitch = mlir::dyn_cast<ModSwitchOp>(op);
    check(bool(modSwitch), "integer fixture expects a mod_switch graph");
    seal::Ciphertext output;
    evaluator.mod_switch_to_next(reference.at(modSwitch.getInput()), output);
    reference.try_emplace(modSwitch.getResult(), std::move(output));
  }
  auto ret =
      mlir::cast<mlir::func::ReturnOp>(entry.getBody().front().getTerminator());
  llvm::StringMap<seal::Ciphertext> outputs;
  size_t outputLimbs = 0;
  for (auto [index, value] : llvm::enumerate(ret.getOperands())) {
    auto name =
        entry.getResultAttrOfType<mlir::StringAttr>(index, "hpufhe.export_name")
            .getValue();
    const auto &ciphertext = reference.at(value);
    outputs.try_emplace(name, ciphertext);
    outputLimbs += ciphertext.size() * ciphertext.coeff_modulus_size();
  }
  check(exe.outputs.size() == outputLimbs, "unexpected integer export count");

  auto bound = require(hpu::target::bind(exe, inputs));
  auto verified = require(verify(kernel, bound));
  size_t compared = 0;
  for (const auto &binding : exe.outputs) {
    auto name = binding.schemePort.getString("name");
    auto output = name ? outputs.find(*name) : outputs.end();
    check(output != outputs.end(), "unknown integer export port");
    auto *words = limbWords(binding, output->second, scheme, type.getFamily());
    const auto &actual = verified.outputs.find(binding.name)->second;
    const auto &buffer = exe.buffers[binding.buffer];
    for (unsigned k = 0; k < binding.degree; ++k) {
      unsigned br = reversed(k, binding.degree);
      auto &expected = words[bgv ? br : k];
      if (actual[k] != expected ||
          (!bgv &&
           verified.readbackImage[size_t(buffer.offset) * 64 + br] != expected))
        throw std::runtime_error("modified-SEAL readback differs at " +
                                 binding.name + " index " + std::to_string(k));
      ++compared;
    }
  }
  seal::Decryptor decryptor(context, keys.secret_key());
  for (const auto &output : outputs) {
    seal::Plaintext decoded;
    decryptor.decrypt(output.getValue(), decoded);
    check(decoded == message,
          "integer mod_switch did not preserve the plaintext");
  }
  if (referenceDirectory) {
    auto directory = writeInputs(referenceDirectory, inputs, exe);
    llvm::json::Array goldens;
    for (auto [index, binding] : llvm::enumerate(exe.outputs)) {
      auto name = *binding.schemePort.getString("name");
      auto *words = limbWords(binding, outputs.find(name)->second, scheme,
                              type.getFamily());
      std::vector<uint32_t> natural;
      for (unsigned k = 0; k < binding.degree; ++k)
        natural.push_back(words[bgv ? reversed(k, binding.degree) : k]);
      std::string file = "output_" + std::to_string(index) + ".u32.bin";
      writeWords(directory / file, natural);
      goldens.emplace_back(llvm::json::Object{
          {"name", binding.name},
          {"scheme_port", llvm::json::Object(binding.schemePort)},
          {"limb", binding.limb},
          {"modulus", binding.modulus},
          {"file", file}});
    }
    std::error_code error;
    llvm::raw_fd_ostream file((directory / "reference.json").string(), error);
    check(!error, "could not create integer reference manifest");
    llvm::json::OStream(file, 2).value(llvm::json::Object{
        {"schema", "hpu-integer-mod-switch-reference"},
        {"schema_version", 1},
        {"scheme", scheme.getScheme()},
        {"degree", scheme.getDegree()},
        {"plain_modulus", scheme.getTAttr().getInt()},
        {"order", bgv ? "ntt-increasing-k" : "coefficient-natural"},
        {"input_sha256", inputSha256(inputs)},
        {"outputs", std::move(goldens)}});
    file << '\n';
    file.close();
    if (file.has_error()) {
      file.clear_error();
      throw std::runtime_error("could not write integer reference manifest");
    }
  }
  llvm::outs() << "modified-SEAL " << scheme.getScheme()
               << " mod_switch: " << compared << " matching words across "
               << outputs.size() << " exports\n";
}

} // namespace hpu::test
