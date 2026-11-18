#include "hpu/Dialect/Fhe/Fhe.h"
#include "hpu/IR/Program.h"
#include "hpu/Target/Delivery.h"
#include "hpu/Target/Kernel.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/raw_ostream.h"

#include <seal/seal.h>
#include <seal/util/hybrid.h>
#include <seal/util/ntt.h>

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>

using namespace hpu::target;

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

void expectError(llvm::Error error, llvm::StringRef expected) {
  check(bool(error), "expected V1 verification to reject the change");
  auto message = llvm::toString(std::move(error));
  if (!llvm::StringRef(message).contains(expected))
    throw std::runtime_error(message);
}

// SEAL's Harvey transform orders the evaluations by reversed index bits.
size_t sealIndex(size_t k, size_t n) {
  size_t result = 0;
  for (size_t width = n; width > 1; width /= 2) {
    result = 2 * result + k % 2;
    k /= 2;
  }
  return result;
}

void checkOrder(const seal::util::NTTTables &table, size_t n, uint64_t root) {
  check(table.get_root() == root, "the reference and fixture roots differ");
  std::vector<uint64_t> monomial(n);
  monomial[1] = 1;
  seal::util::ntt_negacyclic_harvey(monomial.data(), table);
  uint64_t q = table.modulus().value(), step = root * root % q,
           evaluation = root;
  for (size_t k = 0; k < n; ++k) {
    check(monomial[sealIndex(k, n)] == evaluation,
          "SEAL NTT layout differs from expected");
    evaluation = evaluation * step % q;
  }
}

KernelData makeBindings(const Executable &code, const seal::Ciphertext &x,
                        const seal::Ciphertext &y, const seal::RelinKeys &key) {
  KernelData inputs;
  for (const auto &binding : code.inputs) {
    const auto &port = binding.schemePort;
    auto name = port.getString("name");
    auto component = port.getInteger("component");
    check(name.has_value() && component.has_value(),
          "missing scheme input identity");
    const seal::Ciphertext *value;
    if (*name == "x") {
      value = &x;
    } else if (*name == "y") {
      value = &y;
    } else {
      auto digit = port.getInteger("digit");
      check(*name == "rk" && digit.has_value(), "unexpected key binding");
      value = &key.key(2).at(*digit).data();
    }
    auto *source = value->data(*component) + binding.limb * binding.degree;
    auto &words = inputs[binding.name];
    words.resize(binding.degree);
    for (unsigned k = 0; k < binding.degree; ++k)
      words[k] = static_cast<uint32_t>(source[sealIndex(k, binding.degree)]);
  }
  return inputs;
}

size_t compareNode(const hpu::poly::CkksSnapshot &actual,
                   const seal::Ciphertext &expected, size_t node) {
  size_t n = expected.poly_modulus_degree();
  size_t level = expected.coeff_modulus_size();
  check(actual.node == int64_t(node) && actual.family == "A" &&
            actual.scale == expected.scale() && actual.level == level &&
            actual.components.size() == expected.size(),
        "CKKS node metadata differs from modified-SEAL");
  for (size_t c = 0; c < expected.size(); ++c) {
    check(actual.components[c].size() == n * level, "node word count differs");
    for (size_t limb = 0; limb < level; ++limb) {
      auto *words = expected.data(c) + limb * n;
      for (size_t k = 0; k < n; ++k) {
        uint64_t want = words[sealIndex(k, n)];
        uint64_t got = actual.components[c][limb * n + k];
        if (want != got) {
          std::string message;
          llvm::raw_string_ostream out(message);
          out << "node " << node << ", component " << c << ", limb " << limb
              << ", k=" << k << ": expected " << want << ", got " << got;
          throw std::runtime_error(message);
        }
      }
    }
  }
  return expected.size() * n * level;
}

void writeWords(const std::filesystem::path &path,
                llvm::ArrayRef<uint32_t> words) {
  std::ofstream file(path, std::ios::binary);
  for (uint32_t word : words) {
    char bytes[4];
    llvm::support::endian::write32le(bytes, word);
    file.write(bytes, sizeof(bytes));
  }
  file.close();
  check(bool(file), "could not write reference words");
}

void writeReference(const std::filesystem::path &directory,
                    const seal::SEALContext &context,
                    const KernelData &inputs, const Executable &exe,
                    const std::array<seal::Ciphertext, 3> &reference) {
  namespace json = llvm::json;
  check(std::filesystem::create_directory(directory),
        "reference output directory must be new");
  auto output = std::filesystem::absolute(directory);
  std::ofstream response(output / "inputs.rsp");
  for (auto [index, binding] : llvm::enumerate(exe.inputs)) {
    auto file = output / ("input_" + std::to_string(index) + ".u32.bin");
    writeWords(file, inputs.find(binding.name)->second);
    response << std::quoted("--input=" + binding.name + "=" + file.string())
             << '\n';
  }
  response.close();
  check(bool(response), "could not write input arguments");

  auto keyContext = context.key_context_data();
  const auto &params = keyContext->parms();
  auto degree = params.poly_modulus_degree();
  const auto *tables = keyContext->small_ntt_tables();
  json::Array moduli, roots, digits, levels, nodes;
  for (auto [index, q] : llvm::enumerate(params.coeff_modulus())) {
    moduli.emplace_back(q.value());
    roots.emplace_back(tables[index].get_root());
  }
  for (const auto &group : seal::util::hybrid_groups(params))
    digits.emplace_back(group.size());
  for (auto data = context.last_context_data(); data;
       data = data->prev_context_data()) {
    if (data != keyContext)
      levels.emplace_back(json::Array(data->parms_id()));
  }

  constexpr llvm::StringLiteral names[] = {
      "hpufhe.multiply", "hpufhe.relinearize", "hpufhe.rescale"};
  for (auto [node, ciphertext] : llvm::enumerate(reference)) {
    json::Array components;
    size_t level = ciphertext.coeff_modulus_size();
    check(ciphertext.is_ntt_form(), "CKKS oracle did not produce NTT data");
    for (size_t i = 0; i < ciphertext.size(); ++i) {
      std::string name = "node_" + std::to_string(node) + "_c" +
                         std::to_string(i) + ".u32.bin";
      std::vector<uint32_t> words(level * degree);
      for (size_t limb = 0; limb < level; ++limb)
        for (size_t k = 0; k < degree; ++k)
          words[limb * degree + k] =
              ciphertext.data(i)[limb * degree + sealIndex(k, degree)];
      writeWords(output / name, words);
      components.emplace_back(std::move(name));
    }
    nodes.emplace_back(json::Object{{"node", node},
                                   {"operation", names[node]},
                                   {"family", "A"},
                                   {"level", level},
                                   {"scale", ciphertext.scale()},
                                   {"components", std::move(components)}});
  }

  json::Object manifest{{"schema", "hpu-ckks-modified-seal-reference"},
                        {"schema_version", 1},
                        {"input_sha256", inputSha256(inputs)},
                        {"degree", degree},
                        {"key_moduli", std::move(moduli)},
                        {"roots", std::move(roots)},
                        {"digit_sizes", std::move(digits)},
                        {"level_parms_ids", std::move(levels)},
                        {"nodes", std::move(nodes)}};
  std::error_code error;
  llvm::raw_fd_ostream file((output / "reference.json").string(), error);
  check(!error, "could not create reference manifest");
  json::OStream(file, 2).value(json::Value(std::move(manifest)));
  file << '\n';
  file.close();
  if (file.has_error()) {
    file.clear_error();
    throw std::runtime_error("could not write reference manifest");
  }
}

void run(const char *path, const char *referenceDirectory) {
  mlir::DialectRegistry registry;
  hpu::registerDialects(registry);
  mlir::MLIRContext mlirContext(registry);
  auto module = mlir::parseSourceFile<mlir::ModuleOp>(path, &mlirContext);
  check(bool(module), "could not parse CKKS chain fixture");
  auto scheme = *module->getOps<hpu::fhe::ContextOp>().begin();

  size_t n = scheme.getDegree();
  seal::EncryptionParameters parameters(seal::scheme_type::ckks);
  parameters.set_poly_modulus_degree(n);
  std::vector<seal::Modulus> moduli;
  for (int64_t q : scheme.getQ())
    moduli.emplace_back(q);
  for (int64_t p : scheme.getP())
    moduli.emplace_back(p);
  parameters.set_coeff_modulus(moduli);
  parameters.set_keyswitch_config(scheme.getQ().size(),
                                  scheme.getDigitSizes().size());
  // Fixed randomness belongs to this test fixture.
  seal::prng_seed_type seed{9, 167, 5, 313, 31, 79, 601, 23};
  parameters.set_random_generator(
      std::make_shared<seal::Blake2xbPRNGFactory>(seed));
  seal::SEALContext context(parameters, true, seal::sec_level_type::none);
  check(context.parameters_set(), "modified-SEAL rejected fixture parameters");
  auto *tables = context.key_context_data()->small_ntt_tables();
  for (auto [i, root] : llvm::enumerate(scheme.getRoots()))
    checkOrder(tables[i], n, root);

  seal::CKKSEncoder encoder(context);
  seal::KeyGenerator keys(context);
  seal::RelinKeys key;
  keys.create_relin_keys(key);
  seal::Encryptor encryptor(context, keys.secret_key());
  seal::Decryptor decryptor(context, keys.secret_key());
  seal::Evaluator evaluator(context);
  std::vector<double> left(n / 2), right(n / 2);
  for (size_t i = 0; i < left.size(); ++i) {
    left[i] = (int((13 * i + 7) % 103) - 51) / 71.0;
    right[i] = (int((37 * i + 3) % 99) - 49) / 83.0;
  }
  seal::Plaintext plaintext;
  seal::Ciphertext x, y;
  encoder.encode(left, 0x1p35, plaintext);
  encryptor.encrypt_symmetric(plaintext, x);
  encoder.encode(right, 0x1p35, plaintext);
  encryptor.encrypt_symmetric(plaintext, y);

  std::array<seal::Ciphertext, 3> reference;
  evaluator.multiply(x, y, reference[0]);
  evaluator.relinearize(reference[0], key, reference[1]);
  evaluator.rescale_to_next(reference[1], reference[2]);

  TargetConfig target;
  target.onlinePmul = true;
  target.ddrLines = 16384;
  auto kernel = compile(*module, target);
  check(mlir::succeeded(kernel), "CKKS compile failed");
  const auto &exe = kernel->executable;
  auto inputs = makeBindings(exe, x, y, key);
  auto bound = require(hpu::target::bind(exe, inputs));
  auto actual = require(verify(*kernel, bound));
  check(actual.ckksNodes.size() == reference.size(), "missing CKKS snapshots");
  size_t nodeWords = 0;
  for (size_t i = 0; i < reference.size(); ++i)
    nodeWords += compareNode(actual.ckksNodes[i], reference[i], i);

  seal::Ciphertext readback = reference.back();
  size_t outputWords = 0;
  for (const auto &binding : exe.outputs) {
    if (binding.schemePort.getString("name") != "result")
      continue;
    auto component = binding.schemePort.getInteger("component");
    check(component.has_value() &&
              binding.schemePort.getNumber("scale") == readback.scale(),
          "compiled export metadata differs from modified-SEAL");
    auto *row = readback.data(*component) + binding.limb * n;
    const auto &got = actual.outputs.find(binding.name)->second;
    for (size_t k = 0; k < n; ++k) {
      size_t index = sealIndex(k, n);
      if (row[index] != got[k])
        throw std::runtime_error("encoded readback differs at " + binding.name +
                                 " k=" + std::to_string(k));
      row[index] = got[k];
      ++outputWords;
    }
  }
  check(outputWords == readback.size() * readback.coeff_modulus_size() * n,
        "fixture did not export all final output limbs");
  decryptor.decrypt(readback, plaintext);
  std::vector<double> decoded;
  encoder.decode(plaintext, decoded);
  check(decoded.size() == left.size(), "CKKS slot count differs");
  double error = 0;
  for (size_t i = 0; i < left.size(); ++i) {
    check(std::isfinite(decoded[i]), "nonfinite decrypted slot");
    error = std::max(error, std::abs(decoded[i] - left[i] * right[i]));
  }
  llvm::outs() << "modified-SEAL: " << nodeWords << " node words, "
               << outputWords << " readback words, " << decoded.size()
               << " slots, max absolute error " << error << '\n';
  check(error < 1e-2, "CKKS slot error exceeded the fixture threshold");
  if (referenceDirectory) {
    writeReference(referenceDirectory, context, inputs, exe, reference);
    auto directory = std::filesystem::path(referenceDirectory);
    auto adapter = require(readCkksReference((directory / "reference.json").string()));
    auto checked = require(verifyForPackageV1(*kernel, bound, adapter));
    auto destination = (directory / "unexpected-package").string();
    auto changed = bound;
    const auto &first = exe.buffers[exe.outputs.front().buffer];
    changed.initialImage[size_t(first.offset) * 64] = 1;
    auto rejected = verifyForPackageV1(*kernel, changed, adapter);
    check(!rejected, "V1 verified a nonzero initial output");
    expectError(rejected.takeError(), "bound image differs");
    expectError(writePackageV1(*kernel, changed, checked, destination, ""),
                "different bound inputs or image");
    kernel->executable.instructions.front() ^= 1;
    expectError(writePackageV1(*kernel, bound, checked, destination, ""),
                "different compiled artifact");
    check(!std::filesystem::exists(destination), "stale verification published a package");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    check(argc == 2 || argc == 3, "expected CKKS chain fixture and optional reference directory");
    run(argv[1], argc == 3 ? argv[2] : nullptr);
  } catch (const std::exception &error) {
    llvm::errs() << error.what() << '\n';
    return 1;
  }
}
