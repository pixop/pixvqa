#include "resources.hpp"

#include <fstream>
#include <iostream>

int main() {
  const auto model = pixvqa::resources::locate_beside_executable("model/example.json");
  std::ifstream file(std::filesystem::u8path(model));
  std::string contents;
  if (!(file >> contents) || contents != "installed") {
    std::cerr << "Unexpected model path " << model << '\n';
    return 1;
  }
  return !pixvqa::resources::locate_beside_executable("config/learned_metrics.local.toml").empty();
}
