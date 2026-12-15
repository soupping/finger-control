#include "ble_protocol.h"

#include <cctype>
#include <cmath>
#include <cstdlib>

namespace {

bool separator(char c) {
  return std::isspace(static_cast<unsigned char>(c)) || c == ',';
}

}  // namespace

bool parseBleCommand(const char* text, BleCommand& out) {
  if (text == nullptr) return false;
  while (separator(*text)) ++text;
  if (*text == '\0') return false;
  const char command =
      static_cast<char>(std::toupper(static_cast<unsigned char>(*text)));
  if (command == 'S') {
    out.type = BleCommandType::kStop;
    return true;
  }
  if (command != 'T') return false;
  ++text;
  for (int i = 0; i < 4; ++i) {
    while (separator(*text)) ++text;
    if (*text == '\0') return false;
    char* end = nullptr;
    const float value = std::strtof(text, &end);
    if (end == text || std::isinf(value)) return false;
    out.angles[i] = value;
    text = end;
  }
  while (separator(*text)) ++text;
  if (*text != '\0') return false;
  out.type = BleCommandType::kTarget;
  return true;
}
