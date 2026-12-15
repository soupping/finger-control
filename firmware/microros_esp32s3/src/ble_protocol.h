#pragma once
#include <cstdint>

enum class BleCommandType : uint8_t { kTarget, kStop };

struct BleCommand {
  BleCommandType type = BleCommandType::kTarget;
  float angles[4] = {0.0f, 0.0f, 0.0f, 0.0f};
};

// Parse a phone line:
//   T j1 j2 j3 j4   absolute joint angles in degrees; "nan" skips an axis
//   S               stop the current pose and disarm
// Values may be separated by spaces or commas. Returns false on malformed input.
bool parseBleCommand(const char* text, BleCommand& out);
