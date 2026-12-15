#include <cassert>
#include <cmath>
#include <cstdio>

#include "ble_protocol.h"

int main() {
  BleCommand command;

  assert(parseBleCommand("T 20 -5 0 10", command));
  assert(command.type == BleCommandType::kTarget);
  assert(command.angles[0] == 20.0f);
  assert(command.angles[1] == -5.0f);
  assert(command.angles[2] == 0.0f);
  assert(command.angles[3] == 10.0f);

  assert(parseBleCommand("t,20,nan,0,10\n", command));
  assert(command.type == BleCommandType::kTarget);
  assert(command.angles[0] == 20.0f);
  assert(std::isnan(command.angles[1]));
  assert(command.angles[2] == 0.0f);
  assert(command.angles[3] == 10.0f);

  assert(parseBleCommand("S", command));
  assert(command.type == BleCommandType::kStop);

  assert(!parseBleCommand("T 1 2 3", command));
  assert(!parseBleCommand("T 1 2 3 inf", command));
  assert(!parseBleCommand("T 1 2 3 4 extra", command));
  assert(!parseBleCommand("X", command));
  assert(!parseBleCommand("", command));
  assert(!parseBleCommand(nullptr, command));

  std::puts("ble protocol tests passed");
  return 0;
}
