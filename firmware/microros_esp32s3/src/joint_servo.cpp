#include "joint_servo.h"

#include <cmath>

void JointServo::release(uint8_t joint) {
  cmd_[joint].on = false;
  cmd_[joint].dir = 1;
  cmd_[joint].effort = 0.0f;
}

void JointServo::release_all() {
  for (uint8_t j = 0; j < 4; ++j) release(j);
}

void JointServo::begin(uint32_t now_ms) {
  for (uint8_t j = 0; j < 4; ++j) last_cmd_ms_[j] = now_ms;
  release_all();
  armed_ = false;
  fault_ = false;
}

bool JointServo::arm(uint32_t now_ms) {
  if (fault_) return false;
  if (armed_) return true;
  for (uint8_t j = 0; j < 4; ++j) last_cmd_ms_[j] = now_ms;
  release_all();
  armed_ = true;
  return true;
}

void JointServo::stopAll(uint32_t now_ms) {
  release_all();
  armed_ = false;
  fault_ = false;
  for (uint8_t j = 0; j < 4; ++j) last_cmd_ms_[j] = now_ms;
}

CommandResult JointServo::commandOne(uint8_t joint, double value,
                                     uint32_t now_ms) {
  if (joint >= 4) return CommandResult::kRejectedValue;
  if (fault_) return CommandResult::kRejectedFault;
  if (!armed_) return CommandResult::kRejectedDisarmed;
  if (std::isnan(value) || value == 0.0) {
    release(joint);
    last_cmd_ms_[joint] = now_ms;
    return CommandResult::kReleased;
  }
  if (!std::isfinite(value)) return CommandResult::kRejectedValue;
  const double mag = std::fabs(value);
  const float effort = static_cast<float>(mag > 1.0 ? 1.0 : mag);
  const int8_t joint_dir = value > 0.0 ? 1 : -1;
  cmd_[joint].on = true;
  cmd_[joint].dir = static_cast<int8_t>(joint_dir * cfg::JOINT_DIR_SIGN[joint]);
  cmd_[joint].effort = effort;
  last_cmd_ms_[joint] = now_ms;
  return CommandResult::kApplied;
}

void JointServo::tick(uint32_t now_ms) {
  if (!armed_ || fault_) {
    release_all();
    return;
  }
  for (uint8_t j = 0; j < 4; ++j) {
    if (now_ms - last_cmd_ms_[j] > cfg::MOTOR_WATCHDOG_MS) {
      release(j);
      last_cmd_ms_[j] = now_ms;
    }
  }
}
