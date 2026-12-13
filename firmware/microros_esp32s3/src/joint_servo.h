#pragma once
// Joint servo state machine: arm latch, per-joint receipt watchdog, and direct
// motor direction commands (all position/travel limits live in ROS).
#include <cstdint>

#include "config.h"

struct MotorCommand {
  bool on = false;
  int8_t dir = 1;      // motor-space direction, valid while on
  float effort = 0.0f; // normalized magnitude in (0, 1], valid while on
};

enum class CommandResult : uint8_t {
  kApplied,           // non-zero finite command applied
  kReleased,          // NaN or 0 target: this joint released immediately
  kRejectedDisarmed,  // arm latch down: ignored
  kRejectedFault,     // latched fault: ignored
  kRejectedValue,     // infinity or bad joint index
};

class JointServo {
 public:
  void begin(uint32_t now_ms);
  bool arm(uint32_t now_ms);
  void stopAll(uint32_t now_ms);

  // Direct drive command for one joint: >0 forward, <0 reverse, 0 or NaN releases.
  CommandResult commandOne(uint8_t joint, double value, uint32_t now_ms);

  // Per-joint receipt watchdog check.
  void tick(uint32_t now_ms);

  const MotorCommand& motor(uint8_t joint) const { return cmd_[joint]; }
  bool armed() const { return armed_; }
  bool fault() const { return fault_; }
  // Active joint-space drive effort in [-1, +1] for /finger/motors/state.
  float position(uint8_t joint) const {
    if (!cmd_[joint].on) return 0.0f;
    return static_cast<float>(cmd_[joint].dir * cfg::JOINT_DIR_SIGN[joint]) *
           cmd_[joint].effort;
  }

 private:
  void release(uint8_t joint);
  void release_all();

  MotorCommand cmd_[4] = {};
  uint32_t last_cmd_ms_[4] = {};
  bool armed_ = false;
  bool fault_ = false;
};
