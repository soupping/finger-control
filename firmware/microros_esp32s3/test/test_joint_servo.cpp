// Host-side check for JointServo (build and run from firmware/microros_esp32s3):
//   g++ -std=c++17 -Wall -Wextra -Isrc -Iinclude test/test_joint_servo.cpp src/joint_servo.cpp -o /tmp/test_joint_servo
//   /tmp/test_joint_servo
#include <cmath>
#include <cstdio>

#include "joint_servo.h"

namespace {

int g_failures = 0;

void check(bool condition, const char* what) {
  if (condition) return;
  std::printf("FAIL: %s\n", what);
  ++g_failures;
}

}  // namespace

int main() {
  JointServo servo;
  servo.begin(0);

  check(!servo.armed(), "boots disarmed");
  check(servo.commandOne(0, 1.0, 10) == CommandResult::kRejectedDisarmed,
        "disarmed command ignored");

  check(servo.arm(100), "arm succeeds");
  check(servo.armed(), "arm latch set");

  check(servo.commandOne(0, 1.0, 110) == CommandResult::kApplied,
        "positive command applied");
  servo.tick(120);
  check(servo.motor(0).on && servo.motor(0).dir == cfg::JOINT_DIR_SIGN[0],
        "axis 0 drives forward");
  check(servo.position(0) == 1.0f, "state reflects +1 drive");

  // Repeated arm keeps active motion unchanged.
  check(servo.arm(130), "repeated arm succeeds");
  check(servo.motor(0).on, "repeated arm keeps motor running");

  // NaN or 0 releases only its own axis.
  check(servo.commandOne(1, -1.0, 140) == CommandResult::kApplied,
        "axis 1 negative command applied");
  servo.tick(150);
  check(servo.motor(1).on && servo.motor(1).dir == -cfg::JOINT_DIR_SIGN[1],
        "axis 1 drives reverse");
  check(servo.commandOne(0, NAN, 160) == CommandResult::kReleased,
        "NaN releases axis 0");
  check(!servo.motor(0).on && servo.position(0) == 0.0f,
        "axis 0 off after NaN");
  check(servo.motor(1).on, "NaN leaves axis 1 running");

  check(servo.commandOne(1, 0.0, 170) == CommandResult::kReleased,
        "0.0 releases axis 1");
  check(!servo.motor(1).on, "axis 1 off after 0.0");

  // Infinity and bad joint index are rejected without touching other axes.
  check(servo.commandOne(1, -1.0, 180) == CommandResult::kApplied,
        "axis 1 restarted");
  check(servo.commandOne(1, INFINITY, 200) == CommandResult::kRejectedValue,
        "+Inf rejected");
  check(servo.commandOne(1, -INFINITY, 200) == CommandResult::kRejectedValue,
        "-Inf rejected");
  check(servo.commandOne(9, 1.0, 200) == CommandResult::kRejectedValue,
        "bad joint index rejected");
  check(servo.motor(1).on, "rejections leave axis 1 untouched");

  // Independent 150 ms receipt watchdog per axis.
  check(servo.commandOne(2, 1.0, 300) == CommandResult::kApplied,
        "axis 2 command applied");
  check(servo.commandOne(3, 1.0, 451) == CommandResult::kApplied,
        "axis 3 command applied");
  servo.tick(451);
  check(!servo.motor(1).on, "stale axis 1 released");
  check(!servo.motor(2).on, "stale axis 2 released");
  check(servo.armed(), "watchdog release keeps arm latch");
  check(servo.motor(3).on, "fresh axis 3 keeps running");

  // Stale axis can be driven again without re-arming.
  check(servo.commandOne(1, 1.0, 500) == CommandResult::kApplied,
        "stale axis accepts new command");
  servo.tick(510);
  check(servo.motor(1).on, "axis 1 drives again while armed");

  // Proportional effort scaling in (0, 1] and clamping above 1.0.
  check(servo.commandOne(0, 0.5, 520) == CommandResult::kApplied,
        "fractional positive command applied");
  check(servo.motor(0).on && std::fabs(servo.motor(0).effort - 0.5f) < 1e-6f,
        "effort reflects 0.5");
  check(std::fabs(servo.position(0) - 0.5f) < 1e-6f,
        "state reflects +0.5 effort");
  check(servo.commandOne(0, -2.5, 530) == CommandResult::kApplied,
        "over-unity negative command clamped");
  check(servo.motor(0).dir == -cfg::JOINT_DIR_SIGN[0] &&
            std::fabs(servo.motor(0).effort - 1.0f) < 1e-6f,
        "effort clamped to 1.0");
  check(servo.commandOne(0, 0.0, 540) == CommandResult::kReleased,
        "0.0 releases after fractional command");

  servo.stopAll(1000);
  check(!servo.armed(), "stop drops arm latch");
  check(!servo.fault(), "stop clears fault");
  check(!servo.motor(0).on && !servo.motor(1).on && !servo.motor(2).on &&
            !servo.motor(3).on,
        "stop releases every axis");

  if (g_failures == 0) {
    std::printf("joint_servo host checks passed\n");
    return 0;
  }
  std::printf("%d checks failed\n", g_failures);
  return 1;
}
