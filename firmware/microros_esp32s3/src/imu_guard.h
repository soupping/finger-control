#pragma once
// Per-IMU plausibility guard. A single spike is dropped; two consecutive
// samples at or above 2 g (or at/below 0.25 g, or non-finite) trip a bus
// recovery request. Moving the finger can briefly spike, so two consecutive
// anomalous samples are required before resetting the I2C bus.
#include <cmath>
#include <cstdint>

#include "config.h"

class ImuGuard {
 public:
  enum class Result : uint8_t { Accept, Drop, Reset };

  Result observe(bool read_ok, const float* accel_mps2) {
    if (!read_ok || accel_mps2 == nullptr) {
      streak_ = 0;
      return Result::Drop;
    }
    const float x = accel_mps2[0];
    const float y = accel_mps2[1];
    const float z = accel_mps2[2];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
      return recordSevere();
    }
    const float norm2 = x * x + y * y + z * z;
    if (norm2 >= kTripHighMps2 * kTripHighMps2 ||
        norm2 <= kTripLowMps2 * kTripLowMps2) {
      return recordSevere();
    }
    streak_ = 0;
    // 0.5..1.5 g keeps real finger motion while rejecting an unset or shifted
    // sensor range without immediately resetting the bus.
    return (norm2 >= kFloorMps2 * kFloorMps2 &&
            norm2 <= kCeilingMps2 * kCeilingMps2)
               ? Result::Accept
               : Result::Drop;
  }

  void clear() { streak_ = 0; }
  uint8_t streak() const { return streak_; }

  static constexpr float kTripHighG = 2.0f;
  static constexpr float kTripLowG = 0.25f;
  static constexpr float kFloorG = 0.5f;
  static constexpr float kCeilingG = 1.5f;
  static constexpr uint8_t kStreakToReset = 2;

 private:
  Result recordSevere() {
    if (++streak_ >= kStreakToReset) {
      streak_ = 0;
      return Result::Reset;
    }
    return Result::Drop;
  }

  static constexpr float kTripHighMps2 = kTripHighG * cfg::IMU_G_MPS2;
  static constexpr float kTripLowMps2 = kTripLowG * cfg::IMU_G_MPS2;
  static constexpr float kFloorMps2 = kFloorG * cfg::IMU_G_MPS2;
  static constexpr float kCeilingMps2 = kCeilingG * cfg::IMU_G_MPS2;

  uint8_t streak_ = 0;
};
