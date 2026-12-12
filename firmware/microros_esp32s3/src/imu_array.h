#pragma once
// Hardware I2C + TCA9548A CH0..CH3 acquisition task (pinned to core 0).
#include <Arduino.h>

#include <atomic>

#include "config.h"

// Fixed-size, trivially copyable per-channel snapshot. ImuDiagnostic carries
// the exact acquisition stage; snapshot only tells whether these numbers are
// safe to publish.
struct ImuSnapshot {
  uint32_t seq = 0;   // increments on every stored sample OR failed read
  int64_t t_us = 0;   // esp_timer_get_time() taken at read completion
  bool valid = false; // false: never trust or send the numbers below
  float accel_mps2[3] = {0, 0, 0};  // SI: m/s^2, raw sensor axes
  float gyro_rad_s[3] = {0, 0, 0};  // SI: rad/s, raw sensor axes
  float temp_c = 0.0f;
};

// Last acquisition outcome for a channel.
enum class ImuDiagState : uint8_t {
  kOk = 0,                // last sample read succeeded and is stored valid
  kNoSample = 1,          // waiting: no valid sample since configuration
  kMuxFailure = 2,        // TCA channel select or closing write failed
  kNoAck = 3,             // neither 0x68 nor 0x69 acknowledged
  kBothAck = 4,           // both 0x68 and 0x69 acknowledged
  kWhoReadFailed = 5,     // WHO_AM_I read transaction failed
  kWhoUnsupported = 6,    // WHO_AM_I is not 0x68/0x70/0x71
  kConfigFailed = 7,      // configuration write or readback failed
  kSampleReadFailed = 8,  // sample burst read failed after a good mux select
};

// Read-only copy of one channel's last outcome:
//   state    = ImuDiagState value above
//   address  = sensor address used by that outcome, 0 when no sensor
//              transaction ran
//   who      = WHO_AM_I byte when known, 0 otherwise
//   sequence = ImuSnapshot::seq, the number of acquisition outcomes so far
struct ImuDiagnostic {
  uint8_t state = static_cast<uint8_t>(ImuDiagState::kNoSample);
  uint8_t address = 0;
  uint8_t who = 0;
  uint32_t sequence = 0;
};

class ImuArray {
 public:
  ImuArray();

  // Create and pin the acquisition task to core 0. Returns false only when the
  // task could not be created.
  bool startTask();

  // Copy one channel snapshot under a short critical section.
  bool snapshot(uint8_t channel, ImuSnapshot& out) const;

  // Copy the last outcome for one channel under the same critical section, so
  // state/address/who/sequence always describe one consistent transaction.
  ImuDiagnostic diagnostic(uint8_t channel) const;

 private:
  static void taskEntry(void* arg);
  void taskRun();
  void initBusAndSensors();
  bool initChannel(uint8_t channel);
  bool pollChannel(uint8_t channel);
  void retryFailedChannel(uint32_t now_ms);
  void setChannelState(uint8_t channel, bool ready, ImuDiagState state,
                       uint8_t address, uint8_t who);
  void store(uint8_t channel, const ImuSnapshot& s, ImuDiagState state,
             uint8_t address, uint8_t who);

  mutable portMUX_TYPE lock_ = portMUX_INITIALIZER_UNLOCKED;
  ImuSnapshot snap_[cfg::IMU_COUNT]{};

  // All fields below are written by the acquisition task; diagnostic() and
  // snapshot() copy them under lock_.
  bool ready_[cfg::IMU_COUNT] = {};
  uint32_t next_seq_[cfg::IMU_COUNT] = {};
  uint8_t addresses_[cfg::IMU_COUNT] = {};
  uint8_t who_[cfg::IMU_COUNT] = {};
  ImuDiagState diag_state_[cfg::IMU_COUNT];
  uint8_t diag_address_[cfg::IMU_COUNT] = {};
  uint8_t diag_who_[cfg::IMU_COUNT] = {};

  // Task-private retry bookkeeping (never read by the main loop).
  uint8_t sample_fail_[cfg::IMU_COUNT] = {};
  uint32_t next_retry_ms_[cfg::IMU_COUNT] = {};
  bool bus_ready_ = false;
  std::atomic<bool> started_{false};
};

extern ImuArray g_imu;
