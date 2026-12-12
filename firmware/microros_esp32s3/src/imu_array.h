#pragma once
// Dual hardware I2C (Wire + Wire1) four-IMU serial acquisition task (core 0).
#include <Arduino.h>

#include <atomic>

#include "config.h"
#include "imu_guard.h"

// Fixed-size, trivially copyable per-link snapshot. ImuDiagnostic carries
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

// Last acquisition outcome for a link (link1..link4 -> index 0..3).
enum class ImuDiagState : uint8_t {
  kOk = 0,                // last sample read succeeded and passed guard
  kNoSample = 1,          // waiting: no valid sample since configuration
  kBusFailure = 2,        // hardware I2C bus initialization failed
  kNoAck = 3,             // configured sensor address did not acknowledge
  kBothAck = 4,           // reserved (legacy TCA diagnostic code)
  kWhoReadFailed = 5,     // WHO_AM_I read transaction failed
  kWhoUnsupported = 6,    // WHO_AM_I is not 0x68/0x70/0x71
  kConfigFailed = 7,      // configuration write or readback failed
  kSampleReadFailed = 8,  // sample burst read failed after retries
  kAccelAnomaly = 9,      // sample rejected by ImuGuard (norm out of band / >= 2g)
};

// Read-only copy of one link's last outcome:
//   state    = ImuDiagState value above
//   address  = sensor I2C address (0x68 or 0x69), 0 when bus is unavailable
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

  // Copy one link snapshot (link = 0..3 for link1..link4) under a short lock.
  bool snapshot(uint8_t link, ImuSnapshot& out) const;

  // Copy the last outcome for one link under the same critical section, so
  // state/address/who/sequence always describe one consistent transaction.
  ImuDiagnostic diagnostic(uint8_t link) const;

 private:
  static void taskEntry(void* arg);
  void taskRun();
  void initBusesAndSensors();
  bool initBus(uint8_t bus);
  bool initLink(uint8_t link);
  bool verifyConfig(uint8_t link, bool& mismatch);
  bool pollLink(uint8_t link, bool& bus_reset_requested);
  void resetBus(uint8_t bus, uint8_t trigger_link, const char* reason);
  void retryFailedLinks(uint32_t now_ms);
  void setLinkState(uint8_t link, bool ready, ImuDiagState state,
                    uint8_t address, uint8_t who);
  void store(uint8_t link, const ImuSnapshot& s, ImuDiagState state,
             uint8_t address, uint8_t who);

  mutable portMUX_TYPE lock_ = portMUX_INITIALIZER_UNLOCKED;
  ImuSnapshot snap_[cfg::IMU_COUNT]{};

  // All fields below are written by the acquisition task; diagnostic() and
  // snapshot() copy them under lock_.
  bool ready_[cfg::IMU_COUNT] = {};
  uint32_t next_seq_[cfg::IMU_COUNT] = {};
  uint8_t who_[cfg::IMU_COUNT] = {};
  ImuDiagState diag_state_[cfg::IMU_COUNT];
  uint8_t diag_address_[cfg::IMU_COUNT] = {};
  uint8_t diag_who_[cfg::IMU_COUNT] = {};

  // Task-private retry, guard, and bus recovery bookkeeping.
  ImuGuard guard_[cfg::IMU_COUNT]{};
  uint8_t sample_fail_[cfg::IMU_COUNT] = {};
  uint32_t next_retry_ms_[cfg::IMU_COUNT] = {};
  uint32_t last_bus_reset_ms_[2] = {};
  uint32_t bus_reset_count_[2] = {};
  bool bus_ready_[2] = {};
  bool bus_reset_pending_[2] = {};
  uint32_t sweep_count_ = 0;
  std::atomic<bool> started_{false};
};

extern ImuArray g_imu;
