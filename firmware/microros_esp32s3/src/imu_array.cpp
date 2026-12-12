#include "imu_array.h"

#include <cmath>

#include <driver/gpio.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include <Wire.h>

#include "imu_codec.h"

namespace {
constexpr uint8_t MPU_REG_SMPLRT_DIV = 0x19;
constexpr uint8_t MPU_REG_CONFIG = 0x1A;
constexpr uint8_t MPU_REG_GYRO_CONFIG = 0x1B;
constexpr uint8_t MPU_REG_ACCEL_CONFIG = 0x1C;
constexpr uint8_t MPU_REG_ACCEL_CONFIG2 = 0x1D;
constexpr uint8_t MPU_REG_ACCEL_XOUT_H = 0x3B;  // 14-byte burst: accel, temp, gyro
constexpr uint8_t MPU_REG_PWR_MGMT_1 = 0x6B;
constexpr uint8_t MPU_REG_PWR_MGMT_2 = 0x6C;
constexpr uint8_t MPU_REG_WHO_AM_I = 0x75;
constexpr size_t MPU_BURST_BYTES = 14;

constexpr uint8_t MPU_VAL_RESET = 0x80;
constexpr uint8_t MPU_VAL_WAKE = 0x01;       // clock from gyro X
constexpr uint8_t MPU_VAL_NO_STANDBY = 0x00;
constexpr uint8_t MPU_VAL_DLPF = 0x03;       // 44/41 Hz DLPF (1 kHz internal)
constexpr uint8_t MPU_VAL_GYRO_500 = 0x08;   // +/-500 dps
constexpr uint8_t MPU_VAL_ACCEL_4G = 0x08;   // +/-4 g

constexpr uint8_t MAX_READ_RETRIES = 2;      // up to 3 total attempts per poll
constexpr uint8_t MAX_INIT_ATTEMPTS = 2;     // retry once during bus init
constexpr uint8_t SAMPLE_FAILURES_BEFORE_REINIT = 5;
constexpr uint32_t RETRY_BASE_MS = 1000;
constexpr uint32_t RETRY_STAGGER_MS = 250;
constexpr uint32_t BUS_RESET_COOLDOWN_MS = 1000;
// Staggered register consistency check: one link every 12 sweeps (~240 ms),
// so every link is verified about once per second at 50 Hz.
constexpr uint32_t CONFIG_CHECK_SWEEPS = 12;

constexpr uint32_t IMU_TASK_STACK_BYTES = 6144;
// Above Arduino loopTask (priority 1): the task blocks in vTaskDelayUntil()
// every sweep, so a higher priority still lets core 0 idle normally.
constexpr UBaseType_t IMU_TASK_PRIORITY = 2;

TwoWire& wireOf(uint8_t bus) { return bus == 0 ? Wire : Wire1; }

bool isMpu6500(uint8_t who) { return who == 0x70 || who == 0x71; }

bool probe(TwoWire& wire, uint8_t addr) {
  wire.beginTransmission(addr);
  return wire.endTransmission(true) == 0;
}

bool writeReg(TwoWire& wire, uint8_t addr, uint8_t reg, uint8_t value) {
  wire.beginTransmission(addr);
  wire.write(reg);
  wire.write(value);
  return wire.endTransmission(true) == 0;
}

bool readRegs(TwoWire& wire, uint8_t addr, uint8_t reg, uint8_t* data,
              size_t size) {
  wire.beginTransmission(addr);
  wire.write(reg);
  if (wire.endTransmission(false) != 0) return false;
  if (wire.requestFrom(static_cast<uint16_t>(addr), size, true) != size) {
    return false;
  }
  for (size_t i = 0; i < size; ++i) {
    data[i] = static_cast<uint8_t>(wire.read());
  }
  return true;
}

bool readRegsRetry(TwoWire& wire, uint8_t addr, uint8_t reg, uint8_t* data,
                   size_t size) {
  for (uint8_t attempt = 0; attempt <= MAX_READ_RETRIES; ++attempt) {
    if (readRegs(wire, addr, reg, data, size)) {
      return true;
    }
    if (attempt < MAX_READ_RETRIES) {
      delayMicroseconds(250);
    }
  }
  return false;
}

bool writeRegRetry(TwoWire& wire, uint8_t addr, uint8_t reg, uint8_t value) {
  for (uint8_t attempt = 0; attempt <= MAX_READ_RETRIES; ++attempt) {
    if (writeReg(wire, addr, reg, value)) {
      return true;
    }
    if (attempt < MAX_READ_RETRIES) {
      delayMicroseconds(250);
    }
  }
  return false;
}

bool readBurstWithRetry(TwoWire& wire, uint8_t addr, uint8_t* data,
                        size_t size) {
  return readRegsRetry(wire, addr, MPU_REG_ACCEL_XOUT_H, data, size);
}

// Clock out 9 SCL pulses and a STOP condition in open-drain mode to free any
// slave holding SDA low before re-attaching the hardware I2C peripheral.
void recoverI2cPins(uint8_t bus) {
  const gpio_num_t sda = static_cast<gpio_num_t>(cfg::IMU_SDA_PIN[bus]);
  const gpio_num_t scl = static_cast<gpio_num_t>(cfg::IMU_SCL_PIN[bus]);
  gpio_reset_pin(sda);
  gpio_reset_pin(scl);
  gpio_set_level(sda, 1);
  gpio_set_level(scl, 1);
  gpio_set_direction(sda, GPIO_MODE_INPUT_OUTPUT_OD);
  gpio_set_direction(scl, GPIO_MODE_INPUT_OUTPUT_OD);
  gpio_pullup_en(sda);
  gpio_pullup_en(scl);
  delayMicroseconds(10);

  if (gpio_get_level(sda) == 0) {
    for (int i = 0; i < 9; ++i) {
      if (gpio_get_level(sda) != 0) break;
      gpio_set_level(scl, 0);
      delayMicroseconds(10);
      gpio_set_level(scl, 1);
      delayMicroseconds(10);
    }
    // Generate STOP only after clocking out a wedged slave.
    gpio_set_level(sda, 0);
    delayMicroseconds(10);
    gpio_set_level(scl, 1);
    delayMicroseconds(10);
    gpio_set_level(sda, 1);
    delayMicroseconds(10);
  }
  gpio_reset_pin(sda);
  gpio_reset_pin(scl);
}

uint32_t retryDelayMs(uint8_t link) {
  return RETRY_BASE_MS + RETRY_STAGGER_MS * link;
}

uint32_t nowMs() { return static_cast<uint32_t>(millis()); }

bool due(uint32_t now_ms, uint32_t deadline_ms) {
  return static_cast<int32_t>(now_ms - deadline_ms) >= 0;
}

bool finite3(const float v[3]) {
  return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
}

}  // namespace

ImuArray::ImuArray() {
  for (uint8_t link = 0; link < cfg::IMU_COUNT; ++link) {
    diag_state_[link] = ImuDiagState::kNoSample;
  }
}

ImuArray g_imu;

bool ImuArray::startTask() {
  if (started_.load(std::memory_order_acquire)) return true;
  TaskHandle_t handle = nullptr;
  // Pin to core 1 (off Wi-Fi/lwIP core 0) so RF interrupts never starve I2C.
  const BaseType_t ok =
      xTaskCreatePinnedToCore(taskEntry, "imu4acq", IMU_TASK_STACK_BYTES, this,
                              IMU_TASK_PRIORITY, &handle, 1 /* core 1 */);
  return ok == pdPASS;
}

bool ImuArray::snapshot(uint8_t link, ImuSnapshot& out) const {
  if (link >= cfg::IMU_COUNT) return false;
  portENTER_CRITICAL(&lock_);
  out = snap_[link];
  portEXIT_CRITICAL(&lock_);
  return true;
}

ImuDiagnostic ImuArray::diagnostic(uint8_t link) const {
  ImuDiagnostic out;
  if (link >= cfg::IMU_COUNT) return out;
  portENTER_CRITICAL(&lock_);
  out.state = static_cast<uint8_t>(diag_state_[link]);
  out.address = diag_address_[link];
  out.who = diag_who_[link];
  out.sequence = snap_[link].seq;
  portEXIT_CRITICAL(&lock_);
  return out;
}

void ImuArray::taskEntry(void* arg) {
  static_cast<ImuArray*>(arg)->taskRun();
  vTaskDelete(nullptr);
}

void ImuArray::taskRun() {
  initBusesAndSensors();
  const TickType_t period = pdMS_TO_TICKS(cfg::IMU_SWEEP_PERIOD_MS);
  TickType_t last_wake = xTaskGetTickCount();
  for (;;) {
    bool reset_bus[2] = {false, false};
    uint8_t reset_trigger[2] = {0, 0};
    const char* reset_reason[2] = {nullptr, nullptr};

    // Single-task serial polling across both buses eliminates the bus-to-bus
    // crosstalk observed when two FreeRTOS tasks drove Wire and Wire1 at once.
    for (uint8_t bus = 0; bus < 2; ++bus) {
      if (!bus_ready_[bus]) continue;
      for (uint8_t link = 0; link < cfg::IMU_COUNT; ++link) {
        if (cfg::IMU_BUS_OF_LINK[link] != bus || !ready_[link]) continue;
        bool want_reset = false;
        (void)pollLink(link, want_reset);
        if (want_reset && !reset_bus[bus]) {
          reset_bus[bus] = true;
          reset_trigger[bus] = link;
          reset_reason[bus] = "accel norm anomaly (2x out of band)";
        }
      }
    }

    // Periodic register readback check on one ready link at a time.
    ++sweep_count_;
    if (sweep_count_ % CONFIG_CHECK_SWEEPS == 0) {
      const uint8_t check_link =
          static_cast<uint8_t>((sweep_count_ / CONFIG_CHECK_SWEEPS) % cfg::IMU_COUNT);
      const uint8_t bus = cfg::IMU_BUS_OF_LINK[check_link];
      if (bus_ready_[bus] && ready_[check_link] && !reset_bus[bus]) {
        bool mismatch = false;
        if (verifyConfig(check_link, mismatch) && mismatch) {
          reset_bus[bus] = true;
          reset_trigger[bus] = check_link;
          reset_reason[bus] = "register config drift";
        }
      }
    }

    // Service immediate or deferred bus resets (with cooldown protection).
    const uint32_t now_ms = nowMs();
    for (uint8_t bus = 0; bus < 2; ++bus) {
      if (reset_bus[bus]) {
        resetBus(bus, reset_trigger[bus], reset_reason[bus]);
      } else if (bus_reset_pending_[bus] &&
                 now_ms - last_bus_reset_ms_[bus] >= BUS_RESET_COOLDOWN_MS) {
        resetBus(bus, 0, "deferred bus recovery");
      }
    }

    // Re-initialize any individual failed links whose retry timer has expired.
    retryFailedLinks(nowMs());

    const TickType_t now = xTaskGetTickCount();
    if (static_cast<TickType_t>(now - last_wake) >= period) {
      last_wake = now;
      vTaskDelay(pdMS_TO_TICKS(1));
    } else {
      vTaskDelayUntil(&last_wake, period);
    }
  }
}

void ImuArray::initBusesAndSensors() {
  for (uint8_t link = 0; link < cfg::IMU_COUNT; ++link) {
    who_[link] = 0;
    sample_fail_[link] = 0;
    next_retry_ms_[link] = 0;
    guard_[link].clear();
    setLinkState(link, false, ImuDiagState::kNoSample,
                 cfg::IMU_ADDR_OF_LINK[link], 0);
  }
  const uint32_t now_ms = nowMs();
  for (uint8_t bus = 0; bus < 2; ++bus) {
    last_bus_reset_ms_[bus] = now_ms - BUS_RESET_COOLDOWN_MS;
    bus_reset_pending_[bus] = false;
    (void)initBus(bus);
  }
  // Allow sensor gyros and range-scaled outputs to settle after soft reset.
  vTaskDelay(pdMS_TO_TICKS(50));

  const uint32_t after_ms = nowMs();
  for (uint8_t link = 0; link < cfg::IMU_COUNT; ++link) {
    if (!ready_[link]) next_retry_ms_[link] = after_ms + retryDelayMs(link);
  }
  started_.store(true, std::memory_order_release);
}

bool ImuArray::initBus(uint8_t bus) {
  TwoWire& wire = wireOf(bus);
  if (bus_ready_[bus]) {
    wire.end();
    recoverI2cPins(bus);
  }
  // Initialize sensors at 100 kHz for robustness, then switch to 400 kHz.
  bus_ready_[bus] =
      wire.begin(cfg::IMU_SDA_PIN[bus], cfg::IMU_SCL_PIN[bus], cfg::IMU_INIT_HZ);
  if (!bus_ready_[bus]) {
    Serial.printf("IMU: bus%u begin failed (sda=%d scl=%d)\n",
                  static_cast<unsigned>(bus), cfg::IMU_SDA_PIN[bus],
                  cfg::IMU_SCL_PIN[bus]);
    for (uint8_t link = 0; link < cfg::IMU_COUNT; ++link) {
      if (cfg::IMU_BUS_OF_LINK[link] != bus) continue;
      guard_[link].clear();
      sample_fail_[link] = 0;
      setLinkState(link, false, ImuDiagState::kBusFailure, 0, 0);
    }
    return false;
  }
  (void)wire.setTimeOut(cfg::IMU_I2C_TIMEOUT_MS);
  vTaskDelay(pdMS_TO_TICKS(5));
  Serial.printf("IMU: bus%u init @%u Hz (sda=%d[%d] scl=%d[%d])\n",
                static_cast<unsigned>(bus),
                static_cast<unsigned>(cfg::IMU_INIT_HZ),
                cfg::IMU_SDA_PIN[bus],
                gpio_get_level(static_cast<gpio_num_t>(cfg::IMU_SDA_PIN[bus])),
                cfg::IMU_SCL_PIN[bus],
                gpio_get_level(static_cast<gpio_num_t>(cfg::IMU_SCL_PIN[bus])));

  for (uint8_t link = 0; link < cfg::IMU_COUNT; ++link) {
    if (cfg::IMU_BUS_OF_LINK[link] != bus) continue;
    guard_[link].clear();
    sample_fail_[link] = 0;
    bool ok = false;
    for (uint8_t attempt = 0; attempt < MAX_INIT_ATTEMPTS && !ok; ++attempt) {
      ok = initLink(link);
      if (!ok && attempt + 1 < MAX_INIT_ATTEMPTS) {
        vTaskDelay(pdMS_TO_TICKS(20));
      }
    }
  }
  (void)wire.setClock(cfg::IMU_I2C_HZ);
  return true;
}

bool ImuArray::initLink(uint8_t link) {
  const uint8_t bus = cfg::IMU_BUS_OF_LINK[link];
  const uint8_t addr = cfg::IMU_ADDR_OF_LINK[link];
  TwoWire& wire = wireOf(bus);

  who_[link] = 0;
  sample_fail_[link] = 0;
  guard_[link].clear();

  bool ack = false;
  for (uint8_t attempt = 0; attempt <= MAX_READ_RETRIES && !ack; ++attempt) {
    ack = probe(wire, addr);
    if (!ack && attempt < MAX_READ_RETRIES) delayMicroseconds(300);
  }
  if (!ack) {
    setLinkState(link, false, ImuDiagState::kNoAck, addr, 0);
    Serial.printf("IMU: link%u fail no_ack (bus%u 0x%02x)\n",
                  static_cast<unsigned>(link + 1), static_cast<unsigned>(bus),
                  static_cast<unsigned>(addr));
    return false;
  }

  uint8_t who = 0;
  if (!readRegsRetry(wire, addr, MPU_REG_WHO_AM_I, &who, 1)) {
    setLinkState(link, false, ImuDiagState::kWhoReadFailed, addr, 0);
    Serial.printf("IMU: link%u fail who_read (bus%u 0x%02x)\n",
                  static_cast<unsigned>(link + 1), static_cast<unsigned>(bus),
                  static_cast<unsigned>(addr));
    return false;
  }
  who_[link] = who;
  if (who != 0x68 && who != 0x70 && who != 0x71) {
    setLinkState(link, false, ImuDiagState::kWhoUnsupported, addr, who);
    Serial.printf("IMU: link%u fail who=0x%02x (bus%u 0x%02x)\n",
                  static_cast<unsigned>(link + 1), static_cast<unsigned>(who),
                  static_cast<unsigned>(bus), static_cast<unsigned>(addr));
    return false;
  }

  // Software reset to clear any corrupted registers or wedged accel offsets.
  if (!writeRegRetry(wire, addr, MPU_REG_PWR_MGMT_1, MPU_VAL_RESET)) {
    setLinkState(link, false, ImuDiagState::kConfigFailed, addr, who);
    Serial.printf("IMU: link%u fail soft_reset (bus%u 0x%02x)\n",
                  static_cast<unsigned>(link + 1), static_cast<unsigned>(bus),
                  static_cast<unsigned>(addr));
    return false;
  }
  vTaskDelay(pdMS_TO_TICKS(100));

  if (!writeRegRetry(wire, addr, MPU_REG_PWR_MGMT_1, MPU_VAL_WAKE)) {
    setLinkState(link, false, ImuDiagState::kConfigFailed, addr, who);
    Serial.printf("IMU: link%u fail wake (bus%u 0x%02x)\n",
                  static_cast<unsigned>(link + 1), static_cast<unsigned>(bus),
                  static_cast<unsigned>(addr));
    return false;
  }
  vTaskDelay(pdMS_TO_TICKS(20));

  bool ok = writeRegRetry(wire, addr, MPU_REG_PWR_MGMT_2, MPU_VAL_NO_STANDBY) &&
            writeRegRetry(wire, addr, MPU_REG_SMPLRT_DIV, cfg::IMU_SMPLRT_DIV) &&
            writeRegRetry(wire, addr, MPU_REG_CONFIG, MPU_VAL_DLPF) &&
            writeRegRetry(wire, addr, MPU_REG_GYRO_CONFIG, MPU_VAL_GYRO_500) &&
            writeRegRetry(wire, addr, MPU_REG_ACCEL_CONFIG, MPU_VAL_ACCEL_4G);
  if (ok && isMpu6500(who)) {
    ok = writeRegRetry(wire, addr, MPU_REG_ACCEL_CONFIG2, MPU_VAL_DLPF);
  }
  if (!ok) {
    setLinkState(link, false, ImuDiagState::kConfigFailed, addr, who);
    Serial.printf("IMU: link%u fail cfg_write (bus%u 0x%02x)\n",
                  static_cast<unsigned>(link + 1), static_cast<unsigned>(bus),
                  static_cast<unsigned>(addr));
    return false;
  }

  // Read back and verify all critical configuration registers.
  uint8_t config[4] = {};
  uint8_t pwr1 = 0;
  uint8_t accel2 = 0;
  const bool verify_ok =
      readRegsRetry(wire, addr, MPU_REG_SMPLRT_DIV, config, sizeof(config)) &&
      readRegsRetry(wire, addr, MPU_REG_PWR_MGMT_1, &pwr1, 1) &&
      (!isMpu6500(who) ||
       readRegsRetry(wire, addr, MPU_REG_ACCEL_CONFIG2, &accel2, 1));
  const bool match =
      verify_ok &&
      config[0] == cfg::IMU_SMPLRT_DIV &&
      config[1] == MPU_VAL_DLPF &&
      config[2] == MPU_VAL_GYRO_500 &&
      config[3] == MPU_VAL_ACCEL_4G &&
      pwr1 == MPU_VAL_WAKE &&
      (!isMpu6500(who) || (accel2 & 0x0Fu) == MPU_VAL_DLPF);
  if (!match) {
    setLinkState(link, false, ImuDiagState::kConfigFailed, addr, who);
    Serial.printf(
        "IMU: link%u fail cfg_verify ok=%d reg=[%02x %02x %02x %02x] pwr=%02x a2=%02x\n",
        static_cast<unsigned>(link + 1), verify_ok ? 1 : 0, config[0],
        config[1], config[2], config[3], pwr1, accel2);
    return false;
  }

  setLinkState(link, true, ImuDiagState::kNoSample, addr, who);
  Serial.printf("IMU: link%u ready (bus%u 0x%02x who=0x%02x)\n",
                static_cast<unsigned>(link + 1), static_cast<unsigned>(bus),
                static_cast<unsigned>(addr), static_cast<unsigned>(who));
  return true;
}

bool ImuArray::verifyConfig(uint8_t link, bool& mismatch) {
  mismatch = false;
  const uint8_t bus = cfg::IMU_BUS_OF_LINK[link];
  const uint8_t addr = cfg::IMU_ADDR_OF_LINK[link];
  const uint8_t who = who_[link];
  TwoWire& wire = wireOf(bus);

  uint8_t config[4] = {};
  uint8_t pwr1 = 0;
  uint8_t accel2 = 0;
  if (!readRegsRetry(wire, addr, MPU_REG_SMPLRT_DIV, config, sizeof(config)) ||
      !readRegsRetry(wire, addr, MPU_REG_PWR_MGMT_1, &pwr1, 1) ||
      (isMpu6500(who) &&
       !readRegsRetry(wire, addr, MPU_REG_ACCEL_CONFIG2, &accel2, 1))) {
    return false;  // transient I2C read failure; let poll retries handle it
  }
  const bool match =
      config[0] == cfg::IMU_SMPLRT_DIV &&
      config[1] == MPU_VAL_DLPF &&
      config[2] == MPU_VAL_GYRO_500 &&
      config[3] == MPU_VAL_ACCEL_4G &&
      pwr1 == MPU_VAL_WAKE &&
      (!isMpu6500(who) || (accel2 & 0x0Fu) == MPU_VAL_DLPF);
  mismatch = !match;
  return true;
}

void ImuArray::resetBus(uint8_t bus, uint8_t trigger_link, const char* reason) {
  const uint32_t now_ms = nowMs();
  if (now_ms - last_bus_reset_ms_[bus] < BUS_RESET_COOLDOWN_MS) {
    bus_reset_pending_[bus] = true;
    return;
  }
  last_bus_reset_ms_[bus] = now_ms;
  bus_reset_pending_[bus] = false;
  ++bus_reset_count_[bus];

  Serial.printf("IMU: resetting I2C bus %u (#%u, link%u: %s)\n",
                static_cast<unsigned>(bus),
                static_cast<unsigned>(bus_reset_count_[bus]),
                static_cast<unsigned>(trigger_link + 1),
                reason ? reason : "recovery");

  // Invalidate snapshots on this bus while resetting so stale data cannot slip out.
  for (uint8_t link = 0; link < cfg::IMU_COUNT; ++link) {
    if (cfg::IMU_BUS_OF_LINK[link] != bus) continue;
    ImuSnapshot blank;
    blank.seq = next_seq_[link] + 1;
    blank.valid = false;
    store(link, blank, ImuDiagState::kNoSample, cfg::IMU_ADDR_OF_LINK[link],
          who_[link]);
  }

  (void)initBus(bus);
  vTaskDelay(pdMS_TO_TICKS(30));

  const uint32_t after_ms = nowMs();
  for (uint8_t link = 0; link < cfg::IMU_COUNT; ++link) {
    if (cfg::IMU_BUS_OF_LINK[link] == bus && !ready_[link]) {
      next_retry_ms_[link] = after_ms + retryDelayMs(link);
    }
  }
}

void ImuArray::retryFailedLinks(uint32_t now_ms) {
  // If both links on a bus are down and due, recover the entire bus.
  for (uint8_t bus = 0; bus < 2; ++bus) {
    bool any_on_bus = false;
    bool all_down = true;
    bool any_due = false;
    uint8_t first_link = 0;
    for (uint8_t link = 0; link < cfg::IMU_COUNT; ++link) {
      if (cfg::IMU_BUS_OF_LINK[link] != bus) continue;
      if (!any_on_bus) first_link = link;
      any_on_bus = true;
      if (ready_[link]) all_down = false;
      if (!ready_[link] && due(now_ms, next_retry_ms_[link])) any_due = true;
    }
    if (any_on_bus && all_down && any_due) {
      resetBus(bus, first_link, "all sensors on bus offline");
      return;
    }
  }

  int best = -1;
  for (uint8_t link = 0; link < cfg::IMU_COUNT; ++link) {
    if (ready_[link] || !bus_ready_[cfg::IMU_BUS_OF_LINK[link]]) continue;
    if (best < 0 ||
        static_cast<int32_t>(next_retry_ms_[link] - next_retry_ms_[best]) < 0) {
      best = link;
    }
  }
  if (best < 0 || !due(now_ms, next_retry_ms_[best])) return;

  const uint8_t link = static_cast<uint8_t>(best);
  const uint8_t bus = cfg::IMU_BUS_OF_LINK[link];
  TwoWire& wire = wireOf(bus);
  (void)wire.setClock(cfg::IMU_INIT_HZ);
  const bool configured = initLink(link);
  (void)wire.setClock(cfg::IMU_I2C_HZ);
  if (!configured) {
    next_retry_ms_[link] = nowMs() + retryDelayMs(link);
  }
}

bool ImuArray::pollLink(uint8_t link, bool& bus_reset_requested) {
  bus_reset_requested = false;
  ImuSnapshot s;
  s.seq = next_seq_[link] + 1;
  const uint8_t bus = cfg::IMU_BUS_OF_LINK[link];
  const uint8_t addr = cfg::IMU_ADDR_OF_LINK[link];
  const uint8_t who = who_[link];
  TwoWire& wire = wireOf(bus);

  uint8_t raw[MPU_BURST_BYTES];
  const bool read_ok = readBurstWithRetry(wire, addr, raw, MPU_BURST_BYTES);
  if (read_ok) {
    s.t_us = esp_timer_get_time();
    imu_codec::decode(raw, who, s.accel_mps2, s.gyro_rad_s, s.temp_c);
  }

  const ImuGuard::Result guard_res =
      guard_[link].observe(read_ok, read_ok ? s.accel_mps2 : nullptr);

  if (!read_ok) {
    s.valid = false;
    store(link, s, ImuDiagState::kSampleReadFailed, addr, who);
    if (++sample_fail_[link] >= SAMPLE_FAILURES_BEFORE_REINIT) {
      sample_fail_[link] = 0;
      setLinkState(link, false, ImuDiagState::kSampleReadFailed, addr, who);
      next_retry_ms_[link] = nowMs() + retryDelayMs(link);
    }
    return false;
  }

  sample_fail_[link] = 0;

  if (guard_res == ImuGuard::Result::Reset) {
    s.valid = false;
    store(link, s, ImuDiagState::kAccelAnomaly, addr, who);
    const float norm_g =
        std::sqrt(s.accel_mps2[0] * s.accel_mps2[0] +
                  s.accel_mps2[1] * s.accel_mps2[1] +
                  s.accel_mps2[2] * s.accel_mps2[2]) /
        cfg::IMU_G_MPS2;
    Serial.printf("IMU: link%u accel anomaly %.2fg [%.2f,%.2f,%.2f] -> bus%u reset\n",
                  static_cast<unsigned>(link + 1), norm_g, s.accel_mps2[0],
                  s.accel_mps2[1], s.accel_mps2[2], static_cast<unsigned>(bus));
    bus_reset_requested = true;
    return false;
  }

  if (guard_res == ImuGuard::Result::Drop || !finite3(s.gyro_rad_s)) {
    s.valid = false;
    store(link, s, ImuDiagState::kAccelAnomaly, addr, who);
    return false;
  }

  s.valid = true;
  store(link, s, ImuDiagState::kOk, addr, who);
  return true;
}

void ImuArray::setLinkState(uint8_t link, bool ready, ImuDiagState state,
                            uint8_t address, uint8_t who) {
  portENTER_CRITICAL(&lock_);
  ready_[link] = ready;
  diag_state_[link] = state;
  diag_address_[link] = address;
  diag_who_[link] = who;
  portEXIT_CRITICAL(&lock_);
}

void ImuArray::store(uint8_t link, const ImuSnapshot& s, ImuDiagState state,
                     uint8_t address, uint8_t who) {
  portENTER_CRITICAL(&lock_);
  next_seq_[link] = s.seq;
  snap_[link] = s;
  diag_state_[link] = state;
  diag_address_[link] = address;
  diag_who_[link] = who;
  portEXIT_CRITICAL(&lock_);
}
