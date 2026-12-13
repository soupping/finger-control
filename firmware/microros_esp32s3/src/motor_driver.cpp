#include "motor_driver.h"

namespace {

// One LEDC channel per motor: 0..3.
inline uint8_t pwm_channel(uint8_t motor) { return static_cast<uint8_t>(motor - 1); }

// Logical direction -> TB6612 IN1/IN2 levels, honoring the per-motor wiring
// invert flag.
inline void coil_levels(int8_t dir, bool invert, bool& in1, bool& in2) {
  const bool forward = (dir > 0) != invert;
  in1 = forward;
  in2 = !forward;
}

}  // namespace

void Tb6612Driver::begin() {
  // 1) Both STBY low before anything else is configured: the chips stay dead.
  for (uint8_t c = 0; c < 2; ++c) {
    pinMode(cfg::STBY_PINS[c], OUTPUT);
    digitalWrite(cfg::STBY_PINS[c], LOW);
  }
  // 2) All IN pins low.
  for (uint8_t m = 0; m < cfg::NUM_MOTORS; ++m) {
    pinMode(cfg::PINS[m].in1, OUTPUT);
    pinMode(cfg::PINS[m].in2, OUTPUT);
    digitalWrite(cfg::PINS[m].in1, LOW);
    digitalWrite(cfg::PINS[m].in2, LOW);
  }
  // 3) PWM channels attached at duty 0.
  for (uint8_t m = 1; m <= cfg::NUM_MOTORS; ++m) {
    ledcSetup(pwm_channel(m), cfg::PWM_FREQ_HZ, cfg::PWM_RES_BITS);
    ledcAttachPin(cfg::PINS[m - 1].pwm, pwm_channel(m));
    ledcWrite(pwm_channel(m), 0);
  }
  for (auto& a : active_) a = false;
}

void Tb6612Driver::motor_off(uint8_t motor) {
  ledcWrite(pwm_channel(motor), 0);
  digitalWrite(cfg::PINS[motor - 1].in1, LOW);
  digitalWrite(cfg::PINS[motor - 1].in2, LOW);
  active_[motor - 1] = false;
}

void Tb6612Driver::update_stby() {
  for (uint8_t chip = 0; chip < 2; ++chip) {
    bool any = false;
    for (uint8_t m = 0; m < cfg::NUM_MOTORS; ++m) {
      if (active_[m] && cfg::CHIP_OF[m] == chip) {
        any = true;
        break;
      }
    }
    digitalWrite(cfg::STBY_PINS[chip], any ? HIGH : LOW);
  }
}

void Tb6612Driver::drive(uint8_t motor, int8_t dir) {
  if (motor < 1 || motor > cfg::NUM_MOTORS) return;
  drive(motor, dir, cfg::PWM_DUTY_OF_MOTOR[motor - 1]);
}

void Tb6612Driver::drive(uint8_t motor, int8_t dir, uint8_t duty) {
  if (motor < 1 || motor > cfg::NUM_MOTORS || dir == 0) return;
  if (duty == 0) {
    coast(motor);
    return;
  }
  bool in1 = false;
  bool in2 = false;
  coil_levels(dir, cfg::INVERT_DIRECTION[motor - 1], in1, in2);
  digitalWrite(cfg::PINS[motor - 1].in1, in1 ? HIGH : LOW);
  digitalWrite(cfg::PINS[motor - 1].in2, in2 ? HIGH : LOW);
  active_[motor - 1] = true;
  update_stby();
  ledcWrite(pwm_channel(motor), duty);
}

void Tb6612Driver::coast(uint8_t motor) {
  if (motor < 1 || motor > cfg::NUM_MOTORS) return;
  motor_off(motor);
  update_stby();
}

void Tb6612Driver::stopAll() {
  for (uint8_t m = 1; m <= cfg::NUM_MOTORS; ++m) motor_off(m);
  for (uint8_t c = 0; c < 2; ++c) digitalWrite(cfg::STBY_PINS[c], LOW);
}
