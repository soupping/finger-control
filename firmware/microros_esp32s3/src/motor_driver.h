#pragma once
#include <Arduino.h>

#include "config.h"

// TB6612 backend: four channels across two chips (U3: M1/M2, U4: M3/M4).
// Every chip's STBY is raised only while one of its motors is driven, and all
// PWM channels rest at 0 with IN1/IN2 low, so a stopped firmware leaves the
// bridge outputs dead.
class Tb6612Driver {
 public:
  // Boot sequence: both STBY low first, then IN pins low, then PWM channels
  // attached at duty 0.
  void begin();

  // Energize motor 1..4 in the given direction (+1/-1) at explicit PWM duty (1..255)
  // or cfg::PWM_DUTY_OF_MOTOR[motor-1].
  void drive(uint8_t motor, int8_t dir);
  void drive(uint8_t motor, int8_t dir, uint8_t duty);

  // Release one motor (PWM 0, IN low, STBY low when the chip is idle).
  void coast(uint8_t motor);

  // Safety idle: all PWM 0, all IN low, both STBY low.
  void stopAll();

 private:
  void motor_off(uint8_t motor);
  void update_stby();

  bool active_[cfg::NUM_MOTORS] = {};
};
