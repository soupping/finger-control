#pragma once
// Micro-ROS firmware configuration for ESP32-S3-DevKitC-1 N16R8.
// Hardware: 2x TB6612FNG (M1..M4), 2x hardware I2C (Wire GPIO8/9, Wire1 GPIO6/7)
// with 4x MPU6050/6500 (0x68/0x69), UART0 console at 115200.

#include <cstddef>
#include <cstdint>

// Copy network_config.example.h to network_config.local.h for deployment credentials.
#if defined(__has_include)
#if __has_include("network_config.local.h")
#include "network_config.local.h"
#else
#include "network_config.example.h"
#endif
#endif

#ifndef FINGER_WIFI_SSID
#define FINGER_WIFI_SSID ""
#endif
#ifndef FINGER_WIFI_PASSWORD
#define FINGER_WIFI_PASSWORD ""
#endif
#ifndef FINGER_AGENT_IP
#define FINGER_AGENT_IP ""
#endif
#ifndef FINGER_NTP_SERVERS
#define FINGER_NTP_SERVERS {"", "", ""}
#endif

namespace cfg {

// ---------------------------------------------------------------- WiFi / agent
constexpr char WIFI_SSID[] = FINGER_WIFI_SSID;
constexpr char WIFI_PASSWORD[] = FINGER_WIFI_PASSWORD;
constexpr char AGENT_IP[] = FINGER_AGENT_IP;  // PLACEHOLDER: micro-ROS agent host
constexpr uint16_t AGENT_PORT = 8888;

constexpr uint32_t WIFI_RETRY_MS = 2000;      // re-arm WiFi.begin() while down
constexpr uint32_t SERIAL_BAUD = 115200;      // console only, not a transport

// ------------------------------------------------------------------- clock
constexpr uint8_t NTP_SERVER_COUNT = 3;
constexpr char NTP_SERVERS[NTP_SERVER_COUNT][32] = FINGER_NTP_SERVERS;
constexpr uint32_t NTP_RETRY_MS = 30000;

// --------------------------------------------------------------- micro-ROS
constexpr char NODE_NAME[] = "finger_esp32";
constexpr size_t ROS_DOMAIN_ID = 42;
constexpr uint32_t IMU_PUBLISH_HZ = 100;
constexpr uint32_t IMU_PUBLISH_MAX_AGE_US = 45000;
constexpr uint32_t IMU_STATUS_PERIOD_MS = 1000;
constexpr uint32_t AGENT_PING_PERIOD_MS = 1000;
constexpr int AGENT_PING_TIMEOUT_MS = 50;
constexpr int AGENT_PING_TIMEOUT_DISARMED_MS = 150;
constexpr uint8_t AGENT_PING_MISS_LIMIT = 3;
constexpr uint32_t AGENT_LIVENESS_DEADLINE_MS_DISARMED = 10000;
constexpr uint32_t EXECUTOR_SPIN_TIMEOUT_MS = 2;

// ------------------------------------------------------------------ motors
constexpr uint8_t NUM_MOTORS = 4;

struct MotorPins {
  uint8_t pwm;
  uint8_t in1;
  uint8_t in2;
};

// M1 = U3/A, M2 = U3/B, M3 = U4/A, M4 = U4/B.
constexpr MotorPins PINS[NUM_MOTORS] = {
    {21, 14, 15},  // M1
    {20, 16, 17},  // M2
    {19,  4,  5},  // M3
    {18, 13, 12},  // M4
};

// TB6612 STBY per chip (U3, U4) and the chip each motor sits on.
constexpr uint8_t STBY_PINS[2] = {42, 41};
constexpr uint8_t CHIP_OF[NUM_MOTORS] = {0, 0, 1, 1};

// Swap IN1/IN2 per motor if the wiring drives a motor backwards.
constexpr bool INVERT_DIRECTION[NUM_MOTORS] = {false, false, false, false};

constexpr uint8_t PWM_DUTY = 90;        // default 0..255
// Per-motor PWM duty (M1=J2, M2=J4, M3=J3, M4=J1); M3 needs higher torque to
// overcome gravity and the stiff heat-shrink sleeve behind J4.
constexpr uint8_t PWM_DUTY_OF_MOTOR[NUM_MOTORS] = {90, 90, 165, 90};
constexpr uint32_t PWM_FREQ_HZ = 20000;  // above the audible range
constexpr uint8_t PWM_RES_BITS = 8;      // duty units: 0..255

// ------------------------------------------------------------- joints (J1..J4)
// Joint index j (0..3) is J(j+1); motor numbers are 1..4 as wired above.
// Operator-confirmed: M4=J1 base, M1=J2 abduction, M3=J3, M2=J4 tip.
constexpr uint8_t MOTOR_OF_JOINT[4] = {4, 1, 3, 2};

// Motor direction (in motor space) that increases the joint angle.
constexpr int8_t JOINT_DIR_SIGN[4] = {1, 1, 1, 1};  // PLACEHOLDER per joint

// Per-joint receipt watchdog (ms) and motor state/status cadences.
constexpr uint32_t MOTOR_WATCHDOG_MS = 150;
constexpr uint32_t MOTORS_STATE_HZ = 20;
constexpr uint32_t MOTORS_STATUS_PERIOD_MS = 1000;
constexpr uint32_t MOTOR_LOG_PERIOD_MS = 1000;

// ------------------------------------------------------------------- IMUs
constexpr uint8_t IMU_COUNT = 4;
// Two independent hardware I2C buses; each carries 0x68 and 0x69.
constexpr int IMU_SDA_PIN[2] = {8, 6};
constexpr int IMU_SCL_PIN[2] = {9, 7};
constexpr uint32_t IMU_I2C_HZ = 400000;
constexpr uint16_t IMU_I2C_TIMEOUT_MS = 20;
// One complete four-IMU sweep takes ~1.8 ms at 400 kHz.
constexpr uint32_t IMU_SWEEP_PERIOD_MS = 20;
constexpr uint32_t IMU_INIT_HZ = 100000;

// Physical mapping preserved from the old TCA channels:
// link4<-CH0 (bus0 0x68), link3<-CH1 (bus0 0x69),
// link2<-CH2 (bus1 0x68), link1<-CH3 (bus1 0x69).
constexpr uint8_t IMU_BUS_OF_LINK[4] = {1, 1, 0, 0};
constexpr uint8_t IMU_ADDR_OF_LINK[4] = {0x69, 0x68, 0x69, 0x68};

// Rotation from raw MPU axes to published linkN_imu frame (row major).
constexpr float IMU_MOUNT_ROT[4][3][3] = {
    {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}},
    {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}},
    {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}},
    {{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 0.0f, 1.0f}},
};

// Frame ids of the published IMUs, index link-1 (hard contract).
constexpr char IMU_FRAME_ID[4][12] = {"link1_imu", "link2_imu", "link3_imu",
                                      "link4_imu"};

// Fixed sensor configuration: +/-4 g, +/-500 dps, DLPF 44 Hz, divider 19
// (50 Hz internal output rate, matching IMU_SWEEP_PERIOD_MS = 20 ms).
// The conversion factors below are only valid for these ranges; update the
// register writes in src/imu_array.cpp with them.
constexpr uint8_t IMU_SMPLRT_DIV = 19;
constexpr float IMU_ACCEL_RANGE_G = 4.0f;
constexpr float IMU_GYRO_RANGE_DPS = 500.0f;
constexpr float IMU_G_MPS2 = 9.80665f;
constexpr float IMU_DEG_TO_RAD = 0.017453292519943295f;
constexpr float IMU_ACCEL_LSB_PER_G = 65536.0f / (2.0f * IMU_ACCEL_RANGE_G);  // 8192
constexpr float IMU_GYRO_LSB_PER_DPS = 65.5f;  // MPU6050 datasheet: +/-500 dps
constexpr float IMU_TEMP_LSB_PER_C = 340.0f;
constexpr float IMU_TEMP_OFFSET_C = 36.53f;
constexpr float IMU_6500_TEMP_LSB_PER_C = 333.87f;
constexpr float IMU_6500_TEMP_OFFSET_C = 21.0f;

}  // namespace cfg

// Keep the deployment macros local to this header.
#undef FINGER_WIFI_SSID
#undef FINGER_WIFI_PASSWORD
#undef FINGER_AGENT_IP
#undef FINGER_NTP_SERVERS
