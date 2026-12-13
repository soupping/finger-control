// micro-ROS firmware for the four-motor finger (ESP32-S3 N16R8).
// See firmware/microros_esp32s3/README.md for topic and service contracts.
#include <Arduino.h>
#include <WiFi.h>
#include <esp_timer.h>
#include <freertos/FreeRTOS.h>
#include <freertos/semphr.h>
#include <freertos/task.h>

#include <cmath>
#include <cstring>

#include <micro_ros_arduino.h>

#include <rcl/error_handling.h>
#include <rcl/init_options.h>
#include <rcl/rcl.h>
#include <rclc/executor.h>
#include <rclc/rclc.h>
#include <rmw/qos_profiles.h>
#include <rmw_microros/rmw_microros.h>
#include <rosidl_runtime_c/string.h>
#include <sensor_msgs/msg/imu.h>
#include <sensor_msgs/msg/joint_state.h>
#include <std_msgs/msg/bool.h>
#include <std_msgs/msg/float64.h>
#include <std_msgs/msg/u_int32_multi_array.h>
#include <std_srvs/srv/trigger.h>

#include "clock.h"
#include "config.h"
#include "imu_array.h"
#include "joint_servo.h"
#include "motor_driver.h"

namespace {

// --------------------------------------------------------------- contract
constexpr char kImuTopic[4][20] = {"/finger/imu/link1", "/finger/imu/link2",
                                   "/finger/imu/link3", "/finger/imu/link4"};
constexpr char kImuStatusTopic[] = "/finger/imu/status";
constexpr char kMotorTopics[4][24] = {"/finger/motor/J1", "/finger/motor/J2",
                                      "/finger/motor/J3", "/finger/motor/J4"};
constexpr char kStateTopic[] = "/finger/motors/state";
constexpr char kArmedTopic[] = "/finger/motors/armed";
constexpr char kFaultTopic[] = "/finger/motors/fault";
constexpr char kArmTopic[] = "/finger/arm";
constexpr char kStopService[] = "/finger/stop";

constexpr uint8_t kJointCount = 4;
constexpr char kJointName[kJointCount][3] = {"J1", "J2", "J3", "J4"};

// /finger/imu/status: four link1..link4 rows of [state,address,who,sequence].
constexpr uint8_t kImuStatusFields = 4;
constexpr size_t kImuStatusCount =
    static_cast<size_t>(cfg::IMU_COUNT) * kImuStatusFields;

constexpr uint64_t kSpinTimeoutNs =
    static_cast<uint64_t>(cfg::EXECUTOR_SPIN_TIMEOUT_MS) * 1000000ULL;
constexpr int64_t kPublishPeriodUs = 1000000 / cfg::IMU_PUBLISH_HZ;
constexpr int64_t kStatePeriodUs = 1000000 / cfg::MOTORS_STATE_HZ;

// ------------------------------------------------------------- link state
enum class Link : uint8_t { kWifi, kAgent, kConnected };

Link g_link = Link::kWifi;
// False when include/network_config.local.h is absent or leaves the SSID or
// agent address empty: stay disarmed and never touch the WiFi state machine.
bool g_network_configured = false;

// -------------------------------------------------------------- entities
rcl_allocator_t g_allocator;
rclc_support_t g_support;
rcl_node_t g_node;
rclc_executor_t g_executor;

rcl_publisher_t g_imu_pub[4];
sensor_msgs__msg__Imu g_imu_msg[4];

rcl_publisher_t g_imu_status_pub;
std_msgs__msg__UInt32MultiArray g_imu_status_msg;
uint32_t g_imu_status_data[kImuStatusCount];
std_msgs__msg__MultiArrayDimension g_imu_status_dim[2];

rcl_publisher_t g_state_pub;
sensor_msgs__msg__JointState g_state_msg;
rosidl_runtime_c__String g_state_name[kJointCount];
double g_state_position[kJointCount];

rcl_publisher_t g_armed_pub;
rcl_publisher_t g_fault_pub;
std_msgs__msg__Bool g_armed_msg;
std_msgs__msg__Bool g_fault_msg;

rcl_subscription_t g_arm_sub;
rcl_subscription_t g_motor_subs[4];
std_msgs__msg__Float64 g_motor_msgs[4];
uint8_t g_motor_subs_created = 0;
std_msgs__msg__Bool g_arm_msg;

rcl_service_t g_stop_srv;
std_srvs__srv__Trigger_Request g_stop_req;
std_srvs__srv__Trigger_Response g_stop_resp;

// Creation order == teardown order; g_pubs_created counts the live entries.
rcl_publisher_t* const kPublisherSlots[] = {
    &g_imu_pub[0], &g_imu_pub[1], &g_imu_pub[2], &g_imu_pub[3],
    &g_state_pub,  &g_armed_pub, &g_fault_pub, &g_imu_status_pub,
};
constexpr uint8_t kPublisherCount =
    static_cast<uint8_t>(sizeof(kPublisherSlots) / sizeof(kPublisherSlots[0]));
static_assert(kPublisherCount == 8,
              "publisher table must cover 4 IMUs + status + state + armed + fault");

bool g_have_support = false;
bool g_have_node = false;
uint8_t g_pubs_created = 0;
bool g_have_arm_sub = false;
bool g_have_stop = false;
bool g_have_executor = false;

// ------------------------------------------------------------ actuation
Tb6612Driver g_driver;
JointServo g_servo;
MotorCommand g_applied[4];
SemaphoreHandle_t g_motor_mutex = nullptr;
constexpr uint32_t kMotorTaskPeriodMs = 10;  // 100 Hz motor watchdog / output
constexpr uint32_t kMotorTaskStackBytes = 3072;
constexpr UBaseType_t kMotorTaskPriority = 3;  // above IMU (2) and micro-ROS (1)

// --------------------------------------------------------------- timing
int64_t g_next_pub_us = 0;
int64_t g_next_state_us = 0;
uint32_t g_next_imu_status_ms = 0;
uint32_t g_last_imu_seq[4] = {0, 0, 0, 0};
bool g_imu_seq_published[4] = {false, false, false, false};
uint32_t g_last_ping_ms = 0;
uint32_t g_last_ping_ok_ms = 0;
uint8_t g_ping_misses = 0;
uint32_t g_last_wifi_retry_ms = 0;
uint32_t g_last_status_ms = 0;
bool g_status_published = false;
bool g_last_armed = false;
bool g_last_fault = false;
uint32_t g_motor_log_count = 0;
uint32_t g_last_motor_log_ms = 0;

// The stock Arduino WiFi transport (libmicroros.a) reads agent address/port
// from this locator. Configured once in setup(); it never calls WiFi.begin().
micro_ros_agent_locator g_agent_locator;

// ------------------------------------------------------------------ utils
void setString(rosidl_runtime_c__String* s, const char* text) {
  s->data = const_cast<char*>(text);
  s->size = std::strlen(text);
  s->capacity = s->size + 1;
}

void rotate3(const float r[3][3], const float in[3], float out[3]) {
  for (int i = 0; i < 3; ++i) {
    out[i] = r[i][0] * in[0] + r[i][1] * in[1] + r[i][2] * in[2];
  }
}

void initDoubleSequence(rosidl_runtime_c__double__Sequence& seq, double* data,
                        size_t capacity) {
  seq.data = data;
  seq.size = 0;
  seq.capacity = capacity;
}

void stampMessage(builtin_interfaces__msg__Time& stamp, int64_t unix_us) {
  stamp.sec = static_cast<int32_t>(unix_us / 1000000LL);
  stamp.nanosec = static_cast<uint32_t>((unix_us % 1000000LL) * 1000LL);
}

// Push the servo's per-joint commands into the TB6612 outputs (write only on
// change, so the loop stays cheap). Caller holds g_motor_mutex.
void applyMotorCommandsLocked() {
  for (uint8_t j = 0; j < 4; ++j) {
    const MotorCommand& want = g_servo.motor(j);
    const MotorCommand& have = g_applied[j];
    if (want.on == have.on &&
        (!want.on || (want.dir == have.dir && want.effort == have.effort))) {
      continue;
    }
    const uint8_t motor = cfg::MOTOR_OF_JOINT[j];
    if (want.on) {
      const long scaled = std::lround(
          static_cast<double>(want.effort) * cfg::PWM_DUTY_OF_MOTOR[motor - 1]);
      const uint8_t duty =
          scaled <= 0 ? 0 : static_cast<uint8_t>(scaled > 255 ? 255 : scaled);
      g_driver.drive(motor, want.dir, duty);
    } else {
      g_driver.coast(motor);
    }
    g_applied[j] = want;
  }
}

void motorTaskEntry(void* arg) {
  (void)arg;
  const TickType_t period = pdMS_TO_TICKS(kMotorTaskPeriodMs);
  TickType_t last_wake = xTaskGetTickCount();
  for (;;) {
    if (g_motor_mutex != nullptr &&
        xSemaphoreTake(g_motor_mutex, portMAX_DELAY) == pdTRUE) {
      g_servo.tick(millis());
      applyMotorCommandsLocked();
      xSemaphoreGive(g_motor_mutex);
    }
    vTaskDelayUntil(&last_wake, period);
  }
}

void initMessages() {
  for (uint8_t i = 0; i < 4; ++i) {
    sensor_msgs__msg__Imu& m = g_imu_msg[i];
    setString(&m.header.frame_id, cfg::IMU_FRAME_ID[i]);
    m.orientation.w = 1.0;                 // no orientation estimate
    m.orientation_covariance[0] = -1.0;    // contract: orientation not provided
    // Every other covariance entry stays zero (contract).
  }

  // Published state: fixed names and the live dead-reckoned positions.
  setString(&g_state_msg.header.frame_id, "");
  for (uint8_t j = 0; j < kJointCount; ++j) {
    setString(&g_state_name[j], kJointName[j]);
  }
  g_state_msg.name.data = g_state_name;
  g_state_msg.name.size = kJointCount;
  g_state_msg.name.capacity = kJointCount;
  g_state_msg.position.data = g_state_position;
  g_state_msg.position.size = kJointCount;
  g_state_msg.position.capacity = kJointCount;
  initDoubleSequence(g_state_msg.velocity, NULL, 0);
  initDoubleSequence(g_state_msg.effort, NULL, 0);

  g_stop_resp.success = false;
  setString(&g_stop_resp.message, "");

  // /finger/imu/status: fixed 4x4 uint32 payload, no Header (diagnostics only).
  setString(&g_imu_status_dim[0].label, "link");
  g_imu_status_dim[0].size = cfg::IMU_COUNT;
  g_imu_status_dim[0].stride = kImuStatusFields;
  setString(&g_imu_status_dim[1].label, "field");
  g_imu_status_dim[1].size = kImuStatusFields;
  g_imu_status_dim[1].stride = 1;
  g_imu_status_msg.layout.dim.data = g_imu_status_dim;
  g_imu_status_msg.layout.dim.size = 2;
  g_imu_status_msg.layout.dim.capacity = 2;
  g_imu_status_msg.layout.data_offset = 0;
  g_imu_status_msg.data.data = g_imu_status_data;
  g_imu_status_msg.data.size = kImuStatusCount;
  g_imu_status_msg.data.capacity = kImuStatusCount;
}

void publishImu() {
  if (!board_clock::valid()) return;  // no NTP yet: never fall back to uptime
  const int64_t now_us = esp_timer_get_time();
  for (uint8_t link = 0; link < 4; ++link) {
    ImuSnapshot snap;
    g_imu.snapshot(link, snap);
    if (!snap.valid ||
        now_us - snap.t_us > static_cast<int64_t>(cfg::IMU_PUBLISH_MAX_AGE_US)) {
      continue;  // never publish stale or failed samples
    }
    // The acquisition task increments seq on every read; publish each sample
    // at most once, so a slow sweep or a long loop iteration cannot duplicate.
    if (g_imu_seq_published[link] && snap.seq == g_last_imu_seq[link]) {
      continue;
    }
    // Acquisition time of this snapshot, mapped through the frozen offset.
    const int64_t stamp_us = board_clock::unixFromMonoUs(snap.t_us);
    if (stamp_us <= 0) continue;

    float gyro[3];
    float accel[3];
    rotate3(cfg::IMU_MOUNT_ROT[link], snap.gyro_rad_s, gyro);
    rotate3(cfg::IMU_MOUNT_ROT[link], snap.accel_mps2, accel);

    sensor_msgs__msg__Imu& m = g_imu_msg[link];
    stampMessage(m.header.stamp, stamp_us);
    m.angular_velocity.x = gyro[0];
    m.angular_velocity.y = gyro[1];
    m.angular_velocity.z = gyro[2];
    m.linear_acceleration.x = accel[0];
    m.linear_acceleration.y = accel[1];
    m.linear_acceleration.z = accel[2];
    const rcl_ret_t published = rcl_publish(&g_imu_pub[link], &m, NULL);
    (void)published;
    g_last_imu_seq[link] = snap.seq;
    g_imu_seq_published[link] = true;
  }
}

void publishMotorState() {
  const int64_t now_us = board_clock::nowUnixUs();
  if (now_us <= 0) return;  // cannot stamp without a synced clock
  stampMessage(g_state_msg.header.stamp, now_us);
  if (g_motor_mutex != nullptr &&
      xSemaphoreTake(g_motor_mutex, portMAX_DELAY) == pdTRUE) {
    for (uint8_t j = 0; j < kJointCount; ++j) {
      g_state_position[j] = g_servo.position(j);
    }
    xSemaphoreGive(g_motor_mutex);
  }
  const rcl_ret_t published = rcl_publish(&g_state_pub, &g_state_msg, NULL);
  (void)published;
}

// /finger/motors/armed + /finger/motors/fault: publish on change and once per
// MOTORS_STATUS_PERIOD_MS so a late subscriber still learns the state.
void publishArmStatus(uint32_t now_ms) {
  bool armed = false;
  bool fault = false;
  if (g_motor_mutex != nullptr &&
      xSemaphoreTake(g_motor_mutex, portMAX_DELAY) == pdTRUE) {
    armed = g_servo.armed();
    fault = g_servo.fault();
    xSemaphoreGive(g_motor_mutex);
  }
  if (g_status_published && armed == g_last_armed && fault == g_last_fault &&
      now_ms - g_last_status_ms < cfg::MOTORS_STATUS_PERIOD_MS) {
    return;
  }
  g_status_published = true;
  g_last_armed = armed;
  g_last_fault = fault;
  g_last_status_ms = now_ms;
  g_armed_msg.data = armed;
  g_fault_msg.data = fault;
  const rcl_ret_t armed_ret = rcl_publish(&g_armed_pub, &g_armed_msg, NULL);
  const rcl_ret_t fault_ret = rcl_publish(&g_fault_pub, &g_fault_msg, NULL);
  (void)armed_ret;
  (void)fault_ret;
}

// /finger/imu/status: per-link acquisition diagnostics, ~1 Hz, no clock
// dependency (no Header; this is not measurement data). Rows are link1..link4.
void publishImuStatus(uint32_t now_ms) {
  if (static_cast<int32_t>(now_ms - g_next_imu_status_ms) < 0) return;
  g_next_imu_status_ms = now_ms + cfg::IMU_STATUS_PERIOD_MS;
  for (uint8_t link = 0; link < cfg::IMU_COUNT; ++link) {
    const auto diag = g_imu.diagnostic(link);
    uint32_t* const row = &g_imu_status_data[link * kImuStatusFields];
    row[0] = static_cast<uint32_t>(diag.state);
    row[1] = static_cast<uint32_t>(diag.address);
    row[2] = static_cast<uint32_t>(diag.who);
    row[3] = static_cast<uint32_t>(diag.sequence);
  }
  const rcl_ret_t published =
      rcl_publish(&g_imu_status_pub, &g_imu_status_msg, NULL);
  (void)published;
}

// --------------------------------------------------------------- callbacks
bool networkConfigured() {
  // An empty password is valid for an open network; SSID and agent address are
  // both required to build a usable link.
  return cfg::WIFI_SSID[0] != '\0' && cfg::AGENT_IP[0] != '\0';
}

const char* commandResultText(CommandResult result) {
  switch (result) {
    case CommandResult::kReleased:
      return "released (NaN)";
    case CommandResult::kRejectedDisarmed:
      return "ignored (disarmed)";
    case CommandResult::kRejectedFault:
      return "ignored (fault latched)";
    case CommandResult::kRejectedValue:
      return "ignored (non-finite or invalid target)";
    default:
      return "applied";
  }
}

template <uint8_t J>
void onMotorTarget(const void* msgin) {
  const auto* msg = static_cast<const std_msgs__msg__Float64*>(msgin);
  CommandResult result = CommandResult::kRejectedDisarmed;
  if (g_motor_mutex != nullptr &&
      xSemaphoreTake(g_motor_mutex, portMAX_DELAY) == pdTRUE) {
    result = g_servo.commandOne(J, msg->data, millis());
    // A NaN release must reach the driver now, not after the next tick.
    applyMotorCommandsLocked();
    xSemaphoreGive(g_motor_mutex);
  }
  if (result == CommandResult::kApplied) return;
  ++g_motor_log_count;
  const uint32_t now_ms = millis();
  if (now_ms - g_last_motor_log_ms < cfg::MOTOR_LOG_PERIOD_MS) return;
  g_last_motor_log_ms = now_ms;
  Serial.printf("topic %s: %s (%u non-applied commands)\n", kMotorTopics[J],
                commandResultText(result),
                static_cast<unsigned>(g_motor_log_count));
  g_motor_log_count = 0;
}

void onMotor0(const void* m) { onMotorTarget<0>(m); }
void onMotor1(const void* m) { onMotorTarget<1>(m); }
void onMotor2(const void* m) { onMotorTarget<2>(m); }
void onMotor3(const void* m) { onMotorTarget<3>(m); }
rclc_subscription_callback_t motorCallback(uint8_t j) {
  switch (j) {
    case 0: return onMotor0;
    case 1: return onMotor1;
    case 2: return onMotor2;
    default: return onMotor3;
  }
}

void onStop(const void* request, void* response) {
  (void)request;
  auto* res = static_cast<std_srvs__srv__Trigger_Response*>(response);
  if (g_motor_mutex != nullptr &&
      xSemaphoreTake(g_motor_mutex, portMAX_DELAY) == pdTRUE) {
    g_servo.stopAll(millis());
    applyMotorCommandsLocked();
    xSemaphoreGive(g_motor_mutex);
  }
  res->success = true;
  setString(&res->message, "stopped");
  Serial.println("service /finger/stop: motors stopped, disarmed");
}

// /finger/arm is a topic, not a service: true arms, false stops and disarms.
// There is no reply, so an arm refusal is only reported on the firmware console.
void onArmCommand(const void* msgin) {
  const auto* msg = static_cast<const std_msgs__msg__Bool*>(msgin);
  if (msg->data) {
    if (!board_clock::valid()) {
      Serial.println(
          "topic /finger/arm: refused (clock invalid: no NTP sync yet)");
      return;
    }
    bool was_armed = false;
    bool ok = false;
    if (g_motor_mutex != nullptr &&
        xSemaphoreTake(g_motor_mutex, portMAX_DELAY) == pdTRUE) {
      was_armed = g_servo.armed();
      ok = g_servo.arm(millis());
      xSemaphoreGive(g_motor_mutex);
    }
    if (ok) {
      Serial.println(was_armed
                         ? "topic /finger/arm: already armed, motion unchanged"
                         : "topic /finger/arm: armed");
    } else {
      Serial.println(
          "topic /finger/arm: refused (fault latched, call /finger/stop)");
    }
    return;
  }
  if (g_motor_mutex != nullptr &&
      xSemaphoreTake(g_motor_mutex, portMAX_DELAY) == pdTRUE) {
    g_servo.stopAll(millis());
    applyMotorCommandsLocked();
    xSemaphoreGive(g_motor_mutex);
  }
  Serial.println("topic /finger/arm: false, motors stopped and disarmed");
}

// ------------------------------------------------------------------ link
void teardownEntities() {
  if (g_have_support) {
    // Zero destroy timeouts first: with the agent gone, every rmw_destroy_*()
    // would otherwise wait up to RMW_UXRCE_ENTITY_DESTROY_TIMEOUT (1 s).
    rmw_context_t* context = rcl_context_get_rmw_context(&g_support.context);
    (void)rmw_uros_set_context_entity_destroy_session_timeout(context, 0);
  }
  if (g_have_executor) {
    (void)rclc_executor_fini(&g_executor);
    g_have_executor = false;
  }
  if (g_have_arm_sub) {
    const rcl_ret_t fini_arm_sub = rcl_subscription_fini(&g_arm_sub, &g_node);
    (void)fini_arm_sub;
    g_have_arm_sub = false;
  }
  if (g_have_stop) {
    const rcl_ret_t fini_stop = rcl_service_fini(&g_stop_srv, &g_node);
    (void)fini_stop;
    g_have_stop = false;
  }
  for (uint8_t j = 0; j < g_motor_subs_created; ++j) {
    const rcl_ret_t fini_motor_sub = rcl_subscription_fini(&g_motor_subs[j], &g_node);
    (void)fini_motor_sub;
  }
  g_motor_subs_created = 0;
  for (uint8_t i = 0; i < g_pubs_created; ++i) {
    const rcl_ret_t fini_pub = rcl_publisher_fini(kPublisherSlots[i], &g_node);
    (void)fini_pub;
  }
  g_pubs_created = 0;
  if (g_have_node) {
    const rcl_ret_t fini_node = rcl_node_fini(&g_node);
    (void)fini_node;
    g_have_node = false;
  }
  if (g_have_support) {
    rclc_support_fini(&g_support);
    g_have_support = false;
  }
}

bool createEntities() {
  g_allocator = rcl_get_default_allocator();

  // Pin the DDS domain explicitly: Jazzy hands this id to the agent when the
  // participant is created, so the agent env alone is not enough.
  rcl_init_options_t init_options = rcl_get_zero_initialized_init_options();
  if (rcl_init_options_init(&init_options, g_allocator) != RCL_RET_OK) {
    return false;
  }
  rcl_ret_t init_ret = rcl_init_options_set_domain_id(&init_options, cfg::ROS_DOMAIN_ID);
  if (init_ret == RCL_RET_OK) {
    init_ret = rclc_support_init_with_options(&g_support, 0, NULL, &init_options,
                                             &g_allocator);
  }
  // rcl_init() copies the options into the context, so release ours either way.
  const rcl_ret_t options_fini = rcl_init_options_fini(&init_options);
  if (options_fini != RCL_RET_OK) {
    Serial.printf("micro-ROS: init option cleanup failed (%d)\n", static_cast<int>(options_fini));
    rcl_reset_error();
  }
  if (init_ret != RCL_RET_OK) {
    return false;
  }
  g_have_support = true;
  if (rclc_node_init_default(&g_node, cfg::NODE_NAME, "", &g_support) != RCL_RET_OK) {
    teardownEntities();
    return false;
  }
  g_have_node = true;

  for (uint8_t i = 0; i < 4; ++i) {
    if (rclc_publisher_init_best_effort(
            &g_imu_pub[i], &g_node,
            ROSIDL_GET_MSG_TYPE_SUPPORT(sensor_msgs, msg, Imu), kImuTopic[i]) !=
        RCL_RET_OK) {
      teardownEntities();
      return false;
    }
    ++g_pubs_created;
  }

  // Motor state and arm/fault flags are best effort: a reliable publish in
  // micro-ROS blocks until the agent confirms delivery, which must never stall
  // the motor loop. Keep last, depth 1: only the newest value matters.
  rmw_qos_profile_t state_qos = rmw_qos_profile_sensor_data;
  state_qos.history = RMW_QOS_POLICY_HISTORY_KEEP_LAST;
  state_qos.depth = 1;
  if (rclc_publisher_init(
          &g_state_pub, &g_node,
          ROSIDL_GET_MSG_TYPE_SUPPORT(sensor_msgs, msg, JointState), kStateTopic,
          &state_qos) != RCL_RET_OK) {
    teardownEntities();
    return false;
  }
  ++g_pubs_created;
  if (rclc_publisher_init(
          &g_armed_pub, &g_node,
          ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Bool), kArmedTopic,
          &state_qos) != RCL_RET_OK) {
    teardownEntities();
    return false;
  }
  ++g_pubs_created;
  if (rclc_publisher_init(
          &g_fault_pub, &g_node,
          ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Bool), kFaultTopic,
          &state_qos) != RCL_RET_OK) {
    teardownEntities();
    return false;
  }
  ++g_pubs_created;
  if (rclc_publisher_init(
          &g_imu_status_pub, &g_node,
          ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, UInt32MultiArray),
          kImuStatusTopic, &state_qos) != RCL_RET_OK) {
    teardownEntities();
    return false;
  }
  ++g_pubs_created;

  // Arm/stop command: reliable, keep last, depth 1 (newest command wins).
  rmw_qos_profile_t arm_qos = rmw_qos_profile_default;
  arm_qos.history = RMW_QOS_POLICY_HISTORY_KEEP_LAST;
  arm_qos.depth = 1;
  if (rclc_subscription_init(&g_arm_sub, &g_node,
                             ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Bool),
                             kArmTopic, &arm_qos) != RCL_RET_OK) {
    teardownEntities();
    return false;
  }
  g_have_arm_sub = true;

  // Four independent motor targets: one Float64 per joint, reliable keep-last.
  rmw_qos_profile_t motor_qos = rmw_qos_profile_default;
  motor_qos.history = RMW_QOS_POLICY_HISTORY_KEEP_LAST;
  motor_qos.depth = 1;
  g_motor_subs_created = 0;
  for (uint8_t j = 0; j < 4; ++j) {
    if (rclc_subscription_init(
            &g_motor_subs[j], &g_node,
            ROSIDL_GET_MSG_TYPE_SUPPORT(std_msgs, msg, Float64), kMotorTopics[j],
            &motor_qos) != RCL_RET_OK) {
      teardownEntities();
      return false;
    }
    ++g_motor_subs_created;
  }

  if (rclc_service_init_default(
          &g_stop_srv, &g_node,
          ROSIDL_GET_SRV_TYPE_SUPPORT(std_srvs, srv, Trigger), kStopService) !=
      RCL_RET_OK) {
    teardownEntities();
    return false;
  }
  g_have_stop = true;

  g_executor = rclc_executor_get_zero_initialized_executor();
  // Four per-joint topics + the arm topic + the STOP service.
  if (rclc_executor_init(&g_executor, &g_support.context, 6, &g_allocator) !=
      RCL_RET_OK) {
    teardownEntities();
    return false;
  }
  g_have_executor = true;
  if (rclc_executor_add_subscription(&g_executor, &g_arm_sub, &g_arm_msg,
                                     &onArmCommand, ON_NEW_DATA) != RCL_RET_OK) {
    teardownEntities();
    return false;
  }
  for (uint8_t j = 0; j < 4; ++j) {
    if (rclc_executor_add_subscription(&g_executor, &g_motor_subs[j],
                                       &g_motor_msgs[j], motorCallback(j),
                                       ON_NEW_DATA) != RCL_RET_OK) {
      teardownEntities();
      return false;
    }
  }
  if (rclc_executor_add_service(&g_executor, &g_stop_srv, &g_stop_req,
                                &g_stop_resp, &onStop) != RCL_RET_OK) {
    teardownEntities();
    return false;
  }

  initMessages();
  const int64_t now_us = esp_timer_get_time();
  g_next_pub_us = now_us;
  g_next_state_us = now_us;
  g_next_imu_status_ms = millis();
  for (uint8_t link = 0; link < 4; ++link) {
    g_imu_seq_published[link] = false;  // a new session republishes the sample
  }
  g_status_published = false;
  return true;
}

void disconnect(const char* reason) {
  const uint32_t now_ms = millis();
  if (g_motor_mutex != nullptr &&
      xSemaphoreTake(g_motor_mutex, portMAX_DELAY) == pdTRUE) {
    g_servo.stopAll(now_ms);
    applyMotorCommandsLocked();
    xSemaphoreGive(g_motor_mutex);
  }
  teardownEntities();
  g_last_ping_ms = now_ms;
  g_last_ping_ok_ms = now_ms;
  g_ping_misses = 0;
  if (!g_network_configured) {
    g_link = Link::kWifi;
  } else if (WiFi.status() != WL_CONNECTED) {
    (void)WiFi.reconnect();
    g_last_wifi_retry_ms = now_ms;
    g_link = Link::kWifi;
  } else {
    g_link = Link::kAgent;
  }
  Serial.printf("micro-ROS down (%s): motors stopped, disarmed\n", reason);
}

void serviceWifi(uint32_t now_ms) {
  if (!g_network_configured) return;  // offline build: no credentials
  if (WiFi.status() == WL_CONNECTED) {
    board_clock::startNtp(now_ms);
    Serial.printf("wifi up: %s, agent %s:%u\n",
                  WiFi.localIP().toString().c_str(), cfg::AGENT_IP,
                  cfg::AGENT_PORT);
    g_link = Link::kAgent;
    g_last_ping_ms = now_ms - cfg::AGENT_PING_PERIOD_MS;  // ping right away
    return;
  }
  if (now_ms - g_last_wifi_retry_ms >= cfg::WIFI_RETRY_MS) {
    g_last_wifi_retry_ms = now_ms;
    (void)WiFi.reconnect();
  }
}

void serviceAgent(uint32_t now_ms) {
  if (!g_network_configured) return;
  if (WiFi.status() != WL_CONNECTED) {
    g_link = Link::kWifi;
    return;
  }
  if (now_ms - g_last_ping_ms < cfg::AGENT_PING_PERIOD_MS) return;
  g_last_ping_ms = now_ms;
  if (rmw_uros_ping_agent(cfg::AGENT_PING_TIMEOUT_MS, 1) != RMW_RET_OK) return;
  if (createEntities()) {
    g_link = Link::kConnected;
    g_ping_misses = 0;
    g_last_ping_ok_ms = now_ms;
    Serial.printf(
        "micro-ROS connected: node %s, domain %u, 4 IMU publishers, "
        "IMU status, four motor targets/state, arm topic, stop service\n",
        cfg::NODE_NAME, static_cast<unsigned>(cfg::ROS_DOMAIN_ID));
  } else {
    teardownEntities();
    Serial.println("micro-ROS: entity creation failed, retrying");
  }
}

void serviceConnected(uint32_t now_ms) {
  if (WiFi.status() != WL_CONNECTED) {
    disconnect("wifi lost");
    return;
  }
  if (now_ms - g_last_ping_ms >= cfg::AGENT_PING_PERIOD_MS) {
    g_last_ping_ms = now_ms;
    bool armed = false;
    if (g_motor_mutex != nullptr &&
        xSemaphoreTake(g_motor_mutex, portMAX_DELAY) == pdTRUE) {
      armed = g_servo.armed();
      xSemaphoreGive(g_motor_mutex);
    }
    // A missed probe is not a missed motor command. Keep the session during
    // brief jitter; the independent receipt watchdogs govern actuation.
    const int ping_timeout_ms =
        armed ? cfg::AGENT_PING_TIMEOUT_MS
              : cfg::AGENT_PING_TIMEOUT_DISARMED_MS;
    if (rmw_uros_ping_agent(ping_timeout_ms, 1) != RMW_RET_OK) {
      if (g_ping_misses < 255) ++g_ping_misses;
      if (g_ping_misses >= cfg::AGENT_PING_MISS_LIMIT &&
          (armed || now_ms - g_last_ping_ok_ms >=
                        cfg::AGENT_LIVENESS_DEADLINE_MS_DISARMED)) {
        disconnect(armed ? "agent lost while armed" : "agent lost");
        return;
      }
    } else {
      g_ping_misses = 0;
      g_last_ping_ok_ms = now_ms;
    }
  }
  // An empty wait period is not an error; only real failures drop the link.
  const rcl_ret_t spun = rclc_executor_spin_some(&g_executor, kSpinTimeoutNs);
  if (spun != RCL_RET_OK && spun != RCL_RET_TIMEOUT) {
    disconnect("executor error");
    return;
  }
  const int64_t now_us = esp_timer_get_time();
  if (now_us >= g_next_pub_us) {
    publishImu();
    g_next_pub_us += kPublishPeriodUs;
    if (now_us - g_next_pub_us > 5 * kPublishPeriodUs) {
      g_next_pub_us = now_us + kPublishPeriodUs;  // never burst after a stall
    }
  }
  if (now_us >= g_next_state_us) {
    publishMotorState();
    g_next_state_us += kStatePeriodUs;
    if (now_us - g_next_state_us > 5 * kStatePeriodUs) {
      g_next_state_us = now_us + kStatePeriodUs;
    }
  }
  publishArmStatus(now_ms);
  // Diagnostics are not measurement data: publish even while NTP is pending.
  publishImuStatus(now_ms);
}

bool configureAgentTransport() {
  if (!g_agent_locator.address.fromString(cfg::AGENT_IP)) {
    Serial.printf("micro-ROS: agent IP %s is not a valid address\n",
                  cfg::AGENT_IP);
    return false;
  }
  g_agent_locator.port = cfg::AGENT_PORT;
  const rmw_ret_t ret = rmw_uros_set_custom_transport(
      false, &g_agent_locator, arduino_wifi_transport_open,
      arduino_wifi_transport_close, arduino_wifi_transport_write,
      arduino_wifi_transport_read);
  if (ret != RMW_RET_OK) {
    Serial.printf("micro-ROS: custom transport setup failed (%d)\n",
                  static_cast<int>(ret));
    return false;
  }
  return true;
}

}  // namespace

void setup() {
  // Safety first: both STBY low, IN low, PWM 0 before anything else runs.
  g_driver.begin();
  g_servo.begin(millis());
  g_motor_mutex = xSemaphoreCreateMutex();

  Serial.begin(cfg::SERIAL_BAUD);
  Serial.printf(
      "\nfinger micro-ROS: node %s, domain %u, agent %s:%u, DISARMED\n",
      cfg::NODE_NAME, static_cast<unsigned>(cfg::ROS_DOMAIN_ID), cfg::AGENT_IP,
      cfg::AGENT_PORT);

  // Dedicated FreeRTOS motor watchdog/driver task (core 1, prio 3, 100 Hz).
  if (g_motor_mutex == nullptr ||
      xTaskCreatePinnedToCore(motorTaskEntry, "motor_ctrl",
                              kMotorTaskStackBytes, nullptr,
                              kMotorTaskPriority, nullptr, 1) != pdPASS) {
    Serial.println("motor_ctrl: FreeRTOS task failed to start");
  }

  // Dual hardware I2C acquisition task (core 1, prio 2, 50 Hz).
  if (!g_imu.startTask()) {
    Serial.println("IMU: acquisition task failed to start; IMU topics stay silent");
  }

  g_network_configured = networkConfigured();
  if (g_network_configured) {
    // Install the stock WiFi transport once. Unlike set_microros_wifi_transports
    // this does not reissue WiFi.begin() or block 500 ms per reconnect. An
    // invalid agent address disables the link before WiFi is even started.
    g_network_configured = configureAgentTransport();
  }
  if (g_network_configured) {
    // Let the four IMUs finish their initial soft-reset before WiFi RF startup.
    delay(650);
    (void)WiFi.mode(WIFI_STA);
    (void)WiFi.setTxPower(WIFI_POWER_15dBm);  // reduce 3.3V peak rail droop
    (void)WiFi.setSleep(false);  // keep UDP latency low
    (void)WiFi.begin(cfg::WIFI_SSID, cfg::WIFI_PASSWORD);
  } else {
    Serial.println(
        "network config missing or invalid: WiFi and agent disabled; copy "
        "include/network_config.example.h to include/network_config.local.h");
  }
  g_last_wifi_retry_ms = millis();
  g_last_ping_ok_ms = g_last_wifi_retry_ms;
  g_ping_misses = 0;
  g_link = Link::kWifi;
}

void loop() {
  const uint32_t now_ms = millis();
  // NTP runs independently of the agent link: WiFi is enough to sync.
  if (board_clock::poll(now_ms)) {
    Serial.printf("NTP synced: clock valid, offset frozen (unix %lld us)\n",
                  static_cast<long long>(board_clock::nowUnixUs()));
  }

  switch (g_link) {
    case Link::kWifi:
      serviceWifi(now_ms);
      break;
    case Link::kAgent:
      serviceAgent(now_ms);
      break;
    case Link::kConnected:
      serviceConnected(now_ms);
      break;
  }
}
