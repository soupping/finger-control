// C++ ROS 2 wrapper for the NAPA AprilTag detector core.
//
// NAPA reports OpenCV-order corners in pixel-centre coordinates. The existing
// calibration and joint estimator consume apriltag_ros/upstream AprilTag order
// (counter-clockwise, pixel-corner coordinates), so this node publishes the
// equivalent corners: reverse the four corners, rotate by two, add 0.5 px.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <apriltag_msgs/msg/april_tag_detection.hpp>
#include <apriltag_msgs/msg/april_tag_detection_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "napa_core.h"

namespace finger_napa
{
using apriltag_msgs::msg::AprilTagDetection;
using apriltag_msgs::msg::AprilTagDetectionArray;
using sensor_msgs::msg::Image;

class NapaDetectorNode : public rclcpp::Node
{
public:
  NapaDetectorNode()
  : Node("napa_detector")
  {
    min_tag_px_ = declare_parameter("min_tag_px", 20);
    threads_ = declare_parameter("threads", 4);
    max_hamming_ = declare_parameter("max_hamming", 0);
    min_contrast_ = declare_parameter("min_contrast", 20);
    min_border_cells_ = declare_parameter("min_border_cells", 22);
    sharpening_x100_ = declare_parameter("sharpening_x100", 25);
    split_touching_ = declare_parameter("split_touching", 0);
    max_detections_ = declare_parameter("max_detections", 64);
    const auto image_topic = declare_parameter("image_topic", "/finger/camera/image_rect");
    const auto detections_topic = declare_parameter("detections_topic", "/finger/tags");

    if (max_detections_ < 1 || max_detections_ > 256) {
      throw std::runtime_error("max_detections must be between 1 and 256");
    }
    if (threads_ < 1 || threads_ > NAPA_MAX_THREADS) {
      throw std::runtime_error("threads must be between 1 and NAPA_MAX_THREADS");
    }

    detector_ = napa_create();
    if (detector_ == nullptr) {
      throw std::runtime_error("napa_create failed");
    }
    if (napa_set_threads(detector_, threads_) != 0) {
      throw std::runtime_error("napa_set_threads failed");
    }

    params_.min_tag_px = min_tag_px_;
    params_.max_hamming = max_hamming_;
    params_.min_contrast = min_contrast_;
    params_.min_border_cells = min_border_cells_;
    params_.sharpening_x100 = sharpening_x100_;
    params_.split_touching = split_touching_;

    detections_.resize(static_cast<size_t>(max_detections_));
    const auto qos = rclcpp::QoS(rclcpp::KeepLast(5)).reliable();
    image_sub_ = create_subscription<Image>(
      image_topic, qos, std::bind(&NapaDetectorNode::on_image, this, std::placeholders::_1));
    tags_pub_ = create_publisher<AprilTagDetectionArray>(detections_topic, qos);

    RCLCPP_INFO(
      get_logger(),
      "NAPA tag36h11: min_tag_px=%d threads=%d max_hamming=%d min_contrast=%d "
      "min_border_cells=%d sharpening=%d split_touching=%d",
      min_tag_px_, threads_, max_hamming_, min_contrast_, min_border_cells_,
      sharpening_x100_, split_touching_);
  }

  ~NapaDetectorNode() override
  {
    if (detector_ != nullptr) {
      napa_destroy(detector_);
    }
  }

private:
  void on_image(const Image::SharedPtr image)
  {
    if (image->width == 0 || image->height == 0 || image->data.empty()) {
      return;
    }
    const int width = static_cast<int>(image->width);
    const int height = static_cast<int>(image->height);
    const int step = static_cast<int>(image->step);
    if (step < width) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "image step is smaller than width");
      return;
    }

    const uint8_t * pixels = image->data.data();
    int pixel_stride = step;
    if (image->encoding != "mono8") {
      int channels = 0;
      if (image->encoding == "bgr8") {
        channels = 3;
      } else if (image->encoding == "bgra8") {
        channels = 4;
      } else {
        RCLCPP_ERROR_THROTTLE(
          get_logger(), *get_clock(), 2000, "unsupported image encoding '%s'",
          image->encoding.c_str());
        return;
      }
      gray_.resize(static_cast<size_t>(width) * static_cast<size_t>(height));
      if (napa_gray_from_pixels(
          detector_, pixels, width, height, step, channels, 1,
          gray_.data(), width) != 0)
      {
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "napa_gray_from_pixels failed");
        return;
      }
      pixels = gray_.data();
      pixel_stride = width;
    }

    const auto start = std::chrono::steady_clock::now();
    const int count = napa_detect(
      detector_, pixels, width, height, pixel_stride, &params_,
      detections_.data(), static_cast<int>(detections_.size()));
    const auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::steady_clock::now() - start).count();
    if (count < 0) {
      RCLCPP_ERROR_THROTTLE(
        get_logger(), *get_clock(), 2000, "napa_detect failed (%d)", count);
      return;
    }

    AprilTagDetectionArray out;
    out.header = image->header;
    out.detections.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
      const napa_detection & source = detections_[static_cast<size_t>(i)];
      AprilTagDetection detection;
      detection.family = "tag36h11";
      detection.id = source.id;
      detection.hamming = source.hamming;
      detection.goodness = 0.0F;
      detection.decision_margin = source.decision_margin;
      // NAPA -> upstream AprilTag order: [1, 0, 3, 2] and +0.5 px.
      static constexpr int order[4] = {1, 0, 3, 2};
      double cx = 0.0;
      double cy = 0.0;
      for (int k = 0; k < 4; ++k) {
        const int j = order[k];
        detection.corners[k].x = source.corners[2 * j] + 0.5;
        detection.corners[k].y = source.corners[2 * j + 1] + 0.5;
        cx += detection.corners[k].x;
        cy += detection.corners[k].y;
      }
      detection.centre.x = cx * 0.25;
      detection.centre.y = cy * 0.25;
      out.detections.push_back(std::move(detection));
    }
    tags_pub_->publish(out);

    ++frames_;
    total_us_ += elapsed_us;
    max_us_ = std::max(max_us_, static_cast<long long>(elapsed_us));
    const auto now = std::chrono::steady_clock::now();
    if (now - last_stats_ >= std::chrono::seconds(2)) {
      RCLCPP_INFO(
        get_logger(), "napa: frames=%zu mean=%.2f ms max=%.2f ms last=%d tags",
        frames_, frames_ ? static_cast<double>(total_us_) / frames_ / 1000.0 : 0.0,
        static_cast<double>(max_us_) / 1000.0, count);
      frames_ = 0;
      total_us_ = 0;
      max_us_ = 0;
      last_stats_ = now;
    }
  }

  int min_tag_px_{20};
  int threads_{4};
  int max_hamming_{0};
  int min_contrast_{20};
  int min_border_cells_{22};
  int sharpening_x100_{25};
  int split_touching_{0};
  int max_detections_{64};
  napa_detector * detector_{nullptr};
  napa_params params_{};
  std::vector<napa_detection> detections_;
  std::vector<uint8_t> gray_;
  rclcpp::Subscription<Image>::SharedPtr image_sub_;
  rclcpp::Publisher<AprilTagDetectionArray>::SharedPtr tags_pub_;
  std::chrono::steady_clock::time_point last_stats_{std::chrono::steady_clock::now()};
  size_t frames_{0};
  long long total_us_{0};
  long long max_us_{0};
};
}  // namespace finger_napa

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<finger_napa::NapaDetectorNode>());
  } catch (const std::exception & error) {
    RCLCPP_FATAL(rclcpp::get_logger("napa_detector"), "%s", error.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
