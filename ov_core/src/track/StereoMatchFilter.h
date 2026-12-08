// Optional stereo association checks. Pure geometry helpers have no ROS/OpenCV dependency.
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace ov_core {

struct StereoMatchFilterOptions {
  bool seed_forward_backward = false;
  bool rectified_epipolar = false;
  bool rectified_disparity = false;
  bool revalidate_existing = false;
  // Geometry checks are valid only for explicitly declared, undistorted,
  // equal-intrinsic rectified inputs. TrackKLT validates that contract.
  bool rectified_input = false;
  std::size_t rectified_left_camera = 0;
  std::size_t rectified_right_camera = 1;
  double forward_backward_max_error_px = 1.0;
  double rectified_max_vertical_error_px = 1.5;
  double rectified_min_disparity_px = 0.25;
  double rectified_max_disparity_px = std::numeric_limits<double>::infinity();
  // +1 means x_left > x_right; -1 supports the opposite horizontal baseline.
  int rectified_disparity_sign = 1;

  bool checks_enabled() const { return seed_forward_backward || rectified_epipolar || rectified_disparity; }
  void validate() const {
    if (revalidate_existing && !checks_enabled())
      throw std::invalid_argument("stereo revalidation requires at least one association check");
    if (checks_enabled() && rectified_left_camera == rectified_right_camera)
      throw std::invalid_argument("stereo filter requires distinct camera IDs");
    if (seed_forward_backward &&
        (!std::isfinite(forward_backward_max_error_px) || forward_backward_max_error_px <= 0))
      throw std::invalid_argument("invalid stereo forward/backward threshold");
    if ((rectified_epipolar || rectified_disparity) && !rectified_input)
      throw std::invalid_argument("stereo pixel geometry requires explicit rectified_input");
    if (rectified_epipolar &&
        (!std::isfinite(rectified_max_vertical_error_px) || rectified_max_vertical_error_px < 0))
      throw std::invalid_argument("invalid rectified vertical threshold");
    if (rectified_disparity &&
        (!std::isfinite(rectified_min_disparity_px) || rectified_min_disparity_px < 0 ||
         std::isnan(rectified_max_disparity_px) || rectified_max_disparity_px <= rectified_min_disparity_px ||
         (rectified_disparity_sign != 1 && rectified_disparity_sign != -1)))
      throw std::invalid_argument("invalid rectified disparity contract");
  }
};

struct StereoPixel {
  double x, y;
};

enum class StereoMatchRejection { Accept, InvalidPoint, ForwardTrack, BackwardTrack, ForwardBackward, Epipolar, Disparity };

inline bool stereo_pixel_in_bounds(const StereoPixel &p, int width, int height) {
  return width > 0 && height > 0 && std::isfinite(p.x) && std::isfinite(p.y) &&
         p.x >= 0 && p.y >= 0 && p.x < width && p.y < height;
}

inline bool stereo_pixel_within(const StereoPixel &a, const StereoPixel &b, double limit) {
  return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(b.x) && std::isfinite(b.y) &&
         std::isfinite(limit) && limit >= 0 && std::hypot(a.x - b.x, a.y - b.y) <= limit;
}

// forward_ok also includes agreement with the independently tracked right
// endpoint during current-pair revalidation. No points are modified here.
inline StereoMatchRejection evaluate_stereo_match(const StereoMatchFilterOptions &o,
    const StereoPixel &left, const StereoPixel &right, const StereoPixel &backward_left,
    bool forward_ok, bool backward_ok, int left_width, int left_height, int right_width, int right_height) {
  if (!o.checks_enabled())
    return StereoMatchRejection::Accept; // Disabled helper is deliberately a no-op.
  if (!stereo_pixel_in_bounds(left, left_width, left_height) ||
      !stereo_pixel_in_bounds(right, right_width, right_height))
    return StereoMatchRejection::InvalidPoint;
  if (!forward_ok)
    return StereoMatchRejection::ForwardTrack;
  if (o.seed_forward_backward) {
    if (!backward_ok || !stereo_pixel_in_bounds(backward_left, left_width, left_height))
      return StereoMatchRejection::BackwardTrack;
    if (!stereo_pixel_within(left, backward_left, o.forward_backward_max_error_px))
      return StereoMatchRejection::ForwardBackward;
  }
  if (o.rectified_epipolar && std::abs(left.y - right.y) > o.rectified_max_vertical_error_px)
    return StereoMatchRejection::Epipolar;
  if (o.rectified_disparity) {
    const double d = o.rectified_disparity_sign * (left.x - right.x);
    // Near-zero disparity is not a useful finite-depth stereo constraint.
    if (!(d > o.rectified_min_disparity_px && d <= o.rectified_max_disparity_px))
      return StereoMatchRejection::Disparity;
  }
  return StereoMatchRejection::Accept;
}

} // namespace ov_core
