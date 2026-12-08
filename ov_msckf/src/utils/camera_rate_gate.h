#ifndef OV_MSCKF_CAMERA_RATE_GATE_H
#define OV_MSCKF_CAMERA_RATE_GATE_H

#include <algorithm>
#include <cmath>

namespace ov_msckf {

// Sensor-time rate limit shared by ROS1 mono and stereo ingress. Advance the
// scheduled phase, rather than adding a period to each accepted arrival: that
// would discard alternate frames when a nominal-rate source has slight jitter.
class CameraRateGate {
public:
  // period_s must remain fixed for this gate. A small, bounded early allowance
  // absorbs timestamp jitter, not sustained input rates above the configured
  // limit. Rejected duplicate/backward/nonfinite stamps never change state.
  bool accept(double timestamp, double period_s) {
    if (!std::isfinite(timestamp) || !std::isfinite(period_s) || period_s <= 0.0)
      return false;
    if (!initialized_) {
      initialized_ = true;
      origin_ = last_seen_ = timestamp;
      next_due_ = period_s;
      return true;
    }
    if (timestamp <= last_seen_)
      return false;
    const double elapsed = timestamp - origin_;
    if (!std::isfinite(elapsed))
      return false;
    last_seen_ = timestamp;
    const double early_allowance = std::min(0.0005, 0.01 * period_s);
    if (elapsed + early_allowance < next_due_)
      return false;
    if (elapsed >= next_due_ + period_s) {
      // A missed whole period is not credit for a subsequent catch-up burst.
      origin_ = timestamp;
      next_due_ = period_s;
    } else {
      // Keep arithmetic relative to an origin to avoid repeatedly adding a
      // short period to an epoch timestamp (which accumulates rounding error).
      next_due_ += period_s;
    }
    return true;
  }

private:
  bool initialized_ = false;
  double origin_ = 0.0;
  double last_seen_ = 0.0;
  double next_due_ = 0.0;
};

} // namespace ov_msckf

#endif // OV_MSCKF_CAMERA_RATE_GATE_H
