#ifndef OV_MSCKF_ZUPT_STATIONARY_EVIDENCE_H
#define OV_MSCKF_ZUPT_STATIONARY_EVIDENCE_H

#include <cmath>

namespace ov_msckf {

struct StationaryEvidence {
  bool visual_stationary;
  bool inertial_stationary;
  bool accepted;
};

/**
 * @brief Decide whether an image interval can be treated as zero motion.
 *
 * The estimated filter speed is *not* independent evidence of motion: it is the
 * state that the zero-velocity update is supposed to correct. Gating the update
 * by that same estimate is circular. After any velocity error the only
 * measurement able to remove it stays disabled (a static platform gives no
 * visual parallax to triangulate against), so the inertial state integrates
 * unbounded until the estimator is re-initialized.
 *
 * @param require_speed_gate When true (legacy), the current speed estimate must
 *                           be below max_speed. When false, stationarity is
 *                           decided by visual disparity and the IMU residual
 *                           only, and the velocity observation removes the
 *                           estimated speed.
 */
inline StationaryEvidence evaluate_stationary_evidence(
    double disparity, int feature_count, double max_disparity, double chi2,
    double chi2_limit, double speed, double max_speed,
    bool require_speed_gate = true) {
  const bool visual_stationary = std::isfinite(disparity) && disparity >= 0.0 &&
      std::isfinite(max_disparity) && max_disparity > 0.0 &&
      feature_count > 20 && disparity < max_disparity;
  const bool inertial_consistent = std::isfinite(chi2) && chi2 >= 0.0 &&
      std::isfinite(chi2_limit) && chi2_limit > 0.0 && chi2 <= chi2_limit;
  const bool speed_stationary = std::isfinite(speed) && speed >= 0.0 &&
      std::isfinite(max_speed) && max_speed > 0.0 && speed <= max_speed;
  // A finite non-negative speed is always required so a corrupted state can
  // never accept the update, but the magnitude is evidence only when gated.
  const bool inertial_stationary = inertial_consistent &&
      std::isfinite(speed) && speed >= 0.0 &&
      (!require_speed_gate || speed_stationary);
  return {visual_stationary, inertial_stationary,
          visual_stationary && inertial_stationary};
}

}  // namespace ov_msckf

#endif  // OV_MSCKF_ZUPT_STATIONARY_EVIDENCE_H
