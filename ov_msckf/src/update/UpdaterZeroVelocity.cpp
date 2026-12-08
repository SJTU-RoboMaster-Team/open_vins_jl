/*
 * OpenVINS: An Open Platform for Visual-Inertial Research
 * Copyright (C) 2018-2023 Patrick Geneva
 * Copyright (C) 2018-2023 Guoquan Huang
 * Copyright (C) 2018-2023 OpenVINS Contributors
 * Copyright (C) 2018-2019 Kevin Eckenhoff
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "UpdaterZeroVelocity.h"

#include "UpdaterHelper.h"
#include "zupt_stationary_evidence.h"

#include "feat/FeatureDatabase.h"
#include "feat/FeatureHelper.h"
#include "state/Propagator.h"
#include "state/State.h"
#include "state/StateHelper.h"
#include "utils/colors.h"
#include "utils/print.h"
#include "utils/quat_ops.h"

#include <boost/date_time/posix_time/posix_time.hpp>
#include <boost/math/distributions/chi_squared.hpp>
#include <stdexcept>
#include <utility>

using namespace ov_core;
using namespace ov_type;
using namespace ov_msckf;

UpdaterZeroVelocity::UpdaterZeroVelocity(UpdaterOptions &options, NoiseManager &noises, std::shared_ptr<ov_core::FeatureDatabase> db,
                                         std::shared_ptr<Propagator> prop, double gravity_mag, double zupt_max_velocity,
                                         double zupt_noise_multiplier, double zupt_max_disparity,
                                         bool require_visual_stationary, double velocity_sigma, bool require_speed_gate, bool full_state_propagation,
                                         bool stationary_orientation, double stationary_orientation_sigma_rad)
    : _options(options), _noises(noises), _db(db), _prop(prop), _zupt_max_velocity(zupt_max_velocity),
      _zupt_noise_multiplier(zupt_noise_multiplier), _zupt_max_disparity(zupt_max_disparity),
      _require_visual_stationary(require_visual_stationary), _velocity_sigma(velocity_sigma),
      _require_speed_gate(require_speed_gate), _full_state_propagation(full_state_propagation),
      _stationary_orientation(stationary_orientation),
      _stationary_orientation_sigma_rad(stationary_orientation_sigma_rad) {
  if (_stationary_orientation && (!_full_state_propagation ||
      !std::isfinite(_stationary_orientation_sigma_rad) || _stationary_orientation_sigma_rad <= 0.0 ||
      !std::isfinite(_stationary_orientation_sigma_rad * _stationary_orientation_sigma_rad) ||
      _stationary_orientation_sigma_rad * _stationary_orientation_sigma_rad <= 0.0))
    throw std::invalid_argument("stationary orientation requires full prediction and positive finite radians sigma");

  if (_full_state_propagation && (!_require_visual_stationary || _velocity_sigma <= 0.0))
    throw std::invalid_argument("full-state ZUPT requires BOTH stationary gates and a positive velocity sigma");

  if (_require_visual_stationary &&
      (!std::isfinite(_zupt_max_disparity) || _zupt_max_disparity <= 0.0 ||
       !std::isfinite(_zupt_max_velocity) || _zupt_max_velocity <= 0.0)) {
    throw std::invalid_argument("visual-stationary ZUPT requires positive finite disparity and velocity limits");
  }
  if (!std::isfinite(_velocity_sigma) || _velocity_sigma < 0.0 ||
      (_velocity_sigma > 0.0 && (!_require_visual_stationary ||
       !std::isfinite(_velocity_sigma * _velocity_sigma) || _velocity_sigma * _velocity_sigma <= 0.0))) {
    throw std::invalid_argument("ZUPT velocity sigma must be zero (disabled), or have positive finite variance and require BOTH stationary gates");
  }
  if (!_require_speed_gate && _velocity_sigma <= 0.0) {
    throw std::invalid_argument("ZUPT without the speed gate needs a positive velocity sigma, otherwise acceptance cannot remove the estimated speed");
  }
  PRINT_INFO("[ZUPT]: policy=%s max_disparity_px=%.6f min_visual_matches=21 max_velocity_mps=%.6f velocity_sigma_mps=%.6f speed_gate=%d\n",
             _require_visual_stationary ? "visual_and_inertial" : "legacy_visual_override_or_inertial",
             _zupt_max_disparity, _zupt_max_velocity, _velocity_sigma, _require_speed_gate);

  // Gravity
  _gravity << 0.0, 0.0, gravity_mag;

  // Save our raw pixel noise squared
  _noises.sigma_w_2 = std::pow(_noises.sigma_w, 2);
  _noises.sigma_a_2 = std::pow(_noises.sigma_a, 2);
  _noises.sigma_wb_2 = std::pow(_noises.sigma_wb, 2);
  _noises.sigma_ab_2 = std::pow(_noises.sigma_ab, 2);

  // Initialize the chi squared test table with confidence level 0.95
  // https://github.com/KumarRobotics/msckf_vio/blob/050c50defa5a7fd9a04c1eed5687b405f02919b5/src/msckf_vio.cpp#L215-L221
  for (int i = 1; i < 1000; i++) {
    boost::math::chi_squared chi_squared_dist(i);
    chi_squared_table[i] = boost::math::quantile(chi_squared_dist, 0.95);
  }
}

void UpdaterZeroVelocity::reset_stationary_anchor(std::shared_ptr<State> state) {
  auto found = state->_clones_IMU.find(_stationary_anchor_stamp);
  if (_stationary_anchor_owned && found != state->_clones_IMU.end()) {
    StateHelper::marginalize(state, found->second);
    state->_clones_IMU.erase(found);
  }
  _stationary_anchor_stamp = -1.0;
  _stationary_anchor_owned = false;
}

bool UpdaterZeroVelocity::try_update(std::shared_ptr<State> state, double timestamp) {

  // Return if we don't have any imu data yet
  if (imu_data.empty()) {
    reset_stationary_anchor(state);
    last_zupt_state_timestamp = 0.0;
    return false;
  }

  // Return if the state is already at the desired time
  if (state->_timestamp == timestamp) {
    last_zupt_state_timestamp = 0.0;
    return false;
  }

  // Set the last time offset value if we have just started the system up
  if (!have_last_prop_time_offset) {
    last_prop_time_offset = state->_calib_dt_CAMtoIMU->value()(0);
    have_last_prop_time_offset = true;
  }

  // assert that the time we are requesting is in the future
  // assert(timestamp > state->_timestamp);

  // Get what our IMU-camera offset should be (t_imu = t_cam + calib_dt)
  double t_off_new = state->_calib_dt_CAMtoIMU->value()(0);

  // First lets construct an IMU vector of measurements we need
  // double time0 = state->_timestamp+t_off_new;
  double time0 = state->_timestamp + last_prop_time_offset;
  double time1 = timestamp + t_off_new;

  // Select bounding inertial measurements
  std::vector<ov_core::ImuData> imu_recent = Propagator::select_imu_readings(imu_data, time0, time1);

  // Move forward in time
  last_prop_time_offset = t_off_new;

  // Check that we have at least one measurement to propagate with
  if (imu_recent.size() < 2) {
    reset_stationary_anchor(state);
    PRINT_WARNING(RED "[ZUPT]: There are no IMU data to check for zero velocity with!!\n" RESET);
    last_zupt_state_timestamp = 0.0;
    return false;
  }

  // If we should integrate the acceleration and say the velocity should be zero
  // Also if we should still inflate the bias based on their random walk noises
  bool integrated_accel_constraint = false; // untested
  bool model_time_varying_bias = true;
  bool override_with_disparity_check = true;
  bool explicitly_enforce_zero_motion = false;

  // Order of our Jacobian
  std::vector<std::shared_ptr<Type>> Hx_order;
  Hx_order.push_back(state->_imu->q());
  Hx_order.push_back(state->_imu->bg());
  Hx_order.push_back(state->_imu->ba());
  if (integrated_accel_constraint) {
    Hx_order.push_back(state->_imu->v());
  }

  // Large final matrices used for update (we will compress these)
  int h_size = (integrated_accel_constraint) ? 12 : 9;
  int m_size = 6 * ((int)imu_recent.size() - 1);
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(m_size, h_size);
  Eigen::VectorXd res = Eigen::VectorXd::Zero(m_size);

  // IMU intrinsic calibration estimates (static)
  Eigen::Matrix3d Dw = State::Dm(state->_options.imu_model, state->_calib_imu_dw->value());
  Eigen::Matrix3d Da = State::Dm(state->_options.imu_model, state->_calib_imu_da->value());
  Eigen::Matrix3d Tg = State::Tg(state->_calib_imu_tg->value());

  // Loop through all our IMU and construct the residual and Jacobian
  // TODO: should add jacobians here in respect to IMU intrinsics!!
  // State order is: [q_GtoI, bg, ba, v_IinG]
  // Measurement order is: [w_true = 0, a_true = 0 or v_k+1 = 0]
  // w_true = w_m - bw - nw
  // a_true = a_m - ba - R*g - na
  // v_true = v_k - g*dt + R^T*(a_m - ba - na)*dt
  double dt_summed = 0;
  for (size_t i = 0; i < imu_recent.size() - 1; i++) {

    // Precomputed values
    double dt = imu_recent.at(i + 1).timestamp - imu_recent.at(i).timestamp;
    Eigen::Vector3d a_hat = state->_calib_imu_ACCtoIMU->Rot() * Da * (imu_recent.at(i).am - state->_imu->bias_a());
    Eigen::Vector3d w_hat = state->_calib_imu_GYROtoIMU->Rot() * Dw * (imu_recent.at(i).wm - state->_imu->bias_g() - Tg * a_hat);

    // Measurement noise (convert from continuous to discrete)
    // NOTE: The dt time might be different if we have "cut" any imu measurements
    // NOTE: We are performing "whittening" thus, we will decompose R_meas^-1 = L*L^t
    // NOTE: This is then multiplied to the residual and Jacobian (equivalent to just updating with R_meas)
    // NOTE: See Maybeck Stochastic Models, Estimation, and Control Vol. 1 Equations (7-21a)-(7-21c)
    double w_omega = std::sqrt(dt) / _noises.sigma_w;
    double w_accel = std::sqrt(dt) / _noises.sigma_a;
    double w_accel_v = 1.0 / (std::sqrt(dt) * _noises.sigma_a);

    // Measurement residual (true value is zero)
    res.block(6 * i + 0, 0, 3, 1) = -w_omega * w_hat;
    if (!integrated_accel_constraint) {
      res.block(6 * i + 3, 0, 3, 1) = -w_accel * (a_hat - state->_imu->Rot() * _gravity);
    } else {
      res.block(6 * i + 3, 0, 3, 1) = -w_accel_v * (state->_imu->vel() - _gravity * dt + state->_imu->Rot().transpose() * a_hat * dt);
    }

    // Measurement Jacobian
    Eigen::Matrix3d R_GtoI_jacob = (state->_options.do_fej) ? state->_imu->Rot_fej() : state->_imu->Rot();
    H.block(6 * i + 0, 3, 3, 3) = -w_omega * Eigen::Matrix3d::Identity();
    if (!integrated_accel_constraint) {
      H.block(6 * i + 3, 0, 3, 3) = -w_accel * skew_x(R_GtoI_jacob * _gravity);
      H.block(6 * i + 3, 6, 3, 3) = -w_accel * Eigen::Matrix3d::Identity();
    } else {
      H.block(6 * i + 3, 0, 3, 3) = -w_accel_v * R_GtoI_jacob.transpose() * skew_x(a_hat) * dt;
      H.block(6 * i + 3, 6, 3, 3) = -w_accel_v * R_GtoI_jacob.transpose() * dt;
      H.block(6 * i + 3, 9, 3, 3) = w_accel_v * Eigen::Matrix3d::Identity();
    }
    dt_summed += dt;
  }

  // Compress the system (we should be over determined)
  UpdaterHelper::measurement_compress_inplace(H, res);
  if (H.rows() < 1) {
    return false;
  }

  // Multiply our noise matrix by a fixed amount
  // We typically need to treat the IMU as being "worst" to detect / not become overconfident
  Eigen::MatrixXd R = _zupt_noise_multiplier * Eigen::MatrixXd::Identity(res.rows(), res.rows());

  // Next propagate the biases forward in time
  // NOTE: G*Qd*G^t = dt*Qd*dt = dt*(1/dt*Qc)*dt = dt*Qc
  Eigen::MatrixXd Q_bias = Eigen::MatrixXd::Identity(6, 6);
  Q_bias.block(0, 0, 3, 3) *= dt_summed * _noises.sigma_wb_2;
  Q_bias.block(3, 3, 3, 3) *= dt_summed * _noises.sigma_ab_2;

  // Chi2 distance check
  // NOTE: we also append the propagation we "would do before the update" if this was to be accepted (just the bias evolution)
  // NOTE: we don't propagate first since if we fail the chi2 then we just want to return and do normal logic
  Eigen::MatrixXd P_marg = StateHelper::get_marginal_covariance(state, Hx_order);
  if (model_time_varying_bias) {
    P_marg.block(3, 3, 6, 6) += Q_bias;
  }
  Eigen::MatrixXd S = H * P_marg * H.transpose() + R;
  double chi2 = res.dot(S.llt().solve(res));

  // Get our threshold (we precompute up to 1000 but handle the case that it is more)
  double chi2_check;
  if (res.rows() < 1000) {
    chi2_check = chi_squared_table[res.rows()];
  } else {
    boost::math::chi_squared chi_squared_dist(res.rows());
    chi2_check = boost::math::quantile(chi_squared_dist, 0.95);
    PRINT_WARNING(YELLOW "[ZUPT]: chi2_check over the residual limit - %d\n" RESET, (int)res.rows());
  }

  // Check if the image disparity
  bool disparity_passed = false;
  int num_features = 0;
  double disp_avg = 0.0;
  double disp_var = 0.0;
  if (override_with_disparity_check) {

    // Get the disparity statistics from this image to the previous
    double time0_cam = state->_timestamp;
    double time1_cam = timestamp;
    FeatureHelper::compute_disparity(_db, time0_cam, time1_cam, disp_avg, disp_var, num_features);

    // Check if this disparity is enough to be classified as moving
    disparity_passed = (disp_avg < _zupt_max_disparity && num_features > 20);
    if (disparity_passed) {
      PRINT_INFO(CYAN "[ZUPT]: passed disparity (%.3f < %.3f, %d features)\n" RESET, disp_avg, _zupt_max_disparity, (int)num_features);
    } else {
      PRINT_DEBUG(YELLOW "[ZUPT]: failed disparity (%.3f > %.3f, %d features)\n" RESET, disp_avg, _zupt_max_disparity, (int)num_features);
    }
  }

  // Check if we are currently zero velocity
  // We need to pass the chi2 and not be above our velocity threshold
  const double speed = state->_imu->vel().norm();
  const double chi2_limit = _options.chi2_multipler * chi2_check;
  // At nearly constant velocity, IMU stationarity alone can accept an update
  // that freezes real image motion. The opt-in policy requires both sensors;
  // missing or invalid visual evidence falls back to the normal VIO update.
  const auto evidence = evaluate_stationary_evidence(disp_avg, num_features, _zupt_max_disparity,
                                                     chi2, chi2_limit, speed, _zupt_max_velocity,
                                                     _require_speed_gate);
  bool anchor_stationary = true;
  if (_stationary_orientation && _stationary_anchor_stamp >= 0.0) {
    double anchor_disparity = 0.0, anchor_variance = 0.0;
    int anchor_matches = 0;
    FeatureHelper::compute_disparity(_db, _stationary_anchor_stamp, timestamp,
                                     anchor_disparity, anchor_variance, anchor_matches);
    // Small per-frame motion can accumulate. Require the retained stationary
    // anchor's tracks to agree as well; missing/expired evidence releases the
    // constraint instead of freezing a slowly moving camera indefinitely.
    anchor_stationary = anchor_matches > 20 && std::isfinite(anchor_disparity) &&
                        anchor_disparity < 3.0 * _zupt_max_disparity;
    if (!anchor_stationary)
      PRINT_INFO("[ZUPT-ANCHOR-GATE]: sensor_stamp_s=%.9f anchor_stamp_s=%.9f disparity_px=%.6f matches=%d\n",
                 timestamp, _stationary_anchor_stamp, anchor_disparity, anchor_matches);
  }
  const bool rejected_local = _require_visual_stationary
                            ? !evidence.accepted
                            : (!disparity_passed &&
                               (chi2 > chi2_limit || (_require_speed_gate && speed > _zupt_max_velocity)));
  const bool rejected = rejected_local || !anchor_stationary;
  if (rejected) {
    reset_stationary_anchor(state);
    if (last_zupt_count > 0) {
      const Eigen::MatrixXd Pv = StateHelper::get_marginal_covariance(state, {state->_imu->v()});
      PRINT_INFO("[ZUPT-RELEASE]: sensor_stamp_s=%.9f state_stamp_s=%.9f gap_s=%.9f accepted_count=%d "
                 "speed_mps=%.9f std_vz=%.9f ba_z=%.9f full_predict=%d\n",
                 timestamp, state->_timestamp, timestamp-state->_timestamp, last_zupt_count,
                 speed, std::sqrt(Pv(2,2)), state->_imu->bias_a()(2), _full_state_propagation);
    }
    last_zupt_state_timestamp = 0.0;
    last_zupt_count = 0;
    if (_require_visual_stationary) {
      PRINT_INFO(YELLOW "[ZUPT]: rejected sensor_stamp_s=%.9f policy=visual_and_inertial visual_stationary=%d "
                        "inertial_stationary=%d disparity_px=%.6f matches=%d limit_px=%.6f speed_mps=%.6f "
                        "chi2=%.6f chi2_limit=%.6f speed_gate=%d\n" RESET,
                 timestamp, evidence.visual_stationary, evidence.inertial_stationary, disp_avg,
                 num_features, _zupt_max_disparity, speed, chi2, chi2_limit, _require_speed_gate);
    }
    PRINT_DEBUG(YELLOW "[ZUPT]: rejected |v_IinG| = %.3f (chi2 %.3f > %.3f)\n" RESET, state->_imu->vel().norm(), chi2,
                _options.chi2_multipler * chi2_check);
    return false;
  }
  // Validate coverage before any feature cleanup or state mutation.
  if (_full_state_propagation &&
      (!(time1 > time0) || !std::isfinite(dt_summed) || std::abs(dt_summed-(time1-time0)) > 1e-4)) {
    reset_stationary_anchor(state);
    return false;
  }
  PRINT_INFO(CYAN "[ZUPT]: accepted |v_IinG| = %.3f (chi2 %.3f < %.3f) sensor_stamp_s=%.9f "
                  "disparity_px=%.6f matches=%d require_visual=%d\n" RESET,
             speed, chi2, chi2_limit, timestamp, disp_avg, num_features, _require_visual_stationary);

  // Do our update, only do this update if we have previously detected
  // If we have succeeded, then we should remove the current timestamp feature tracks
  // This is because we will not clone at this timestep and instead do our zero velocity update
  // NOTE: We want to keep the tracks from the second time we have called the zv-upt since this won't have a clone
  // NOTE: All future times after the second call to this function will also *not* have a clone, so we can remove those
  if (last_zupt_count >= 2) {
    _db->cleanup_measurements_exact(last_zupt_state_timestamp);
  }

  // Else we are good, update the system
  // 1) update with our IMU measurements directly
  // 2) propagate and then explicitly say that our ori, pos, and vel should be zero
  if (_full_state_propagation) {
    // The stationary decision above is read-only. Once accepted, perform the
    // SAME q/p/v/bias and covariance prediction as the moving branch, without
    // creating a clone for a frame whose geometry will not be consumed.
    // Apply only a velocity observation: using these same IMU samples again
    // as independent gravity/gyro measurements would double-count them.
    const double state_time_before = state->_timestamp;
    const Eigen::Vector3d p_before = state->_imu->pos();
    if (_stationary_orientation && state->_clones_IMU.count(_stationary_anchor_stamp) == 0) {
      _stationary_anchor_stamp = state->_timestamp;
      _stationary_anchor_owned = state->_clones_IMU.count(_stationary_anchor_stamp) == 0;
      if (_stationary_anchor_owned) StateHelper::augment_clone(state, Eigen::Vector3d::Zero());
    }
    _prop->propagate_and_clone(state, timestamp, false);
    const Eigen::Vector3d v_pred = state->_imu->vel();
    const Eigen::Vector3d ba_pred = state->_imu->bias_a();
    const Eigen::MatrixXd Pv = StateHelper::get_marginal_covariance(state, {state->_imu->v()});
    Hx_order = {state->_imu->v()};
    H = Eigen::Matrix3d::Identity();
    res = -v_pred;
    R = (_velocity_sigma * _velocity_sigma) * Eigen::Matrix3d::Identity();
    if (_stationary_orientation) {
      const auto anchor = state->_clones_IMU.at(_stationary_anchor_stamp);
      const Eigen::Vector3d phi = log_so3(anchor->Rot() * state->_imu->Rot().transpose());
      // JPL local errors: R' = Exp(-dtheta) R. For h=Log(Rc Ra^T),
      // z-h = Log(Ra Rc^T), Ha=Jl^{-1}(phi), Hc=-Jr^{-1}(phi).
      // Linearize BOTH rotations at FEJ, preserving the common yaw gauge.
      const Eigen::Vector3d phi_jac = state->_options.do_fej
          ? log_so3(anchor->Rot_fej() * state->_imu->Rot_fej().transpose()) : phi;
      Hx_order = {anchor->q(), state->_imu->q(), state->_imu->v()};
      H = Eigen::MatrixXd::Zero(6, 9);
      H.block<3,3>(0,0) = Jl_so3(phi_jac).inverse();
      H.block<3,3>(0,3) = -Jr_so3(phi_jac).inverse();
      H.block<3,3>(3,6).setIdentity();
      res = Eigen::VectorXd::Zero(6);
      res.head<3>() = phi;
      res.tail<3>() = -v_pred;
      R = Eigen::MatrixXd::Zero(6,6);
      R.topLeftCorner<3,3>() = std::pow(_stationary_orientation_sigma_rad,2) * Eigen::Matrix3d::Identity();
      R.bottomRightCorner<3,3>() = std::pow(_velocity_sigma,2) * Eigen::Matrix3d::Identity();
    }
    StateHelper::EKFUpdate(state, Hx_order, H, res, R);
    PRINT_INFO("[ZUPT-PREDICT]: sensor_stamp_s=%.9f dt_s=%.9f imu_dt_s=%.9f "
               "speed_pred_mps=%.9f speed_after_mps=%.9f std_vz_pred=%.9f "
               "dp_m=%.9f dba_mps2=%.9f\n",
               timestamp, timestamp-state_time_before, dt_summed, v_pred.norm(),
               state->_imu->vel().norm(), std::sqrt(Pv(2,2)),
               (state->_imu->pos()-p_before).norm(), (state->_imu->bias_a()-ba_pred).norm());

  } else if (!explicitly_enforce_zero_motion) {

    // Only after the unchanged visual AND inertial decision has accepted the
    // sample, optionally observe global velocity as zero. The normal IMU
    // stationarity residual has no direct velocity Jacobian. Append one
    // observation per camera update (not per IMU sample), with independent
    // m/s noise, and let the EKF update all cross-covariances consistently.
    if (_velocity_sigma > 0.0) {
      const int imu_rows = H.rows();
      const int imu_cols = H.cols();
      Eigen::MatrixXd augmented_H = Eigen::MatrixXd::Zero(imu_rows + 3, imu_cols + 3);
      augmented_H.topLeftCorner(imu_rows, imu_cols) = H;
      augmented_H.bottomRightCorner(3, 3).setIdentity();
      Eigen::VectorXd augmented_res = Eigen::VectorXd::Zero(imu_rows + 3);
      augmented_res.head(imu_rows) = res;
      augmented_res.tail(3) = -state->_imu->vel();
      Eigen::MatrixXd augmented_R = Eigen::MatrixXd::Zero(imu_rows + 3, imu_rows + 3);
      augmented_R.topLeftCorner(imu_rows, imu_rows) = R;
      augmented_R.bottomRightCorner(3, 3) =
          (_velocity_sigma * _velocity_sigma) * Eigen::Matrix3d::Identity();
      Hx_order.push_back(state->_imu->v());
      H = std::move(augmented_H);
      res = std::move(augmented_res);
      R = std::move(augmented_R);
    }

    // Next propagate the biases forward in time
    // NOTE: G*Qd*G^t = dt*Qd*dt = dt*Qc
    if (model_time_varying_bias) {
      Eigen::MatrixXd Phi_bias = Eigen::MatrixXd::Identity(6, 6);
      std::vector<std::shared_ptr<Type>> Phi_order;
      Phi_order.push_back(state->_imu->bg());
      Phi_order.push_back(state->_imu->ba());
      StateHelper::EKFPropagation(state, Phi_order, Phi_order, Phi_bias, Q_bias);
    }

    // Finally move the state time forward
    StateHelper::EKFUpdate(state, Hx_order, H, res, R);
    state->_timestamp = timestamp;
    if (_velocity_sigma > 0.0) {
      PRINT_INFO(CYAN "[ZUPT-VEL]: sensor_stamp_s=%.9f speed_before_mps=%.6f speed_after_mps=%.6f sigma_mps=%.6f\n" RESET,
                 timestamp, speed, state->_imu->vel().norm(), _velocity_sigma);
    }

  } else {

    // Propagate the state forward in time
    double time0_cam = last_zupt_state_timestamp;
    double time1_cam = timestamp;
    _prop->propagate_and_clone(state, time1_cam);

    // Create the update system!
    H = Eigen::MatrixXd::Zero(9, 15);
    res = Eigen::VectorXd::Zero(9);
    R = Eigen::MatrixXd::Identity(9, 9);

    // residual (order is ori, pos, vel)
    Eigen::Matrix3d R_GtoI0 = state->_clones_IMU.at(time0_cam)->Rot();
    Eigen::Vector3d p_I0inG = state->_clones_IMU.at(time0_cam)->pos();
    Eigen::Matrix3d R_GtoI1 = state->_clones_IMU.at(time1_cam)->Rot();
    Eigen::Vector3d p_I1inG = state->_clones_IMU.at(time1_cam)->pos();
    res.block(0, 0, 3, 1) = -log_so3(R_GtoI0 * R_GtoI1.transpose());
    res.block(3, 0, 3, 1) = p_I1inG - p_I0inG;
    res.block(6, 0, 3, 1) = state->_imu->vel();
    res *= -1;

    // jacobian (order is q0, p0, q1, p1, v0)
    Hx_order.clear();
    Hx_order.push_back(state->_clones_IMU.at(time0_cam));
    Hx_order.push_back(state->_clones_IMU.at(time1_cam));
    Hx_order.push_back(state->_imu->v());
    if (state->_options.do_fej) {
      R_GtoI0 = state->_clones_IMU.at(time0_cam)->Rot_fej();
    }
    H.block(0, 0, 3, 3) = Eigen::Matrix3d::Identity();
    H.block(0, 6, 3, 3) = -R_GtoI0;
    H.block(3, 3, 3, 3) = -Eigen::Matrix3d::Identity();
    H.block(3, 9, 3, 3) = Eigen::Matrix3d::Identity();
    H.block(6, 12, 3, 3) = Eigen::Matrix3d::Identity();

    // noise (order is ori, pos, vel)
    R.block(0, 0, 3, 3) *= std::pow(1e-2, 2);
    R.block(3, 3, 3, 3) *= std::pow(1e-1, 2);
    R.block(6, 6, 3, 3) *= std::pow(1e-1, 2);

    // finally update and remove the old clone
    StateHelper::EKFUpdate(state, Hx_order, H, res, R);
    StateHelper::marginalize(state, state->_clones_IMU.at(time1_cam));
    state->_clones_IMU.erase(time1_cam);
  }

  // Finally return
  last_zupt_state_timestamp = timestamp;
  last_zupt_count++;
  return true;
}
