#include <gtest/gtest.h>
#include <Eigen/Dense>
#include <random>
#include "types/JPLQuat.h"
#include "utils/quat_ops.h"

namespace {
using Eigen::Matrix3d;
using Eigen::Vector3d;
using ov_core::exp_so3;
using ov_core::log_so3;

// EKF residual is z-h, with z=0 and h=Log(Rc Ra^T)=-Log(Ra Rc^T).
Vector3d prediction(const Matrix3d &anchor, const Matrix3d &current) {
  return -log_so3(anchor * current.transpose());
}
Matrix3d perturb(const Matrix3d &rotation, const Vector3d &delta) {
  ov_type::JPLQuat q;
  q.set_value(ov_core::rot_2_quat(rotation));
  q.update(delta); // Actual production retraction: Exp(-delta) * R.
  return q.Rot();
}
void jacobians(const Matrix3d &anchor, const Matrix3d &current,
               Matrix3d &anchor_h, Matrix3d &current_h) {
  const Vector3d r = log_so3(anchor * current.transpose());
  anchor_h = ov_core::Jl_so3(r).inverse();
  current_h = -ov_core::Jr_so3(r).inverse();
}
void finite_difference(const Matrix3d &anchor, const Matrix3d &current,
                       Matrix3d &anchor_h, Matrix3d &current_h) {
  const double eps = 1e-7;
  for (int axis = 0; axis < 3; ++axis) {
    const Vector3d d = eps * Vector3d::Unit(axis);
    anchor_h.col(axis) = (prediction(perturb(anchor, d), current) -
                           prediction(perturb(anchor, -d), current)) / (2 * eps);
    current_h.col(axis) = (prediction(anchor, perturb(current, d)) -
                            prediction(anchor, perturb(current, -d))) / (2 * eps);
  }
}
TEST(ZuptRelativeRotationMath, ActualJplRetractionMatchesBothLocalJacobians) {
  std::mt19937 generator(20261130);
  std::normal_distribution<double> random(0.0, 1.0);
  for (int i = 0; i < 100; ++i) {
    const Vector3d a(random(generator), random(generator), random(generator));
    const Vector3d difference(random(generator), random(generator), random(generator));
    const Matrix3d anchor = exp_so3(a);
    const Matrix3d current = exp_so3(0.3 * difference) * anchor;
    Matrix3d analytic_a, analytic_c, numeric_a, numeric_c;
    jacobians(anchor, current, analytic_a, analytic_c);
    finite_difference(anchor, current, numeric_a, numeric_c);
    EXPECT_LT((analytic_a - numeric_a).norm(), 1e-7);
    EXPECT_LT((analytic_c - numeric_c).norm(), 1e-7);
  }
}
TEST(ZuptRelativeRotationMath, EqualTiltedAttitudesUseIdentityMinusIdentity) {
  const Matrix3d anchor = exp_so3(Vector3d(0.7, -0.4, 1.1));
  Matrix3d numeric_a, numeric_c;
  finite_difference(anchor, anchor, numeric_a, numeric_c);
  EXPECT_LT((numeric_a - Matrix3d::Identity()).norm(), 1e-8);
  EXPECT_LT((numeric_c + Matrix3d::Identity()).norm(), 1e-8);
  // Explicitly catch copying the old dormant branch's -R_anchor block.
  EXPECT_GT((numeric_c + anchor).norm(), 0.5);
}
TEST(ZuptRelativeRotationMath, FejJacobiansPreserveCommonGlobalRotationNullspace) {
  const Matrix3d anchor_fej = exp_so3(Vector3d(0.5, 0.3, -0.8));
  const Matrix3d current_fej = exp_so3(Vector3d(0.08, -0.05, 0.03)) * anchor_fej;
  Matrix3d h_a, h_c, numeric_a, numeric_c;
  jacobians(anchor_fej, current_fej, h_a, h_c);
  finite_difference(anchor_fej, current_fej, numeric_a, numeric_c);
  EXPECT_LT((h_a - numeric_a).norm(), 1e-7);
  EXPECT_LT((h_c - numeric_c).norm(), 1e-7);
  // Each local JPL perturbation for one common global rotation is R_i * delta_G.
  EXPECT_LT((h_a * anchor_fej + h_c * current_fej).norm(), 1e-12);
  const Matrix3d common_global = exp_so3(Vector3d(0.3, -0.2, 0.4));
  EXPECT_LT((prediction(anchor_fej * common_global, current_fej * common_global) -
             prediction(anchor_fej, current_fej)).norm(), 1e-12);
  EXPECT_GT((anchor_fej - anchor_fej * current_fej).norm(), 0.5);
}
TEST(ZuptRelativeRotationMath, ResidualAndMeasurementJacobianGiveCorrectCorrectionSign) {
  const Matrix3d anchor = exp_so3(Vector3d(0.7, -0.3, 0.4));
  const Matrix3d current = exp_so3(Vector3d(0.01, 0.015, -0.02)) * anchor;
  const Vector3d residual = log_so3(anchor * current.transpose());
  Matrix3d h_a, h_c;
  jacobians(anchor, current, h_a, h_c);
  const Vector3d dx = h_c.inverse() * residual; // Known anchor limiting case.
  const double corrected = log_so3(anchor * perturb(current, dx).transpose()).norm();
  EXPECT_LT(corrected, residual.norm() * 1e-3);
  const double wrong_sign = log_so3(anchor * perturb(current, -dx).transpose()).norm();
  EXPECT_GT(wrong_sign, residual.norm() * 1.9);
}
} // namespace
