#include <gtest/gtest.h>
#include <Eigen/Eigenvalues>

#include <cstddef>
#include <memory>
#include <limits>
#include <stdexcept>
#include <vector>
#include <utility>

#include "cam/CamRadtan.h"
#include "core/VioManager.h"
#include "feat/FeatureDatabase.h"
#include "feat/Feature.h"
#include "state/Propagator.h"
#include "state/State.h"
#include "state/StateHelper.h"
#include "track/TrackBase.h"
#include "update/UpdaterOptions.h"
#include "update/UpdaterZeroVelocity.h"
#include "utils/NoiseManager.h"
#include "utils/sensor_data.h"

// Also compiled standalone for the independent JPL finite-difference audit.
#include "test_zupt_relative_rotation_math.cpp"

namespace {

using ov_core::FeatureDatabase;
using ov_core::ImuData;
using ov_msckf::NoiseManager;
using ov_msckf::Propagator;
using ov_msckf::State;
using ov_msckf::StateOptions;
using ov_msckf::UpdaterOptions;
using ov_msckf::UpdaterZeroVelocity;

ov_msckf::VioManagerOptions manager_options() {
  ov_msckf::VioManagerOptions options;
  options.state_options.num_cameras = 1;
  options.state_options.max_clone_size = 5;
  options.state_options.max_slam_features = 0;
  options.use_aruco = false;
  options.use_klt = true;
  options.use_stereo = false;
  options.histogram_method = ov_core::TrackBase::NONE;
  options.num_opencv_threads = 1;

  auto camera = std::make_shared<ov_core::CamRadtan>(64, 48);
  Eigen::Matrix<double, 8, 1> intrinsics;
  intrinsics << 40.0, 40.0, 32.0, 24.0, 0.0, 0.0, 0.0, 0.0;
  camera->set_value(intrinsics);
  options.camera_intrinsics.emplace(0, camera);
  Eigen::Matrix<double, 7, 1> extrinsics;
  extrinsics << 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0;
  options.camera_extrinsics.emplace(0, extrinsics);
  options.init_options.num_cameras = 1;
  options.init_options.camera_intrinsics = options.camera_intrinsics;
  options.init_options.camera_extrinsics = options.camera_extrinsics;
  options.init_options.init_window_time = 2.0;
  options.vec_dw << 1.0, 0.0, 0.0, 1.0, 0.0, 1.0;
  options.vec_da << 1.0, 0.0, 0.0, 1.0, 0.0, 1.0;
  options.vec_tg.setZero();
  options.q_GYROtoIMU << 0.0, 0.0, 0.0, 1.0;
  options.q_ACCtoIMU << 0.0, 0.0, 0.0, 1.0;
  options.try_zupt = true;
  options.zupt_require_visual_stationary = true;
  options.zupt_max_disparity = 0.5;
  return options;
}

class TestVioManager final : public ov_msckf::VioManager {
public:
  explicit TestVioManager(ov_msckf::VioManagerOptions &options)
      : VioManager(options) {}

  using VioManager::state;
  using VioManager::trackFEATS;
  using VioManager::updaterZUPT;

  void finish_static_initialization(double timestamp) {
    state->_timestamp = timestamp;
    is_initialized_vio = true;
  }
};

struct ZuptFixture {
  StateOptions state_options;
  NoiseManager noises;
  UpdaterOptions updater_options;
  std::shared_ptr<State> state;
  std::shared_ptr<FeatureDatabase> database;
  std::shared_ptr<Propagator> propagator;
  std::unique_ptr<UpdaterZeroVelocity> updater;

  ZuptFixture(bool require_visual_stationary, double max_disparity,
              double speed, double accel_residual, double disparity,
              double velocity_sigma = 0.0, bool require_speed_gate = true,
              bool full_state_propagation = false,
              bool stationary_orientation = false,
              double stationary_orientation_sigma = 0.005, double gyro_z = 0.0) {
    state = std::make_shared<State>(state_options);
    state->_timestamp = 1.0;
    // Initialize the composite IMU, not just its child velocity: EKF update()
    // starts from the parent value and then synchronizes all child variables.
    Eigen::Matrix<double, 16, 1> initial_imu = state->_imu->value();
    initial_imu.segment<3>(7) << speed, 0.0, 0.0;
    state->_imu->set_value(initial_imu);
    state->_imu->set_fej(initial_imu);

    database = std::make_shared<FeatureDatabase>();
    for (std::size_t feature = 0; feature < 25; ++feature) {
      const float u = static_cast<float>(feature * 4);
      const float v = static_cast<float>(feature * 2);
      database->update_feature(feature, 1.0, 0, u, v, u, v);
      database->update_feature(feature, 1.1, 0, u + static_cast<float>(disparity),
                               v, u + static_cast<float>(disparity), v);
      database->get_feature(feature)->to_delete = false;
    }

    propagator = std::make_shared<Propagator>(noises, 9.81);
    for (int index = 0; index <= 10; ++index) {
      ImuData sample;
      sample.timestamp = 1.0 + 0.01 * index;
      sample.wm << 0.0, 0.0, gyro_z;
      sample.am << 0.0, 0.0, 9.81 + accel_residual;
      updater_imu_.push_back(sample);
    }

    updater.reset(new UpdaterZeroVelocity(
        updater_options, noises, database, propagator, 9.81, 0.1, 1.0,
        max_disparity, require_visual_stationary, velocity_sigma,
        require_speed_gate, full_state_propagation, stationary_orientation,
        stationary_orientation_sigma));
    for (const ImuData& sample : updater_imu_) {
      updater->feed_imu(sample);
      propagator->feed_imu(sample);
    }
  }

 private:
  std::vector<ImuData> updater_imu_;
};

TEST(UpdaterZeroVelocityIntegration, LegacyVisualOverrideStillAcceptsPassingImu) {
  ZuptFixture fixture(false, 0.0, 0.02, 0.0, 1.0);

  EXPECT_TRUE(fixture.updater->try_update(fixture.state, 1.1));
  EXPECT_DOUBLE_EQ(fixture.state->_timestamp, 1.1);
}

TEST(UpdaterZeroVelocityIntegration, OptInRejectsImuPassWhenTrackedFeaturesMove) {
  ZuptFixture fixture(true, 0.5, 0.02, 0.0, 1.0);

  EXPECT_FALSE(fixture.updater->try_update(fixture.state, 1.1));
  EXPECT_DOUBLE_EQ(fixture.state->_timestamp, 1.0);
}

TEST(UpdaterZeroVelocityIntegration, OptInAcceptsVisualAndInertialStillness) {
  ZuptFixture fixture(true, 0.5, 0.02, 0.0, 0.1);

  EXPECT_TRUE(fixture.updater->try_update(fixture.state, 1.1));
  EXPECT_DOUBLE_EQ(fixture.state->_timestamp, 1.1);
}

TEST(UpdaterZeroVelocityIntegration, OptInRejectsVisualStillnessAboveSpeedLimit) {
  ZuptFixture fixture(true, 0.5, 0.2, 0.0, 0.1);

  EXPECT_FALSE(fixture.updater->try_update(fixture.state, 1.1));
  EXPECT_DOUBLE_EQ(fixture.state->_timestamp, 1.0);
}

TEST(UpdaterZeroVelocityIntegration, OptInRejectsVisualStillnessWithImuResidual) {
  ZuptFixture fixture(true, 0.5, 0.02, 1.0, 0.1);

  EXPECT_FALSE(fixture.updater->try_update(fixture.state, 1.1));
  EXPECT_DOUBLE_EQ(fixture.state->_timestamp, 1.0);
}

TEST(UpdaterZeroVelocityIntegration, VelocityObservationDisabledRetainsResidualVelocity) {
  ZuptFixture fixture(true, 0.5, 0.045, 0.0, 0.1);
  const Eigen::MatrixXd before = ov_msckf::StateHelper::get_marginal_covariance(
      fixture.state, {fixture.state->_imu->v()});

  ASSERT_TRUE(fixture.updater->try_update(fixture.state, 1.1));
  EXPECT_NEAR(0.045, fixture.state->_imu->vel()(0), 1e-12);
  EXPECT_TRUE(before.isApprox(ov_msckf::StateHelper::get_marginal_covariance(
      fixture.state, {fixture.state->_imu->v()}), 1e-12));
}

TEST(UpdaterZeroVelocityIntegration, VelocityObservationUsesEkfGainAndCrossCovariances) {
  ZuptFixture fixture(true, 0.5, 0.045, 0.0, 0.1, 0.01);
  Eigen::Matrix<double, 6, 6> covariance = Eigen::Matrix<double, 6, 6>::Zero();
  covariance.topLeftCorner<3, 3>() = 0.04 * Eigen::Matrix3d::Identity();
  covariance.bottomRightCorner<3, 3>() = 0.0004 * Eigen::Matrix3d::Identity();
  covariance.topRightCorner<3, 3>() = 0.0001 * Eigen::Matrix3d::Identity();
  covariance.bottomLeftCorner<3, 3>() = 0.0001 * Eigen::Matrix3d::Identity();
  ov_msckf::StateHelper::set_initial_covariance(
      fixture.state, covariance, {fixture.state->_imu->p(), fixture.state->_imu->v()});

  ASSERT_TRUE(fixture.updater->try_update(fixture.state, 1.1));
  // R=.0001, Pvv=.0004: v_new=(1-.8)*v, not a hard zero/reset.
  EXPECT_NEAR(0.009, fixture.state->_imu->vel()(0), 1e-10);
  EXPECT_NEAR(-0.009, fixture.state->_imu->pos()(0), 1e-10);
  const Eigen::MatrixXd after = ov_msckf::StateHelper::get_marginal_covariance(
      fixture.state, {fixture.state->_imu->p(), fixture.state->_imu->v()});
  EXPECT_NEAR(0.00008, after(3, 3), 1e-12);
  EXPECT_NEAR(0.00002, after(0, 3), 1e-12);
  EXPECT_TRUE(after.allFinite());
  EXPECT_TRUE(after.isApprox(after.transpose(), 1e-12));
  EXPECT_EQ(Eigen::Success, Eigen::LLT<Eigen::MatrixXd>(after).info());
}

TEST(UpdaterZeroVelocityIntegration, VelocityObservationNeverBypassesEitherStationaryGate) {
  const double cases[][3] = {
      {0.045, 0.0, 1.0}, // Moving images.
      {0.045, 1.0, 0.1}, // Inconsistent IMU.
      {0.2, 0.0, 0.1},   // Above the existing speed limit.
      {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.1}};
  for (const auto &values : cases) {
    ZuptFixture fixture(true, 0.5, values[0], values[1], values[2], 0.01);
    const Eigen::MatrixXd before = ov_msckf::StateHelper::get_full_covariance(fixture.state);
    EXPECT_FALSE(fixture.updater->try_update(fixture.state, 1.1));
    EXPECT_DOUBLE_EQ(1.0, fixture.state->_timestamp);
    EXPECT_TRUE(before.isApprox(ov_msckf::StateHelper::get_full_covariance(fixture.state), 1e-12));
  }
}

TEST(UpdaterZeroVelocityIntegration, DisabledSpeedGateRecoversExcessSpeed) {
  // 0.2 m/s stale estimate, still images and a consistent IMU: the zero-velocity
  // observation must be applied so it can remove the speed instead of being
  // vetoed by the very estimate it is meant to correct.
  ZuptFixture fixture(true, 0.5, 0.2, 0.0, 0.1, 0.02, false);

  ASSERT_TRUE(fixture.updater->try_update(fixture.state, 1.1));
  EXPECT_DOUBLE_EQ(fixture.state->_timestamp, 1.1);
  EXPECT_LT(fixture.state->_imu->vel().norm(), 0.2);
}

TEST(UpdaterZeroVelocityIntegration, DisabledSpeedGateStillRejectsMotionEvidence) {
  {
    ZuptFixture moving_images(true, 0.5, 0.2, 0.0, 1.0, 0.02, false);
    EXPECT_FALSE(moving_images.updater->try_update(moving_images.state, 1.1));
    EXPECT_DOUBLE_EQ(1.0, moving_images.state->_timestamp);
  }
  {
    ZuptFixture noisy_imu(true, 0.5, 0.2, 1.0, 0.1, 0.02, false);
    EXPECT_FALSE(noisy_imu.updater->try_update(noisy_imu.state, 1.1));
    EXPECT_DOUBLE_EQ(1.0, noisy_imu.state->_timestamp);
  }
}

TEST(UpdaterZeroVelocityIntegration, DisabledSpeedGateRequiresVelocityObservation) {
  EXPECT_THROW(ZuptFixture(true, 0.5, 0.2, 0.0, 0.1, 0.0, false), std::invalid_argument);
}

TEST(UpdaterZeroVelocityIntegration, VelocityObservationAtZeroRemainsFinite) {
  ZuptFixture fixture(true, 0.5, 0.0, 0.0, 0.1, 0.01);
  ASSERT_TRUE(fixture.updater->try_update(fixture.state, 1.1));
  EXPECT_TRUE(fixture.state->_imu->vel().allFinite());
  EXPECT_DOUBLE_EQ(0.0, fixture.state->_imu->vel().norm());
  EXPECT_TRUE(ov_msckf::StateHelper::get_full_covariance(fixture.state).allFinite());
}

TEST(UpdaterZeroVelocityIntegration, VelocityObservationRequiresBothGateAndFinitePositiveVariance) {
  EXPECT_THROW(ZuptFixture(false, 0.5, 0.045, 0.0, 0.1, 0.01), std::invalid_argument);
  const double invalid_sigma[] = {-0.01, std::numeric_limits<double>::quiet_NaN(),
                                  std::numeric_limits<double>::infinity(), 1e308, 1e-300};
  for (double sigma : invalid_sigma) {
    EXPECT_THROW(ZuptFixture(true, 0.5, 0.045, 0.0, 0.1, sigma), std::invalid_argument);
  }
}

// These exercise the real predictor and updater together, rather than merely
// testing the stationary-decision helper or duplicating its algebra.
TEST(UpdaterZeroVelocityIntegration, FullPredictionRejectsWithoutStateOrCovarianceMutation) {
  for (const auto &motion : std::vector<std::pair<double, double>>{{0.0, 1.0}, {1.0, 0.1}}) {
    ZuptFixture fixture(true, 0.5, 0.2, motion.first, motion.second, 0.02, false, true);
    const auto before_value = fixture.state->_imu->value().eval();
    const auto before_fej = fixture.state->_imu->fej().eval();
    const auto before_cov = ov_msckf::StateHelper::get_full_covariance(fixture.state);
    EXPECT_FALSE(fixture.updater->try_update(fixture.state, 1.1));
    EXPECT_DOUBLE_EQ(1.0, fixture.state->_timestamp);
    EXPECT_TRUE(before_value.isApprox(fixture.state->_imu->value(), 1e-14));
    EXPECT_TRUE(before_fej.isApprox(fixture.state->_imu->fej(), 1e-14));
    EXPECT_TRUE(before_cov.isApprox(ov_msckf::StateHelper::get_full_covariance(fixture.state), 1e-14));
    EXPECT_TRUE(fixture.state->_clones_IMU.empty());
  }
}

TEST(UpdaterZeroVelocityIntegration, FullPredictionCreatesBiasCouplingWithoutCloneAndPreservesPsd) {
  ZuptFixture fixture(true, 0.5, 0.0, 0.02, 0.1, 0.02, false, true);
  const auto before = ov_msckf::StateHelper::get_marginal_covariance(
      fixture.state, {fixture.state->_imu->v(), fixture.state->_imu->ba()});
  EXPECT_NEAR(0.0, (before.topRightCorner<3, 3>().norm()), 1e-15);
  ASSERT_TRUE(fixture.updater->try_update(fixture.state, 1.1));
  EXPECT_DOUBLE_EQ(1.1, fixture.state->_timestamp);
  EXPECT_TRUE(fixture.state->_clones_IMU.empty());
  const auto after = ov_msckf::StateHelper::get_full_covariance(fixture.state);
  ASSERT_TRUE(after.allFinite());
  EXPECT_TRUE(after.isApprox(after.transpose(), 1e-12));
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigenvalues(after);
  ASSERT_EQ(Eigen::Success, eigenvalues.info());
  EXPECT_GE(eigenvalues.eigenvalues().minCoeff(), -1e-12);
  const auto coupled = ov_msckf::StateHelper::get_marginal_covariance(
      fixture.state, {fixture.state->_imu->v(), fixture.state->_imu->ba()});
  EXPECT_LT(coupled(2, 5), 0.0); // dv/dba = -dt at identity orientation.
  EXPECT_GT(fixture.state->_imu->bias_a()(2), 0.0);
  EXPECT_LT(std::abs(fixture.state->_imu->vel()(2)), 0.02 * 0.1);
}

TEST(UpdaterZeroVelocityIntegration, FullPredictionStationaryThenMotionIntegratesOnlyLastInterval) {
  ZuptFixture fixture(true, 0.5, 0.0, 0.0, 0.1, 0.02, false, true);
  ASSERT_TRUE(fixture.updater->try_update(fixture.state, 1.1));
  auto feed = [&](double timestamp, double az) {
    ImuData sample;
    sample.timestamp = timestamp;
    sample.wm.setZero();
    sample.am << 0.0, 0.0, az;
    fixture.updater->feed_imu(sample);
    fixture.propagator->feed_imu(sample);
  };
  auto features = [&](double timestamp, double displacement) {
    for (std::size_t i = 0; i < 25; ++i) {
      const float u = static_cast<float>(i * 4 + displacement);
      const float v = static_cast<float>(i * 2);
      fixture.database->update_feature(i, timestamp, 0, u, v, u, v);
      fixture.database->get_feature(i)->to_delete = false;
    }
  };
  for (int frame = 2; frame <= 5; ++frame) {
    for (int sample = 1; sample <= 10; ++sample)
      feed(1.0 + 0.1 * (frame - 1) + 0.01 * sample, 9.81);
    features(1.0 + 0.1 * frame, 0.1);
    ASSERT_TRUE(fixture.updater->try_update(fixture.state, 1.0 + 0.1 * frame));
    EXPECT_TRUE(fixture.state->_clones_IMU.empty());
  }
  ASSERT_DOUBLE_EQ(1.5, fixture.state->_timestamp);
  const auto position_before = fixture.state->_imu->pos().eval();
  const auto velocity_before = fixture.state->_imu->vel().eval();
  const auto covariance_before = ov_msckf::StateHelper::get_full_covariance(fixture.state);
  // A near-step avoids duplicate IMU stamps. Its 1 us ramp contributes <1 um/s.
  feed(1.500001, 9.81 + 0.4);
  for (int sample = 1; sample <= 10; ++sample)
    feed(1.5 + 0.01 * sample, 9.81 + 0.4);
  features(1.6, 2.0); // Real image motion must reject ZUPT before propagation.
  ASSERT_FALSE(fixture.updater->try_update(fixture.state, 1.6));
  EXPECT_DOUBLE_EQ(1.5, fixture.state->_timestamp);
  EXPECT_TRUE(covariance_before.isApprox(ov_msckf::StateHelper::get_full_covariance(fixture.state), 1e-14));
  fixture.propagator->propagate_and_clone(fixture.state, 1.6);
  EXPECT_NEAR(velocity_before(2) + 0.4 * 0.1, fixture.state->_imu->vel()(2), 1e-6);
  EXPECT_NEAR(position_before(2) + velocity_before(2) * 0.1 + 0.5 * 0.4 * 0.1 * 0.1,
              fixture.state->_imu->pos()(2), 1e-6);
  EXPECT_EQ(1u, fixture.state->_clones_IMU.size());
  EXPECT_EQ(1u, fixture.state->_clones_IMU.count(1.6));
}

TEST(UpdaterZeroVelocityIntegration, FullPredictionDuplicateTimestampCannotIntegrateTwice) {
  ZuptFixture fixture(true, 0.5, 0.0, 0.02, 0.1, 0.02, false, true);
  ASSERT_TRUE(fixture.updater->try_update(fixture.state, 1.1));
  const auto value = fixture.state->_imu->value().eval();
  const auto covariance = ov_msckf::StateHelper::get_full_covariance(fixture.state);
  EXPECT_FALSE(fixture.updater->try_update(fixture.state, 1.1));
  EXPECT_TRUE(value.isApprox(fixture.state->_imu->value(), 1e-14));
  EXPECT_TRUE(covariance.isApprox(ov_msckf::StateHelper::get_full_covariance(fixture.state), 1e-14));
  EXPECT_DOUBLE_EQ(1.1, fixture.state->_timestamp);
}

TEST(UpdaterZeroVelocityIntegration, FullPredictionFastCacheUsesImuTimeAndRefreshesCorrectedPosterior) {
  ZuptFixture fixture(true, 0.5, 0.0, 0.0, 0.1, 0.02, false, true);
  Eigen::Matrix<double, 1, 1> offset;
  offset << 0.02;
  fixture.state->_calib_dt_CAMtoIMU->set_value(offset);
  auto feed = [&](double timestamp, double acceleration) {
    ImuData sample;
    sample.timestamp = timestamp;
    sample.wm.setZero();
    sample.am << 0.0, 0.0, 9.81 + acceleration;
    fixture.updater->feed_imu(sample);
    fixture.propagator->feed_imu(sample);
  };
  feed(1.11, 0.0);
  feed(1.12, 0.0);
  ASSERT_TRUE(fixture.updater->try_update(fixture.state, 1.1));
  feed(1.120001, 0.2);
  for (int i = 1; i <= 10; ++i) feed(1.12 + 0.01 * i, 0.2);
  Eigen::Matrix<double, 13, 1> fast;
  Eigen::Matrix<double, 12, 12> covariance;
  ASSERT_TRUE(fixture.propagator->fast_state_propagate(fixture.state, 1.15, fast, covariance));
  EXPECT_NEAR(0.2 * 0.03, fast(9), 1e-6);
  ASSERT_TRUE(fixture.propagator->fast_state_propagate(fixture.state, 1.20, fast, covariance));
  EXPECT_NEAR(0.2 * 0.08, fast(9), 1e-6);
  EXPECT_DOUBLE_EQ(1.1, fixture.state->_timestamp);
  EXPECT_NEAR(0.0, fixture.state->_imu->vel().norm(), 1e-12);
  // Match VioManager's invalidation after every posterior correction. A later
  // fast output must restart from that posterior, not the old cached prior.
  auto corrected = fixture.state->_imu->value().eval();
  corrected(9) = -0.1;
  fixture.state->_imu->set_value(corrected);
  fixture.propagator->invalidate_cache();
  ASSERT_TRUE(fixture.propagator->fast_state_propagate(fixture.state, 1.20, fast, covariance));
  EXPECT_NEAR(-0.1 + 0.2 * 0.08, fast(9), 1e-6);
  EXPECT_TRUE(fixture.state->_clones_IMU.empty());
}

TEST(UpdaterZeroVelocityIntegration, FullPredictionRequiresBothGatesAndVelocityObservation) {
  EXPECT_THROW(ZuptFixture(false, 0.5, 0.0, 0.0, 0.1, 0.02, true, true), std::invalid_argument);
  EXPECT_THROW(ZuptFixture(true, 0.5, 0.0, 0.0, 0.1, 0.0, true, true), std::invalid_argument);
}

TEST(UpdaterZeroVelocityIntegration, StationaryOrientationLearnsGyroBiasAndRetainsOneAnchor) {
  for (bool fej : {false, true}) {
   for (double prior_sigma : {0.001, 0.02}) {
    const int frames = prior_sigma < 0.01 ? 80 : 30;
    ZuptFixture fixture(true, 0.5, 0.0, 0.0, 0.1, 0.02, false, true, true, 0.005, 0.01);
    fixture.state->_options.do_fej = fej;
    // Check both the overly confident default prior (allow 8s recovery) and
    // an explicit uncertain-bias prior (3s). Do not loosen production R/gates.
    ov_msckf::StateHelper::set_initial_covariance(
        fixture.state, prior_sigma * prior_sigma * Eigen::Matrix3d::Identity(),
        {fixture.state->_imu->bg()});
    for (int frame = 1; frame <= frames; ++frame) {
      const double timestamp = 1.0 + 0.1 * frame;
      if (frame > 1) {
        for (int i = 1; i <= 10; ++i) {
          ImuData sample;
          sample.timestamp = 1.0 + 0.1 * (frame - 1) + 0.01 * i;
          sample.wm << 0.0, 0.0, 0.01; // Stationary physical IMU with positive gyro bias.
          sample.am << 0.0, 0.0, 9.81;
          fixture.updater->feed_imu(sample);
          fixture.propagator->feed_imu(sample);
        }
        for (std::size_t i = 0; i < 25; ++i) {
          const float u = static_cast<float>(i * 4) + 0.1F;
          const float v = static_cast<float>(i * 2);
          fixture.database->update_feature(i, timestamp, 0, u, v, u, v);
          fixture.database->get_feature(i)->to_delete = false;
        }
      }
      ASSERT_TRUE(fixture.updater->try_update(fixture.state, timestamp));
      ASSERT_EQ(1u, fixture.state->_clones_IMU.size());
      ASSERT_EQ(1u, fixture.state->_clones_IMU.count(1.0));
      const auto anchor = fixture.state->_clones_IMU.at(1.0);
      const double relative_angle = ov_core::log_so3(anchor->Rot() * fixture.state->_imu->Rot().transpose()).norm();
      // Zero-angular-update control would drift exactly gyro_bias * elapsed.
      EXPECT_LT(relative_angle, 0.01 * (timestamp - 1.0) + 1e-7);
      if (frame == frames) EXPECT_LT(relative_angle, 0.005);
    }
    EXPECT_GT(fixture.state->_imu->bias_g()(2), 0.008);
    EXPECT_NEAR(0.01, fixture.state->_imu->bias_g()(2), 0.002);
    const auto covariance = ov_msckf::StateHelper::get_full_covariance(fixture.state);
    EXPECT_TRUE(covariance.isApprox(covariance.transpose(), 1e-12));
    EXPECT_GE(Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(covariance).eigenvalues().minCoeff(), -1e-12);
    // Visual motion releases and marginalizes only the privately owned anchor.
    ImuData sample;
    const double release_time = 1.0 + 0.1 * (frames + 1);
    sample.timestamp = release_time;
    sample.wm << 0.0, 0.0, 0.01;
    sample.am << 0.0, 0.0, 9.81;
    fixture.updater->feed_imu(sample);
    fixture.propagator->feed_imu(sample);
    for (std::size_t i = 0; i < 25; ++i) {
      const float u = static_cast<float>(i * 4) + 2.0F;
      const float v = static_cast<float>(i * 2);
      fixture.database->update_feature(i, release_time, 0, u, v, u, v);
    }
    const auto before = fixture.state->_imu->value().eval();
    const auto marginal = ov_msckf::StateHelper::get_marginal_covariance(fixture.state, {fixture.state->_imu});
    ASSERT_FALSE(fixture.updater->try_update(fixture.state, release_time));
    EXPECT_TRUE(fixture.state->_clones_IMU.empty());
    EXPECT_DOUBLE_EQ(1.0 + 0.1 * frames, fixture.state->_timestamp);
    EXPECT_TRUE(before.isApprox(fixture.state->_imu->value(), 1e-14));
    EXPECT_TRUE(marginal.isApprox(ov_msckf::StateHelper::get_marginal_covariance(fixture.state, {fixture.state->_imu}), 1e-12));
   }
  }
}

TEST(UpdaterZeroVelocityIntegration, StationaryOrientationDoesNotDeleteBorrowedGeometryClone) {
  ZuptFixture fixture(true, 0.5, 0.0, 0.0, 0.1, 0.02, false, true, true);
  ov_msckf::StateHelper::augment_clone(fixture.state, Eigen::Vector3d::Zero());
  const auto original = fixture.state->_clones_IMU.at(1.0);
  ASSERT_TRUE(fixture.updater->try_update(fixture.state, 1.1));
  ASSERT_EQ(1u, fixture.state->_clones_IMU.size());
  ImuData sample;
  sample.timestamp = 1.2;
  sample.wm.setZero();
  sample.am << 0.0, 0.0, 9.81;
  fixture.updater->feed_imu(sample);
  fixture.propagator->feed_imu(sample);
  for (std::size_t i = 0; i < 25; ++i) {
    const float u = static_cast<float>(i * 4) + 2.0F;
    const float v = static_cast<float>(i * 2);
    fixture.database->update_feature(i, 1.2, 0, u, v, u, v);
  }
  ASSERT_FALSE(fixture.updater->try_update(fixture.state, 1.2));
  ASSERT_EQ(1u, fixture.state->_clones_IMU.size());
  EXPECT_EQ(original, fixture.state->_clones_IMU.at(1.0));
}

TEST(UpdaterZeroVelocityIntegration, StationaryOrientationReleasesForCumulativeSlowImageMotion) {
  for (bool orientation : {false, true}) {
    ZuptFixture fixture(true, 0.5, 0.0, 0.0, 0.1, 0.02, false, true, orientation);
    ASSERT_TRUE(fixture.updater->try_update(fixture.state, 1.1));
    for (int frame = 2; frame <= 11; ++frame) {
      const double timestamp = 1.0 + 0.1 * frame;
      for (int i = 1; i <= 10; ++i) {
        ImuData sample;
        sample.timestamp = 1.0 + 0.1 * (frame - 1) + 0.01 * i;
        sample.wm.setZero();
        sample.am << 0.0, 0.0, 9.81;
        fixture.updater->feed_imu(sample);
        fixture.propagator->feed_imu(sample);
      }
      // Every adjacent frame moves only .15 px (<.5), but relative to the
      // anchor the final frame moves 1.6 px (>3*.5): do not lock slow motion.
      for (std::size_t i = 0; i < 25; ++i) {
        const float u = static_cast<float>(i * 4 + 0.1 + 0.15 * (frame - 1));
        const float v = static_cast<float>(i * 2);
        fixture.database->update_feature(i, timestamp, 0, u, v, u, v);
        fixture.database->get_feature(i)->to_delete = false;
      }
      if (orientation && frame == 11) {
        EXPECT_FALSE(fixture.updater->try_update(fixture.state, timestamp));
        EXPECT_TRUE(fixture.state->_clones_IMU.empty());
        EXPECT_DOUBLE_EQ(2.0, fixture.state->_timestamp);
      } else {
        ASSERT_TRUE(fixture.updater->try_update(fixture.state, timestamp));
      }
    }
  }
}

TEST(UpdaterZeroVelocityIntegration, StationaryOrientationRequiresFullPredictionAndFiniteVariance) {
  EXPECT_THROW(ZuptFixture(true, 0.5, 0.0, 0.0, 0.1, 0.02, false, false, true), std::invalid_argument);
  EXPECT_THROW(ZuptFixture(true, 0.5, 0.0, 0.0, 0.1, 0.02, false, true, true, 0.0), std::invalid_argument);
  EXPECT_THROW(ZuptFixture(true, 0.5, 0.0, 0.0, 0.1, 0.02, false, true, true,
                         std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
  EXPECT_THROW(ZuptFixture(true, 0.5, 0.0, 0.0, 0.1, 0.02, false, true, true, 1e308), std::invalid_argument);
  EXPECT_THROW(ZuptFixture(true, 0.5, 0.0, 0.0, 0.1, 0.02, false, true, true, 1e-300), std::invalid_argument);
}

TEST(VioManagerZuptIntegration, FirstUpdateHasPreInitializationImuHistory) {
  auto options = manager_options();
  TestVioManager manager(options);

  // Startup IMU samples arrive before the inertial initializer accepts its
  // static window. The first ZUPT then consumes that same window.
  for (int index = 0; index <= 20; ++index) {
    ImuData sample;
    sample.timestamp = 0.90 + 0.01 * index;
    sample.wm.setZero();
    sample.am << 0.0, 0.0, 9.81;
    manager.feed_measurement_imu(sample);
  }

  for (std::size_t feature = 0; feature < 25; ++feature) {
    const float u = static_cast<float>(feature * 4);
    const float v = static_cast<float>(feature * 2);
    manager.trackFEATS->get_feature_database()->update_feature(
        feature, 1.0, 0, u, v, u, v);
    manager.trackFEATS->get_feature_database()->update_feature(
        feature, 1.1, 0, u + 0.1F, v, u + 0.1F, v);
    manager.trackFEATS->get_feature_database()->get_feature(feature)->to_delete = false;
  }

  manager.finish_static_initialization(1.0);

  ASSERT_NE(manager.updaterZUPT, nullptr);
  EXPECT_TRUE(manager.updaterZUPT->try_update(manager.state, 1.1));
  EXPECT_DOUBLE_EQ(manager.state->_timestamp, 1.1);
}

}  // namespace
