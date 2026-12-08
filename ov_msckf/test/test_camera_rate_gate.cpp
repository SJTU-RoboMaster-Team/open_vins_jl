#include "utils/camera_rate_gate.h"
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <map>

namespace {

constexpr double period = 0.05;
constexpr double epoch = 1792821807.0;

TEST(CameraRateGate, KeepsNominalTwentyHzWithMeasuredIntervalJitter) {
  ov_msckf::CameraRateGate gate;
  // 49.865--50.154 ms, with no sustained rate error over each three samples.
  const double intervals[] = {0.049865, 0.050154, 0.049981};
  double elapsed = 0.0;
  ASSERT_TRUE(gate.accept(epoch, period));
  for (int i = 0; i < 12000; ++i) {
    elapsed += intervals[i % 3];
    ASSERT_TRUE(gate.accept(epoch + elapsed, period)) << "frame " << i;
  }
}

TEST(CameraRateGate, KeepsExactTwentyHzAtEpochTimestamps) {
  ov_msckf::CameraRateGate gate;
  for (int i = 0; i <= 12000; ++i)
    ASSERT_TRUE(gate.accept(epoch + i * period, period)) << "frame " << i;
}

TEST(CameraRateGate, UniformThirtyHzProducesTwentyNotFifteen) {
  ov_msckf::CameraRateGate gate;
  int accepted = 0;
  for (int i = 0; i <= 18000; ++i)
    accepted += gate.accept(epoch + i / 30.0, period);
  EXPECT_EQ(12001, accepted); // Inclusive endpoints over 600 seconds.
}

TEST(CameraRateGate, SixtyHzRespectsEveryPrefixBudgetAndHasBoundedBurst) {
  ov_msckf::CameraRateGate gate;
  int accepted = 0;
  double last_accepted = -1.0;
  for (int i = 0; i <= 36000; ++i) {
    const double elapsed = i / 60.0;
    if (gate.accept(epoch + elapsed, period)) {
      if (last_accepted >= 0.0) {
        EXPECT_GE(elapsed - last_accepted, period - 0.000501);
      }
      last_accepted = elapsed;
      ++accepted;
    }
    EXPECT_LE(accepted, 1 + static_cast<int>(std::floor((elapsed + 0.000501) / period)));
  }
  EXPECT_EQ(12001, accepted);
}

TEST(CameraRateGate, SustainedSmallOverspeedEventuallyDropsToBudget) {
  ov_msckf::CameraRateGate gate;
  int accepted = 0;
  int rejected = 0;
  for (int i = 0; i <= 12000; ++i) {
    const double elapsed = i * 0.049865;
    if (gate.accept(epoch + elapsed, period))
      ++accepted;
    else
      ++rejected;
    EXPECT_LE(accepted, 1 + static_cast<int>(std::floor((elapsed + 0.000501) / period)));
  }
  EXPECT_GT(rejected, 20);
}

TEST(CameraRateGate, PauseDoesNotSaveCatchUpCredit) {
  ov_msckf::CameraRateGate gate;
  ASSERT_TRUE(gate.accept(epoch, period));
  ASSERT_TRUE(gate.accept(epoch + 10.0, period));
  for (int i = 1; i <= 49; ++i)
    EXPECT_FALSE(gate.accept(epoch + 10.0 + i * 0.001, period));
  EXPECT_TRUE(gate.accept(epoch + 10.05, period));
  EXPECT_FALSE(gate.accept(epoch + 10.051, period));
}

TEST(CameraRateGate, SubPeriodLatenessAllowsOnlyBoundedPhaseCorrection) {
  ov_msckf::CameraRateGate gate;
  ASSERT_TRUE(gate.accept(0.0, period));
  int accepted = 0;
  // Just under one whole period late, followed by a dense burst. At most the
  // late slot and the next slot may pass; there is no unbounded catch-up.
  for (int i = 0; i <= 1000; ++i)
    accepted += gate.accept(0.099 + i * 0.000001, period);
  EXPECT_EQ(2, accepted);
}

TEST(CameraRateGate, InvalidDuplicateAndBackwardStampsDoNotChangeState) {
  ov_msckf::CameraRateGate gate, reference;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  // Invalid initial samples must not initialize the phase either.
  EXPECT_FALSE(gate.accept(nan, period));
  EXPECT_FALSE(gate.accept(inf, period));
  for (int i = 0; i < 600; ++i) {
    const double timestamp = epoch + i / 60.0;
    ASSERT_EQ(reference.accept(timestamp, period), gate.accept(timestamp, period));
    EXPECT_FALSE(gate.accept(timestamp, period));
    EXPECT_FALSE(gate.accept(timestamp - 0.001, period));
    EXPECT_FALSE(gate.accept(timestamp - 100.0, period));
    EXPECT_FALSE(gate.accept(nan, period));
    EXPECT_FALSE(gate.accept(inf, period));
    EXPECT_FALSE(gate.accept(-inf, period));
  }
}

TEST(CameraRateGate, ToleranceScalesDownAtHigherConfiguredRates) {
  ov_msckf::CameraRateGate gate;
  const double fast_period = 0.005;
  ASSERT_TRUE(gate.accept(0.0, fast_period));
  EXPECT_FALSE(gate.accept(0.0049, fast_period)); // 100 us early > 1%.
  EXPECT_TRUE(gate.accept(0.00496, fast_period));
  EXPECT_FALSE(gate.accept(0.0098, fast_period));
  EXPECT_TRUE(gate.accept(0.01, fast_period));
}

TEST(CameraRateGate, PerCameraAndStereoPairBudgetsAreIndependent) {
  std::map<int, ov_msckf::CameraRateGate> gates;
  for (int i = 0; i <= 600; ++i) {
    EXPECT_TRUE(gates[0].accept(epoch + i * period, period));
    EXPECT_TRUE(gates[2].accept(epoch + i * period + 0.005, period));
    EXPECT_FALSE(gates[0].accept(epoch + i * period + 0.001, period));
  }
}

TEST(CameraRateGate, InvalidPeriodDoesNotConsumeTimestamp) {
  ov_msckf::CameraRateGate gate;
  EXPECT_FALSE(gate.accept(0.0, 0.0));
  EXPECT_FALSE(gate.accept(0.0, -period));
  EXPECT_FALSE(gate.accept(0.0, std::numeric_limits<double>::infinity()));
  EXPECT_TRUE(gate.accept(0.0, period));
  EXPECT_FALSE(gate.accept(period, 0.0));
  EXPECT_TRUE(gate.accept(period, period));
}

} // namespace
