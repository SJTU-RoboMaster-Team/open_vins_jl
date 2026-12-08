#include "utils/feature_selection_policy.h"
#include "feat/FeatureDatabase.h"
#include "feat/Feature.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <memory>

namespace {
using ov_msckf::select_oldest_track_candidates;

TEST(FeatureSelectionPolicy, DefaultExactlyPreservesLegacyWindowBoundaries) {
  for (int maximum : {5, 11, 21}) {
    for (std::size_t count = 0; count <= 25; ++count) {
      const bool legacy = static_cast<int>(count) > maximum || count > 5;
      EXPECT_EQ(legacy, select_oldest_track_candidates(count, maximum));
      EXPECT_EQ(legacy, select_oldest_track_candidates(count, maximum, false));
    }
  }
}

TEST(FeatureSelectionPolicy, OptInWaitsForActualMarginalizationNotJustFullWindow) {
  for (int maximum : {11, 21}) {
    EXPECT_FALSE(select_oldest_track_candidates(5, maximum, true));
    EXPECT_FALSE(select_oldest_track_candidates(6, maximum, true));
    EXPECT_FALSE(select_oldest_track_candidates(maximum - 1, maximum, true));
    EXPECT_FALSE(select_oldest_track_candidates(maximum, maximum, true));
    EXPECT_TRUE(select_oldest_track_candidates(maximum + 1, maximum, true));
    EXPECT_TRUE(select_oldest_track_candidates(maximum + 2, maximum, true));
  }
}

TEST(FeatureSelectionPolicy, FiveCloneLimitRetainsExistingEarliestUpdate) {
  for (std::size_t count = 0; count <= 10; ++count)
    EXPECT_EQ(select_oldest_track_candidates(count, 5, false),
              select_oldest_track_candidates(count, 5, true));
}

void observation(const std::shared_ptr<ov_core::FeatureDatabase> &database,
                 std::size_t id, int frame) {
  const float x = static_cast<float>(frame);
  database->update_feature(id, static_cast<double>(frame), 0, x, 10.0F, x * .001F, .01F);
}

bool contains(const std::vector<std::shared_ptr<ov_core::Feature>> &features,
              const std::shared_ptr<ov_core::Feature> &feature) {
  return std::find(features.begin(), features.end(), feature) != features.end();
}

TEST(FeatureSelectionPolicy, DelayingOldestKeepsLiveHistoryButLostTracksRemainSelectable) {
  auto database = std::make_shared<ov_core::FeatureDatabase>();
  for (int frame = 1; frame <= 6; ++frame) {
    observation(database, 1, frame); // Still visible at the current image.
    if (frame <= 4)
      observation(database, 2, frame); // Lost before the current image.
  }
  auto live = database->get_feature(1);
  auto lost = database->get_feature(2);
  ASSERT_FALSE(select_oldest_track_candidates(6, 21, true));
  const auto lost_candidates = database->features_not_containing_newer(6.0, false, true);
  EXPECT_TRUE(contains(lost_candidates, lost));
  EXPECT_FALSE(contains(lost_candidates, live));
  EXPECT_EQ(6u, live->timestamps.at(0).size());

  // The real cleanup path may consume a lost track while the still-visible
  // track retains its earlier clone-backed observations.
  lost->to_delete = true;
  database->cleanup();
  EXPECT_EQ(nullptr, database->get_feature(2));
  ASSERT_EQ(live, database->get_feature(1));
  EXPECT_EQ(6u, live->timestamps.at(0).size());

  for (int frame = 7; frame <= 22; ++frame)
    observation(database, 1, frame);
  ASSERT_TRUE(select_oldest_track_candidates(22, 21, true));
  const auto oldest = database->features_containing(1.0, false, true);
  EXPECT_TRUE(contains(oldest, live));
  EXPECT_EQ(22u, live->timestamps.at(0).size());
}

TEST(FeatureSelectionPolicy, ConsumedTracksStayExcludedAndMarginalizedMeasurementsArePruned) {
  auto database = std::make_shared<ov_core::FeatureDatabase>();
  for (int frame = 1; frame <= 22; ++frame) {
    observation(database, 1, frame);
    observation(database, 2, frame);
  }
  auto consumed = database->get_feature(1);
  consumed->to_delete = true;
  const auto candidates = database->features_containing(1.0, false, true);
  EXPECT_FALSE(contains(candidates, consumed));
  database->cleanup();
  EXPECT_EQ(nullptr, database->get_feature(1));
  database->cleanup_measurements(1.0);
  auto retained = database->get_feature(2);
  ASSERT_NE(nullptr, retained);
  EXPECT_EQ(21u, retained->timestamps.at(0).size());
  EXPECT_EQ(2.0, retained->timestamps.at(0).front());
  EXPECT_TRUE(database->features_containing(1.0, false, true).empty());
}

} // namespace
