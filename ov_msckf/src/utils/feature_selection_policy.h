#ifndef OV_MSCKF_FEATURE_SELECTION_POLICY_H
#define OV_MSCKF_FEATURE_SELECTION_POLICY_H

#include <cstddef>

namespace ov_msckf {

// Only controls selection of still-visible tracks containing the oldest clone.
// Lost tracks have their own unconditional selection path in VioManager. When
// enabled, retain the oldest-track history until its pose must be marginalized;
// do not change measurement cleanup or allow consumed observations to be reused.
inline bool select_oldest_track_candidates(std::size_t clone_count, int max_clones,
                                           bool delay_until_marginalization = false) {
  const bool marginalizing_oldest = static_cast<int>(clone_count) > max_clones;
  return marginalizing_oldest || (!delay_until_marginalization && clone_count > 5);
}

} // namespace ov_msckf

#endif // OV_MSCKF_FEATURE_SELECTION_POLICY_H
