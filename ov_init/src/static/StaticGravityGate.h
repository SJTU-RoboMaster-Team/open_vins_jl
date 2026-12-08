#ifndef OV_INIT_STATICGRAVITYGATE_H
#define OV_INIT_STATICGRAVITYGATE_H

#include <cmath>

namespace ov_init {

// Credibility check only: preserve the measured acceleration and gravity used
// by initialization. The upper norm bound is absolute, not gravity_mag + 0.20.
inline bool static_gravity_credible(double previous_norm, double recent_norm, double gravity_mag) {
  if (!std::isfinite(previous_norm) || !std::isfinite(recent_norm) ||
      !std::isfinite(gravity_mag) || gravity_mag <= 0.0)
    return false;
  const double lower = gravity_mag - 0.20;
  const double upper = 10.30;
  return previous_norm >= lower && previous_norm <= upper &&
         recent_norm >= lower && recent_norm <= upper &&
         std::abs(recent_norm - previous_norm) <= 0.08;
}

} // namespace ov_init

#endif // OV_INIT_STATICGRAVITYGATE_H
