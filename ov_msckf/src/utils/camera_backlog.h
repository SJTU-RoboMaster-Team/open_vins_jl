// Transport backlog policy; no ROS/OpenCV dependencies. Queue must be sorted.
#ifndef OV_MSCKF_CAMERA_BACKLOG_H
#define OV_MSCKF_CAMERA_BACKLOG_H
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace ov_msckf {
// Select one unread observation of this stream (or pair) under the queue lock.
// A callback can reach this lock after a newer callback even when source stamps
// are ordered. Keep the newer candidate and never resurrect the delayed one.
template <class Queue, class Frame>
bool enqueue_latest_camera(Queue &queue, Frame incoming, std::size_t &removed) {
  removed = 0;
  for (const auto &pending : queue) {
    if (pending.sensor_ids == incoming.sensor_ids && pending.timestamp > incoming.timestamp)
      return false;
  }
  for (auto it = queue.begin(); it != queue.end();) {
    if (it->sensor_ids == incoming.sensor_ids && it->timestamp <= incoming.timestamp) {
      removed += it->sensor_ids.size();
      it = queue.erase(it);
    } else {
      ++it;
    }
  }
  const auto where = std::upper_bound(queue.begin(), queue.end(), incoming);
  queue.insert(where, std::move(incoming));
  return true;
}

// Discard synchronized time groups together, never a single camera from a group.
// A cutoff is retained so late-arriving members cannot resurrect a dropped group.
template <class Queue>
std::size_t trim_camera_backlog(Queue &queue, std::size_t max_messages,
                                double max_span, double sync_tolerance,
                                double &dropped_through,
                                double reference_time = 0.0, double max_age = 0.0) {
  std::size_t dropped = 0;
  while (!queue.empty() &&
         ((max_messages > 0 && queue.size() > max_messages) ||
          (max_span > 0 && queue.back().timestamp - queue.front().timestamp > max_span + 1e-6) ||
          (max_age > 0 && std::isfinite(reference_time) && reference_time > 0 &&
           reference_time - (queue.front().timestamp + std::max(0.0, sync_tolerance)) > max_age))) {
    const double group_end = queue.front().timestamp + std::max(0.0, sync_tolerance);
    dropped_through = std::max(dropped_through, group_end);
    do {
      queue.pop_front();
      ++dropped;
    } while (!queue.empty() && queue.front().timestamp <= group_end);
  }
  return dropped;
}
} // namespace ov_msckf
#endif
