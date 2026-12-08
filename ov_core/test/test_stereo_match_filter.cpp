#include "track/StereoMatchFilter.h"
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace ov_core;
static int checks = 0;
#define CHECK(x) do { ++checks; if (!(x)) throw std::runtime_error("failed: " #x); } while (0)

template <class F> bool throws(F f) { try { f(); } catch (const std::invalid_argument &) { return true; } return false; }
int main() {
  StereoMatchFilterOptions o;
  const StereoPixel l{200,100}, r{180,100}, good_back{200.1,100.1};
  auto run = [&](StereoPixel a, StereoPixel b, StereoPixel back, bool f=true, bool rev=true) {
    return evaluate_stereo_match(o,a,b,back,f,rev,640,400,640,400);
  };
  const double nan=std::numeric_limits<double>::quiet_NaN(), inf=std::numeric_limits<double>::infinity();
  CHECK(!o.checks_enabled()); o.validate();
  CHECK(run({nan,nan},{-1,800},{nan,nan},false,false)==StereoMatchRejection::Accept);
  o.seed_forward_backward=true; o.validate();
  CHECK(run(l,r,good_back)==StereoMatchRejection::Accept);
  CHECK(run(l,r,{201,100})==StereoMatchRejection::Accept); // Inclusive FB boundary.
  CHECK(run(l,r,{201.0001,100})==StereoMatchRejection::ForwardBackward);
  CHECK(run(l,r,good_back,false,true)==StereoMatchRejection::ForwardTrack);
  CHECK(run(l,r,good_back,true,false)==StereoMatchRejection::BackwardTrack);
  CHECK(run(l,r,{nan,100})==StereoMatchRejection::BackwardTrack);
  CHECK(run({nan,100},r,good_back)==StereoMatchRejection::InvalidPoint);
  CHECK(run(l,{180,inf},good_back)==StereoMatchRejection::InvalidPoint);
  CHECK(run({-.1,100},r,good_back)==StereoMatchRejection::InvalidPoint);
  CHECK(run({640,100},r,good_back)==StereoMatchRejection::InvalidPoint);
  CHECK(run(l,{180,400},good_back)==StereoMatchRejection::InvalidPoint);
  CHECK(stereo_pixel_in_bounds({639.999,399.999},640,400));
  CHECK(!stereo_pixel_in_bounds({0,0},0,400));
  o.rectified_epipolar=true;
  CHECK(throws([&]{o.validate();})); // Declaring two inputs "stereo" is not a rectification contract.
  o.rectified_input=true; o.validate();
  CHECK(run(l,{180,101.5},good_back)==StereoMatchRejection::Accept);
  CHECK(run(l,{180,101.5001},good_back)==StereoMatchRejection::Epipolar);
  o.rectified_disparity=true; o.validate();
  CHECK(run(l,r,good_back)==StereoMatchRejection::Accept);
  CHECK(run(l,{201,100},good_back)==StereoMatchRejection::Disparity);
  CHECK(run(l,{200,100},good_back)==StereoMatchRejection::Disparity);
  CHECK(run(l,{199.75,100},good_back)==StereoMatchRejection::Disparity); // Exclude minimum.
  CHECK(run(l,{199.749,100},good_back)==StereoMatchRejection::Accept);
  o.rectified_max_disparity_px=30; o.validate();
  CHECK(run(l,{170,100},good_back)==StereoMatchRejection::Accept);
  CHECK(run(l,{169.999,100},good_back)==StereoMatchRejection::Disparity);
  o.rectified_disparity_sign=-1; o.validate();
  CHECK(run(l,{220,100},good_back)==StereoMatchRejection::Accept);
  CHECK(run(l,{180,100},good_back)==StereoMatchRejection::Disparity);
  o.seed_forward_backward=false; o.validate();
  CHECK(run(l,{220,100},{nan,nan},true,false)==StereoMatchRejection::Accept); // Independent geometry flag.
  o.rectified_epipolar=false; o.rectified_disparity=false; o.revalidate_existing=true;
  CHECK(throws([&]{o.validate();}));
  o.revalidate_existing=false; o.seed_forward_backward=true; o.forward_backward_max_error_px=0;
  CHECK(throws([&]{o.validate();}));
  o.forward_backward_max_error_px=inf; CHECK(throws([&]{o.validate();}));
  o.forward_backward_max_error_px=1; o.rectified_epipolar=true; o.rectified_max_vertical_error_px=nan;
  CHECK(throws([&]{o.validate();}));
  o.rectified_max_vertical_error_px=1.5; o.rectified_disparity=true; o.rectified_max_disparity_px=nan;
  CHECK(throws([&]{o.validate();}));
  o.rectified_max_disparity_px=inf; o.rectified_disparity_sign=0;
  CHECK(throws([&]{o.validate();}));
  o.rectified_disparity_sign=1; o.rectified_left_camera=o.rectified_right_camera;
  CHECK(throws([&]{o.validate();}));
  CHECK(!stereo_pixel_within({nan,0},{0,0},1));
  CHECK(!stereo_pixel_within({0,0},{0,0},nan));
  std::cout << "PASS " << checks << " stereo-match boundary and disabled-contract checks\n";
}
