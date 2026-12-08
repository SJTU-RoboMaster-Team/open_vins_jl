// Deterministic image/LK integration fixture. Link against the isolated ov_core.
#include "track/TrackKLT.h"
#include "cam/CamRadtan.h"
#include <set>
#include <iostream>
#include <stdexcept>
using namespace ov_core;
#define REQUIRE(x) do { if (!(x)) throw std::runtime_error("failed: " #x); } while (0)
class Fixture : public TrackKLT {
public:
  using TrackKLT::TrackKLT;
  using TrackKLT::perform_detection_stereo;
  using TrackKLT::revalidate_current_stereo_pairs;
};
static std::vector<cv::Mat> pyramid(const cv::Mat &image) {
  std::vector<cv::Mat> result; cv::buildOpticalFlowPyramid(image,result,cv::Size(15,15),5); return result;
}
static cv::Mat shifted(const cv::Mat &image, double x, double y) {
  cv::Mat result; const cv::Matx23d transform(1,0,x,0,1,y);
  cv::warpAffine(image,result,transform,image.size(),cv::INTER_LINEAR,cv::BORDER_CONSTANT,cv::Scalar(40));return result;
}
int main() {
  auto c0=std::make_shared<CamRadtan>(640,400),c1=std::make_shared<CamRadtan>(640,400);
  Eigen::Matrix<double,8,1> k;k<<380,380,319.5,199.5,0,0,0,0;c0->set_value(k);c1->set_value(k);
  Fixture tracker({{0,c0},{1,c1}},200,0,true,TrackBase::NONE,20,5,5,8);
  StereoMatchFilterOptions options;options.seed_forward_backward=true;options.rectified_epipolar=true;
  options.rectified_disparity=true;options.revalidate_existing=true;options.rectified_input=true;
  tracker.set_stereo_match_filter(options);
  cv::Mat left(400,640,CV_8UC1,cv::Scalar(40));
  for (int gy=0;gy<5;++gy) for (int gx=0;gx<8;++gx) {
    const cv::Point p(35+gx*75+(gy%2)*7,35+gy*72);
    cv::rectangle(left,p,p+cv::Point(12,12),cv::Scalar(180+(gx*13+gy*7)%65),-1);
    cv::line(left,p+cv::Point(3,3),p+cv::Point(10,8),cv::Scalar(65),2);
  }
  cv::GaussianBlur(left,left,cv::Size(3,3),0.7); // Rounded synthetic corners yield stable FAST responses.
  auto right=shifted(left,-5,0);auto lp=pyramid(left),rp=pyramid(right);cv::Mat mask=cv::Mat::zeros(left.size(),CV_8UC1);
  std::vector<cv::KeyPoint> pl,pr;std::vector<std::size_t> il,ir;
  tracker.perform_detection_stereo(lp,rp,mask,mask,0,1,pl,pr,il,ir);
  REQUIRE(!pl.empty());REQUIRE(!pr.empty());
  std::size_t shared=0;
  for (std::size_t i=0;i<il.size();++i) for (std::size_t j=0;j<ir.size();++j) if(il[i]==ir[j]) {
    ++shared;REQUIRE(std::abs(pl[i].pt.y-pr[j].pt.y)<=options.rectified_max_vertical_error_px);
    REQUIRE(pl[i].pt.x-pr[j].pt.x>options.rectified_min_disparity_px);
  }
  REQUIRE(shared>0); // Intentionally no exact detector count assertion.
  // Feed controlled endpoints from real detected correspondences through the
  // current-pair path. A wrong vertical association still round-trips in the
  // deliberately shifted right image, so geometry must split the shared IDs.
  std::vector<cv::KeyPoint> a,b;std::vector<std::size_t> ai,bi;
  for (std::size_t i=0;i<il.size() && a.size()<10;++i) for(std::size_t j=0;j<ir.size();++j) if(il[i]==ir[j]) {
    a.push_back(pl[i]);b.push_back(pr[j]);ai.push_back(il[i]);bi.push_back(ir[j]);break;
  }
  std::vector<uchar> valid(a.size(),1);const auto original=bi;
  tracker.revalidate_current_stereo_pairs(lp,rp,a,b,ai,bi,valid,valid);
  REQUIRE(bi==original);
  auto wrong=shifted(left,-5,6);auto wrongp=pyramid(wrong);
  for(auto &p:b)p.pt.y+=6;
  tracker.revalidate_current_stereo_pairs(lp,wrongp,a,b,ai,bi,valid,valid);
  std::set<std::size_t> left_ids(ai.begin(),ai.end()),right_ids(bi.begin(),bi.end());
  REQUIRE(left_ids.size()==ai.size());REQUIRE(right_ids.size()==bi.size());
  for(std::size_t i=0;i<bi.size();++i) { REQUIRE(bi[i]!=original[i]);REQUIRE(left_ids.count(bi[i])==0); }
  std::cout<<"PASS deterministic 5px stereo seed geometry and 6px vertical shared-ID split; shared="<<shared<<" split="<<bi.size()<<'\n';
}
