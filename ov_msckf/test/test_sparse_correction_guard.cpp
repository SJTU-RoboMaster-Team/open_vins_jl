#include <gtest/gtest.h>
#include "state/State.h"
#include "state/StateHelper.h"
#include "update/UpdaterOptions.h"
using namespace ov_msckf;
TEST(SparseCorrectionGuard, DefaultsDisabled) {EXPECT_FALSE(UpdaterOptions().sparse_correction_guard);}
TEST(SparseCorrectionGuard, RejectLeavesStateAndCovarianceUnchanged) {
 StateOptions options; auto s=std::make_shared<State>(options);
 auto value=s->_imu->value(); auto cov=StateHelper::get_full_covariance(s);
 Eigen::MatrixXd H=Eigen::MatrixXd::Identity(3,3),R=1e-6*H;
 Eigen::Vector3d residual(10,0,0); double step=0;
 EXPECT_FALSE(StateHelper::EKFUpdate(s,{s->_imu->p()},H,residual,R,.05,&step));
 EXPECT_GT(step,.05); EXPECT_TRUE(s->_imu->value().isApprox(value,0));
 EXPECT_TRUE(StateHelper::get_full_covariance(s).isApprox(cov,0));
}
TEST(SparseCorrectionGuard, BoundaryAndDefaultAccept) {
 StateOptions options; auto s=std::make_shared<State>(options);
 Eigen::MatrixXd H=Eigen::MatrixXd::Identity(3,3),R=1e-6*H;
 Eigen::Vector3d residual(.01,0,0); double step=0;
 auto c=StateHelper::get_marginal_covariance(s,{s->_imu->p()});
 double expected=(c*(c+R).inverse()*residual).norm();
 EXPECT_TRUE(StateHelper::EKFUpdate(s,{s->_imu->p()},H,residual,R,expected+1e-12,&step));
 EXPECT_NEAR(step,expected,1e-12);
 EXPECT_TRUE(StateHelper::EKFUpdate(s,{s->_imu->p()},H,100*residual,R));
}

TEST(SparseCorrectionGuard, FeatureCountBoundary) {
 UpdaterOptions o;
 EXPECT_TRUE(std::isinf(o.sparse_position_limit(1)));
 o.sparse_correction_guard=true;
 EXPECT_DOUBLE_EQ(o.sparse_position_limit(2),.05);
 EXPECT_TRUE(std::isinf(o.sparse_position_limit(3)));
}
