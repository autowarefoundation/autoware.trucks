#include <fusion/lateral_fusion.hpp>
#include <opencv2/core.hpp>
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <stdexcept>

void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}

int main(int argc,char** argv){
    try{
        if(argc!=2)throw std::runtime_error("expected captured waypoint fixture");
        nlohmann::json j;std::ifstream(argv[1])>>j;
        cv::Mat h(3,3,CV_64F);
        for(int r=0;r<3;++r)for(int c=0;c<3;++c)h.at<double>(r,c)=j["homography"][r][c];
        visionpilot::models::AutoSteerOutput input;input.valid=true;
        for(int i=0;i<64;++i){input.xp[i]=j["xp"][i];input.h_vector[i]=j["h_vector"][i];}
        visionpilot::fusion::LateralFusion::Config cfg;cfg.robust_path=true;cfg.reference_x_m=0;
        visionpilot::fusion::LateralFusion fusion(cfg);fusion.set_H(h);
        auto replay=fusion.update(input,{},.1,{true,1,0,0,0});
        require(replay.path_valid,"Captured bend still has no majority fit");
        require(replay.path_inliers>=.60*replay.path_points&&replay.path_inliers>=12,
                "Fix weakened the majority threshold");
        require(replay.fit_rmse_m<.30&&std::abs(replay.cte_m)<2.8&&std::abs(replay.yaw_rad)<.65,
                "Captured bend lies outside the existing recovery envelope");
        std::cout<<"Recorded frame consensus "<<replay.path_inliers<<'/'<<replay.path_points
                 <<" cte="<<replay.cte_m<<" yaw="<<replay.yaw_rad<<'\n';
        input.valid=false;auto invalid=fusion.update(input,{},.1,{true,1.1,0,0,0});
        require(!invalid.path_valid,"Invalid model output was treated as driveable");
        input.valid=true;
        unsigned state=12345;
        for(int i=0;i<64;++i){state=1664525*state+1013904223;input.xp[i]=(state%10000)/10000.f;}
        fusion.reset();auto scatter=fusion.update(input,{},.1,{true,2,0,0,0});
        require(!scatter.path_valid,"Scattered image points passed the geometry checks");
        for(int i=0;i<64;++i)input.h_vector[i]=0;
        auto empty=fusion.update(input,{},.1,{true,2.1,0,0,0});
        require(!empty.path_valid,"No visible waypoints was treated as driveable");
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
