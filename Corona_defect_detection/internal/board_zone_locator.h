#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "config.h"

namespace InspectionDLL::Internal {

struct BoardZoneRegistration {
    bool enabled = false;
    bool valid = false;
    bool used_fixed_prior = false;
    bool draw_zonemono = true;
    std::vector<cv::Point2f> zonep_polygon;
    std::vector<cv::Point2f> zonemono_polygon;
    cv::Mat zonemono_mask;
    std::string fallback_region;
    std::string fallback_reason;
    std::string error;
};

bool RegisterBoardZones(
    const cv::Mat& gray_image,
    const InspectionConfig::BoardZoneFilterConfig& config,
    BoardZoneRegistration& result);

std::vector<cv::Point2f> CalculateRotatedZoneCornersForTest(
    const InspectionConfig::BoardZoneFilterConfig& config,
    bool mono_zone);

}  // namespace InspectionDLL::Internal
