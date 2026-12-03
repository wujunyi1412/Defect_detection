#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "board_zone_locator.h"
#include "config.h"
#include "image_utils.h"
#include "inference_dll.h"

namespace InspectionDLL::Internal {

void ApplyBoardZoneFinalFilter(
    std::vector<DetectionResult>& yolo_details,
    std::vector<DetectionResult>& patchcore_details,
    std::vector<FilteredDetectionResult>& diagnostic_details,
    const BoardZoneRegistration& registration,
    const cv::Mat& gray_yolo,
    const cv::Mat& gray_patchcore,
    ContrastCalculationMode contrast_mode,
    const InspectionConfig::CategoryFilterMap& category_filters,
    const InspectionConfig::AbnormalFilterConfig& abnormal_filter,
    bool record_filtered_yolo = false,
    bool record_filtered_patchcore = false);

}  // namespace InspectionDLL::Internal
