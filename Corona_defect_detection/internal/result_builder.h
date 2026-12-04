#pragma once

#include "config.h"
#include "board_zone_locator.h"
#include "patchcore_postprocess.h"
#include "yolo_postprocess.h"

namespace InspectionDLL::Internal {

struct ResultComposeContext {
    float score_threshold = 1.4f;
    float patchcore_yolo_iou_threshold = 0.0f;
    bool draw_filtered_defects = false;
    InspectionConfig::FilteredDefectSource draw_filtered_defect_source =
        InspectionConfig::FilteredDefectSource::All;
    std::vector<std::string> draw_filtered_defect_categories;
    InspectionConfig::FilteredDefectSizeFilterConfig filtered_defect_size_filter;
    ContrastCalculationMode contrast_mode = ContrastCalculationMode::AdaptiveLocalPlane;
    InspectionConfig::AaFilterConfig aa_filter;
    InspectionConfig::IqtFilterConfig iqt_filter;
    InspectionConfig::AbnormalFilterConfig abnormal_filter;
    InspectionConfig::CategoryFilterMap category_filters = InspectionConfig::DefaultCategoryFilters();
    InspectionConfig::CategoryNameMap category_name_mapping;
    BoardZoneRegistration board_zone_registration;
};

void ComposeOutput(const PatchCoreDerived& pc,
                   const YoloDerived& yolo,
                   const cv::Size& img_shape,
                   const cv::Mat& gray_patchcore,
                   InferenceResult& output,
                   const ResultComposeContext& context);

void ComposeOutputWithDefectFilter(const PatchCoreDerived& pc,
                                   const YoloDerived& yolo,
                                   const cv::Size& img_shape,
                                   const cv::Mat& gray_patchcore,
                                   const cv::Mat& gray_yolo,
                                   InferenceResult& output,
                                   const ResultComposeContext& context);

}  // namespace InspectionDLL::Internal
