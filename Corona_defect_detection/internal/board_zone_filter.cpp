#include "board_zone_filter.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

#include "yolo_categories.h"

namespace InspectionDLL::Internal {
namespace {

bool PassMinimumGeometry(
    const DetectionResult& detail,
    float confidence_threshold,
    int min_width,
    int min_height,
    int min_area) {
    return detail.score >= confidence_threshold &&
           (min_width <= 0 || detail.w >= static_cast<float>(min_width)) &&
           (min_height <= 0 || detail.h >= static_cast<float>(min_height)) &&
           (min_area <= 0 || detail.area >= min_area);
}

bool PassContrastThreshold(float contrast, float threshold, bool keep_below) {
    if (threshold <= 0.0f) return true;
    if (!IsContrastRatioValid(contrast)) return false;
    return keep_below ? contrast < threshold : contrast >= threshold;
}

bool UsesTieredFilter(const InspectionConfig::CategoryFilterConfig& filter) {
    return filter.contrast_threshold_1 > 0.0f ||
           filter.contrast_threshold_2 > 0.0f ||
           filter.contrast_threshold_3 > 0.0f;
}

bool PassTieredFilter(
    const DetectionResult& detail,
    const InspectionConfig::CategoryFilterConfig& filter) {
    if (!UsesTieredFilter(filter)) return true;
    if (!IsContrastRatioValid(detail.contrast)) return false;

    if (filter.contrast_direction == InspectionConfig::ContrastFilterDirection::LessEqual) {
        if (detail.contrast <= filter.contrast_threshold_1) {
            return PassMinimumGeometry(detail, filter.confidence_threshold_0,
                filter.min_width_0, filter.min_height_0, filter.min_area_0);
        }
        if (detail.contrast <= filter.contrast_threshold_2) {
            return PassMinimumGeometry(detail, filter.confidence_threshold_1,
                filter.min_width_1, filter.min_height_1, filter.min_area_1);
        }
        if (filter.contrast_threshold_3 > 0.0f) {
            if (detail.contrast <= filter.contrast_threshold_3) {
                return PassMinimumGeometry(detail, filter.confidence_threshold_2,
                    filter.min_width_2, filter.min_height_2, filter.min_area_2);
            }
            return PassMinimumGeometry(detail, filter.confidence_threshold_3,
                filter.min_width_3, filter.min_height_3, filter.min_area_3);
        }
        return PassMinimumGeometry(detail, filter.confidence_threshold_2,
            filter.min_width_2, filter.min_height_2, filter.min_area_2);
    }

    if (filter.contrast_threshold_3 > 0.0f &&
        detail.contrast >= filter.contrast_threshold_3) {
        return PassMinimumGeometry(detail, filter.confidence_threshold_3,
            filter.min_width_3, filter.min_height_3, filter.min_area_3);
    }
    if (detail.contrast >= filter.contrast_threshold_2) {
        return PassMinimumGeometry(detail, filter.confidence_threshold_2,
            filter.min_width_2, filter.min_height_2, filter.min_area_2);
    }
    if (detail.contrast >= filter.contrast_threshold_1) {
        return PassMinimumGeometry(detail, filter.confidence_threshold_1,
            filter.min_width_1, filter.min_height_1, filter.min_area_1);
    }
    return PassMinimumGeometry(detail, filter.confidence_threshold_0,
        filter.min_width_0, filter.min_height_0, filter.min_area_0);
}

cv::Rect DetailRect(const DetectionResult& detail, const cv::Size& image_size) {
    int x = static_cast<int>(std::floor(detail.x));
    int y = static_cast<int>(std::floor(detail.y));
    int right = static_cast<int>(std::ceil(detail.x + detail.w));
    int bottom = static_cast<int>(std::ceil(detail.y + detail.h));
    cv::Rect rect(x, y, right - x, bottom - y);
    rect &= cv::Rect(0, 0, image_size.width, image_size.height);
    return rect;
}

cv::Mat BuildDetailFullMask(const DetectionResult& detail, const cv::Size& image_size) {
    const cv::Rect rect = DetailRect(detail, image_size);
    if (rect.empty() || detail.mask.empty()) return {};

    cv::Mat source;
    if (detail.mask.channels() == 1) {
        detail.mask.convertTo(source, CV_8U);
    } else {
        cv::Mat gray;
        cv::cvtColor(detail.mask, gray, cv::COLOR_BGR2GRAY);
        gray.convertTo(source, CV_8U);
    }
    cv::threshold(source, source, 0, 255, cv::THRESH_BINARY);

    cv::Mat full = cv::Mat::zeros(image_size, CV_8U);
    if (source.size() == image_size) {
        source(rect).copyTo(full(rect));
    } else {
        cv::Mat resized;
        if (source.size() == rect.size()) {
            resized = source;
        } else {
            cv::resize(source, resized, rect.size(), 0.0, 0.0, cv::INTER_NEAREST);
        }
        resized.copyTo(full(rect));
    }
    return full;
}

ContrastPolarity DetailPolarity(
    const DetectionResult& detail,
    const InspectionConfig::CategoryFilterMap& filters) {
    const YoloCategoryDefinition* category = FindYoloCategory(detail.name);
    if (!category) return ContrastPolarity::Auto;
    ContrastPolarity polarity = category->contrast_polarity;
    const auto filter_it = filters.find(detail.name);
    if (filter_it == filters.end()) return polarity;
    switch (filter_it->second.defect_polarity) {
        case InspectionConfig::DefectPolarity::Dark:
            return ContrastPolarity::Dark;
        case InspectionConfig::DefectPolarity::Bright:
            return ContrastPolarity::Bright;
        case InspectionConfig::DefectPolarity::Auto:
        case InspectionConfig::DefectPolarity::Invalid:
            return polarity;
    }
    return polarity;
}

bool RecalculateFromMonoMask(
    DetectionResult& detail,
    const cv::Mat& zone_mask,
    const cv::Mat& gray,
    ContrastPolarity polarity,
    ContrastCalculationMode contrast_mode) {
    cv::Mat full_mask = BuildDetailFullMask(detail, zone_mask.size());
    if (full_mask.empty()) return false;
    cv::bitwise_and(full_mask, zone_mask, full_mask);
    const int area = cv::countNonZero(full_mask);
    if (area <= 0) return false;

    std::vector<cv::Point> points;
    cv::findNonZero(full_mask, points);
    if (points.empty()) return false;
    const cv::Rect rect = cv::boundingRect(points);
    detail.x = static_cast<float>(rect.x);
    detail.y = static_cast<float>(rect.y);
    detail.w = static_cast<float>(rect.width);
    detail.h = static_cast<float>(rect.height);
    detail.area = area;
    detail.mask = full_mask;
    detail.contrast = CalculateContrastRatioByMode(
        gray, detail.mask, rect.x, rect.y, rect.width, rect.height,
        polarity, contrast_mode);
    return true;
}

bool PassYoloThresholds(
    const DetectionResult& detail,
    const InspectionConfig::CategoryFilterMap& filters) {
    const auto filter_it = filters.find(detail.name);
    const YoloCategoryDefinition* category = FindYoloCategory(detail.name);
    if (filter_it == filters.end() || !category) return false;
    const auto& filter = filter_it->second;
    if (!filter.enable || detail.score < filter.confidence_threshold) return false;
    if (UsesTieredFilter(filter)) return PassTieredFilter(detail, filter);
    return PassContrastThreshold(
               detail.contrast, filter.contrast_threshold,
               category->keep_contrast_below_threshold) &&
           PassMinimumGeometry(
               detail, 0.0f, filter.min_width, filter.min_height, filter.min_area);
}

bool PassPatchCoreThresholds(
    const DetectionResult& detail,
    const InspectionConfig::AbnormalFilterConfig& filter) {
    return filter.enable &&
           (filter.min_width <= 0 || detail.w >= filter.min_width) &&
           (filter.min_height <= 0 || detail.h >= filter.min_height) &&
           (filter.min_area <= 0 || detail.area >= filter.min_area) &&
           PassContrastThreshold(detail.contrast, filter.contrast_threshold, false);
}

template <typename PassThresholds>
void FilterDetails(
    std::vector<DetectionResult>& details,
    std::vector<DetectionResult>& removed,
    const cv::Mat& zone_mask,
    const cv::Mat& gray,
    ContrastPolarity polarity,
    ContrastCalculationMode contrast_mode,
    PassThresholds pass_thresholds,
    const InspectionConfig::CategoryFilterMap* category_filters = nullptr) {
    details.erase(std::remove_if(details.begin(), details.end(), [&](DetectionResult& detail) {
        const ContrastPolarity resolved_polarity = category_filters
            ? DetailPolarity(detail, *category_filters)
            : polarity;
        if (!RecalculateFromMonoMask(
                detail, zone_mask, gray, resolved_polarity, contrast_mode)) {
            return true;
        }
        if (!pass_thresholds(detail)) {
            removed.push_back(detail);
            return true;
        }
        return false;
    }), details.end());
}

bool DiagnosticIntersectsMono(
    const FilteredDetectionResult& filtered,
    const cv::Mat& zone_mask) {
    cv::Mat mask = BuildDetailFullMask(filtered.detail, zone_mask.size());
    if (!mask.empty()) {
        cv::bitwise_and(mask, zone_mask, mask);
        return cv::countNonZero(mask) > 0;
    }
    const cv::Rect rect = DetailRect(filtered.detail, zone_mask.size());
    if (rect.empty()) return false;
    return cv::countNonZero(zone_mask(rect)) > 0;
}

}  // namespace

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
    bool record_filtered_yolo,
    bool record_filtered_patchcore) {
    if (!registration.enabled || !registration.valid || registration.zonemono_mask.empty()) return;

    std::vector<DetectionResult> removed_yolo;
    std::vector<DetectionResult> removed_patchcore;
    FilterDetails(
        yolo_details, removed_yolo, registration.zonemono_mask, gray_yolo,
        ContrastPolarity::Auto, contrast_mode,
        [&](const DetectionResult& detail) {
            return PassYoloThresholds(detail, category_filters);
        },
        &category_filters);
    FilterDetails(
        patchcore_details, removed_patchcore, registration.zonemono_mask, gray_patchcore,
        ContrastPolarity::Auto, contrast_mode,
        [&](const DetectionResult& detail) {
            return PassPatchCoreThresholds(detail, abnormal_filter);
        });

    if (record_filtered_yolo) {
        for (auto& detail : removed_yolo) {
            diagnostic_details.push_back({std::move(detail), "YOLO", "board_zone_threshold"});
        }
    }
    if (record_filtered_patchcore) {
        for (auto& detail : removed_patchcore) {
            diagnostic_details.push_back({std::move(detail), "PatchCore", "board_zone_threshold"});
        }
    }

    diagnostic_details.erase(
        std::remove_if(diagnostic_details.begin(), diagnostic_details.end(),
            [&](const FilteredDetectionResult& filtered) {
                return !DiagnosticIntersectsMono(filtered, registration.zonemono_mask);
            }),
        diagnostic_details.end());
}

}  // namespace InspectionDLL::Internal
