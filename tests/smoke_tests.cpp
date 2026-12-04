#include <iostream>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "config.h"
#include "internal/aa_yolo_filter.h"
#include "internal/board_zone_filter.h"
#include "internal/board_zone_locator.h"
#include "internal/dark_defect_refiner.h"
#include "internal/iqt_yolo_filter.h"
#include "internal/image_utils.h"
#include "internal/overlay_renderer.h"
#include "internal/result_builder.h"
#include "internal/result_category_mapper.h"
#include "internal/yolo_postprocess.h"
#include "internal/yolo_categories.h"
#include "logger.h"

namespace {

int AssertTrue(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "[FAIL] " << message << std::endl;
        return 1;
    }
    return 0;
}

int TestOverlayTextFit() {
    const std::string original = "VeryLongDefectLabel123456";
    const std::string clipped = InspectionOverlay::FitTextToWidthForTest(original, 30, 0.55, 1);
    return AssertTrue(!clipped.empty(), "FitTextToWidth should produce non-empty output for narrow width");
}

int TestFloatOverlayFileIs8Bit() {
    cv::Mat input(48, 64, CV_32FC1);
    for (int y = 0; y < input.rows; ++y) {
        float* row = input.ptr<float>(y);
        for (int x = 0; x < input.cols; ++x) {
            row[x] = static_cast<float>(x * 0.25 + y * 0.1);
        }
    }

    InspectionDLL::InferenceResult result;
    result.result = "OK";
    result.yolo_score = 0.0f;
    result.patchcore_score = 0.0f;
    result.patchcore_area_ratio = 0.0f;
    InspectionDLL::MaskOverlayOptions mask_options;
    const std::filesystem::path output_path =
        std::filesystem::temp_directory_path() / "corona_overlay_smoke.png";

    std::string error;
    const bool saved = InspectionOverlay::RenderResultOverlayToFile(
        input.ptr<float>(0),
        input.cols,
        input.rows,
        result,
        true,
        false,
        true,
        mask_options,
        false,
        output_path.string().c_str(),
        error);
    if (AssertTrue(saved, "float overlay export should succeed: " + error)) return 1;

    const cv::Mat output = cv::imread(output_path.string(), cv::IMREAD_UNCHANGED);
    std::error_code remove_error;
    std::filesystem::remove(output_path, remove_error);
    if (AssertTrue(!output.empty(), "exported overlay should be readable")) return 1;
    if (AssertTrue(output.depth() == CV_8U, "exported overlay should be 8-bit")) return 1;
    if (AssertTrue(output.channels() == 3, "exported overlay should be three-channel")) return 1;
    return 0;
}

int TestFilteredOverlayUsesGreenAndDetectionLabels() {
    InspectionDLL::DetectionResult detail{};
    detail.name = "Stain";
    detail.x = 30.0f;
    detail.y = 30.0f;
    detail.w = 12.0f;
    detail.h = 13.0f;
    detail.score = 0.456f;
    detail.contrast = 1.234f;
    detail.area = 78;

    const auto lines = InspectionOverlay::BuildDetectionLabelLinesForTest(detail, 12, 13);
    if (AssertTrue(lines.size() == 3 &&
                       lines[0] == "Stain Conf:0.456" &&
                       lines[1] == "Contrast:1.23 Area:78" &&
                       lines[2] == "W:12 H:13",
                   "filtered labels should use the normal detection information format")) return 1;

    cv::Mat input(80, 80, CV_32FC1, cv::Scalar(0));
    InspectionDLL::InferenceResult result{};
    result.result = "OK";
    result.filtered_details.push_back({detail, "YOLO", "tiered_threshold"});
    result.zone_mono_valid = true;
    result.draw_zone_mono = true;
    result.zone_mono_polygon = {
        {5.0f, 50.0f}, {70.0f, 50.0f}, {70.0f, 70.0f}, {5.0f, 70.0f}};
    InspectionDLL::MaskOverlayOptions mask_options;
    const std::filesystem::path output_path =
        std::filesystem::temp_directory_path() / "corona_filtered_overlay_smoke.png";
    std::string error;
    const bool saved = InspectionOverlay::RenderResultOverlayToFile(
        input.ptr<float>(0), input.cols, input.rows, result,
        true, false, false, mask_options, false,
        output_path.string().c_str(), error);
    if (AssertTrue(saved, "filtered overlay export should succeed: " + error)) return 1;

    const cv::Mat output = cv::imread(output_path.string(), cv::IMREAD_COLOR);
    std::error_code remove_error;
    std::filesystem::remove(output_path, remove_error);
    if (AssertTrue(!output.empty(), "filtered overlay should be readable")) return 1;
    const cv::Vec3b pixel = output.at<cv::Vec3b>(30, 30);
    if (AssertTrue(pixel[0] == 0 && pixel[1] == 255 && pixel[2] == 0,
                   "all filtered defect boxes should be pure green")) return 1;
    const cv::Vec3b zone_pixel = output.at<cv::Vec3b>(50, 5);
    if (AssertTrue(zone_pixel[0] == 255 && zone_pixel[1] == 0 && zone_pixel[2] == 0,
                   "zoneMono outline should be one-pixel pure blue")) return 1;
    return 0;
}

int TestConfigDefaults() {
    InspectionConfig::InspectionConfigData cfg;
    if (AssertTrue(cfg.yolo_enabled, "yolo_enabled default should be true")) return 1;
    if (AssertTrue(cfg.patchcore_enabled, "patchcore_enabled default should be true")) return 1;
    if (AssertTrue(cfg.patchcore_yolo_iou_threshold == 0.0f,
                   "PatchCore/YOLO IoU threshold default should be zero")) return 1;
    if (AssertTrue(cfg.contrast_mode == 1,
                   "adaptive contrast calculation should remain the default")) return 1;
    if (AssertTrue(!cfg.aa_filter.enable, "AA filter default should be disabled")) return 1;
    if (AssertTrue(!cfg.board_zone_filter.enable &&
                       cfg.board_zone_filter.board_width_px == 576 &&
                       cfg.board_zone_filter.board_height_px == 768 &&
                       cfg.board_zone_filter.efl_mm == 4.29f &&
                       cfg.board_zone_filter.pixel_size_um == 2.8f &&
                       cfg.board_zone_filter.board_rotation_to_image == 90.0f &&
                       cfg.board_zone_filter.white_gray_threshold == 15 &&
                       cfg.board_zone_filter.min_zonep_width_ratio == 0.80f &&
                       cfg.board_zone_filter.min_zonep_height_ratio == 0.80f &&
                       cfg.board_zone_filter.fallback_mono_mode ==
                           InspectionConfig::BoardZoneFallbackMode::FullImage,
                   "board-zone defaults should match the confirmed target")) return 1;
    if (AssertTrue(cfg.draw_filtered_defect_source ==
                       InspectionConfig::FilteredDefectSource::All,
                   "filtered-defect source should default to all")) return 1;
    if (AssertTrue(cfg.draw_filtered_defect_categories.empty(),
                   "filtered-defect categories should default to unrestricted")) return 1;
    if (AssertTrue(!cfg.filtered_defect_size_filter.enable &&
                       cfg.filtered_defect_size_filter.max_width == 50.0f &&
                       cfg.filtered_defect_size_filter.max_height == 50.0f,
                   "old configurations should keep size filtering disabled")) return 1;
    if (AssertTrue(cfg.aa_filter.center_y_min == 665.0f &&
                   cfg.aa_filter.center_y_max == 715.0f,
                   "AA filter default center Y range should be [665, 715]")) return 1;
    if (AssertTrue(cfg.aa_filter.min_width_height_ratio == 3.0f,
                   "AA filter default width-height ratio should be 3")) return 1;
    if (AssertTrue(cfg.aa_filter.max_width == 0.0f,
                   "AA width filtering should be disabled by default")) return 1;
    if (AssertTrue(!cfg.iqt_filter.enable, "IQT filter default should be disabled")) return 1;
    if (AssertTrue(cfg.iqt_filter.max_width == 0.0f,
                   "IQT width filtering should be disabled by default")) return 1;
    if (AssertTrue(cfg.draw_defect_box, "draw_defect_box default should be true")) return 1;
    if (AssertTrue(!cfg.expand_defect_box, "expand_defect_box default should be false")) return 1;
    if (AssertTrue(cfg.yolo_large_box_shrink.enable &&
                       cfg.yolo_large_box_shrink.min_width == 200.0f &&
                       cfg.yolo_large_box_shrink.min_height == 200.0f &&
                       cfg.yolo_large_box_shrink.ratio == 0.05f,
                   "YOLO large-box shrink defaults should be enabled at 200x200 and 5 percent")) return 1;
    if (AssertTrue(cfg.draw_box_details, "draw_box_details default should be true")) return 1;
    if (AssertTrue(!cfg.draw_defect_mask, "draw_defect_mask default should be false")) return 1;
    if (AssertTrue(!cfg.concat_original_image, "concat_original_image default should be false")) return 1;
    if (AssertTrue(cfg.defect_mask_color_r == 255 &&
                   cfg.defect_mask_color_g == 0 &&
                   cfg.defect_mask_color_b == 0,
                   "defect mask default color should be red")) return 1;
    if (AssertTrue(cfg.defect_mask_alpha == 0.35f, "defect_mask_alpha default should be 0.35")) return 1;
    if (AssertTrue(cfg.log_enabled, "log_enabled default should be true")) return 1;
    return 0;
}

int TestBoardZoneGeometryAndFinalFilter() {
    InspectionConfig::BoardZoneFilterConfig board;
    const auto zonep = InspectionDLL::Internal::CalculateRotatedZoneCornersForTest(board, false);
    const auto mono = InspectionDLL::Internal::CalculateRotatedZoneCornersForTest(board, true);
    if (AssertTrue(zonep.size() == 4 && mono.size() == 4,
                   "board zones should produce four rotated corners")) return 1;
    if (AssertTrue(std::abs(zonep[0].x - 0.71f) < 0.2f &&
                       std::abs(zonep[0].y - 5.14f) < 0.2f &&
                       std::abs(mono[2].x - 393.70f) < 0.2f &&
                       std::abs(mono[2].y - 569.20f) < 0.2f,
                   "board angle conversion should honor right/down axes and clockwise rotation")) return 1;

    board.enable = true;
    cv::Mat uniform(80, 100, CV_8U, cv::Scalar(5));
    InspectionDLL::Internal::BoardZoneRegistration full_fallback;
    if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(uniform, board, full_fallback) &&
                       full_fallback.valid && full_fallback.fallback_region == "full_image" &&
                       full_fallback.fallback_reason == "no_white_contour" &&
                       cv::countNonZero(full_fallback.zonemono_mask) == 100 * 80,
                   "missing zoneP should use the entire image by default")) return 1;

    board.fallback_mono_mode = InspectionConfig::BoardZoneFallbackMode::HalfImage;
    InspectionDLL::Internal::BoardZoneRegistration registration;
    if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(uniform, board, registration) &&
                       registration.valid && registration.fallback_region == "left_half" &&
                       cv::countNonZero(registration.zonemono_mask) == 50 * 80 &&
                       registration.zonemono_polygon[0] == cv::Point2f(0.0f, 0.0f) &&
                       registration.zonemono_polygon[2] == cv::Point2f(49.0f, 79.0f),
                   "half fallback should follow the default left-side board mapping")) return 1;
    auto reversed_board = board;
    reversed_board.zonemono_center_y_deg = -board.zonemono_center_y_deg;
    InspectionDLL::Internal::BoardZoneRegistration reversed;
    if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(uniform, reversed_board, reversed) &&
                       reversed.fallback_region == "right_half" &&
                       reversed.zonemono_polygon[0] == cv::Point2f(50.0f, 0.0f),
                   "half fallback should follow the configured zoneMono direction")) return 1;

    cv::Mat gray(80, 100, CV_8U, cv::Scalar(128));
    cv::Mat dark(120, 160, CV_8U, cv::Scalar(5));
    dark(cv::Rect(10, 8, 140, 104)).setTo(40);
    dark(cv::Rect(40, 25, 80, 70)).setTo(0);
    InspectionDLL::Internal::BoardZoneRegistration detected;
    if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(dark, board, detected) &&
                       detected.valid && detected.fallback_region.empty() &&
                       cv::boundingRect(detected.zonep_polygon) == cv::Rect(10, 8, 140, 104),
                   "low threshold should locate an intact outer frame with a dark center")) return 1;

    const cv::Mat default_mono = detected.zonemono_mask;
    auto extended_mono = board;
    extended_mono.zonemono_center_y_deg = 7.7f;
    if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(dark, extended_mono, detected) &&
                       detected.valid && detected.fallback_region.empty() &&
                       detected.zonemono_mask.at<uchar>(60, 7) == 255 &&
                       detected.zonemono_mask.at<uchar>(60, 0) == 0 &&
                       cv::boundingRect(detected.zonemono_polygon).x < 10,
                   "zoneMono should retain pixels beyond the detected zoneP inside the image")) return 1;
    extended_mono.zonemono_center_y_deg = 10.5f;
    if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(dark, extended_mono, detected) &&
                       detected.valid && detected.fallback_region.empty() &&
                       detected.zonemono_mask.at<uchar>(60, 0) == 255 &&
                       detected.zonemono_mask.at<uchar>(60, 159) == 0 &&
                       cv::boundingRect(detected.zonemono_polygon).x == 0,
                   "zoneMono extending beyond the image should keep its intersection with the image")) return 1;

    struct RotationCase {
        float angle;
        int image_rotation;
        const char* fallback_region;
    };
    for (const auto& rotation : {
             RotationCase{0.0f, cv::ROTATE_90_COUNTERCLOCKWISE, "bottom_half"},
             RotationCase{180.0f, cv::ROTATE_90_CLOCKWISE, "top_half"},
             RotationCase{-90.0f, cv::ROTATE_180, "right_half"}}) {
        auto rotated_board = board;
        rotated_board.board_rotation_to_image = rotation.angle;
        cv::Mat rotated_image;
        cv::rotate(dark, rotated_image, rotation.image_rotation);
        if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(rotated_image, rotated_board, detected) &&
                           detected.fallback_region.empty(),
                       "configured angle should locate the rotated white frame")) return 1;
        cv::Mat expected_mono;
        cv::Mat difference;
        cv::rotate(default_mono, expected_mono, rotation.image_rotation);
        cv::bitwise_xor(expected_mono, detected.zonemono_mask, difference);
        if (AssertTrue(cv::countNonZero(difference) < 180,
                       "zoneMono projection should follow the configured rotation")) return 1;
        if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(uniform, rotated_board, detected) &&
                           detected.fallback_region == rotation.fallback_region,
                       "half-image fallback should follow the configured rotation")) return 1;
    }

    auto diagonal_board = board;
    diagonal_board.board_rotation_to_image = 45.5f;
    cv::Mat diagonal(160, 160, CV_8U, cv::Scalar(0));
    const cv::RotatedRect diagonal_rect(
        cv::Point2f(80.0f, 80.0f), cv::Size2f(88.0f, 116.0f), 45.5f);
    cv::Point2f diagonal_corners[4];
    diagonal_rect.points(diagonal_corners);
    std::vector<cv::Point> diagonal_polygon;
    for (const auto& point : diagonal_corners) {
        diagonal_polygon.emplace_back(cvRound(point.x), cvRound(point.y));
    }
    cv::fillConvexPoly(diagonal, diagonal_polygon, cv::Scalar(100));
    if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(diagonal, diagonal_board, detected) &&
                       detected.fallback_region.empty(),
                   "a non-cardinal angle should preserve all four corner correspondences")) return 1;
    const cv::Moments diagonal_mono = cv::moments(detected.zonemono_mask, true);
    if (AssertTrue(diagonal_mono.m10 / diagonal_mono.m00 < 75.0 &&
                       diagonal_mono.m01 / diagonal_mono.m00 > 85.0,
                   "diagonal zoneMono should project to the lower left of zoneP")) return 1;
    auto high_threshold = board;
    high_threshold.white_gray_threshold = 60;
    if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(dark, high_threshold, detected) &&
                       detected.fallback_reason == "no_white_contour",
                   "white threshold should control which pixels enter zoneP localization")) return 1;

    cv::Mat half_black = dark.clone();
    half_black(cv::Rect(80, 0, 80, half_black.rows)).setTo(0);
    if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(half_black, board, detected) &&
                       detected.fallback_region == "left_half" &&
                       detected.fallback_reason == "zonep_too_small",
                   "half of the bright frame must not stand in for full zoneP")) return 1;

    cv::Mat narrow(120, 160, CV_8U, cv::Scalar(0));
    narrow(cv::Rect(17, 10, 126, 100)).setTo(50);
    if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(narrow, board, detected) &&
                       detected.fallback_reason == "zonep_too_small",
                   "zoneP should meet the default minimum width independently")) return 1;
    auto width_relaxed = board;
    width_relaxed.min_zonep_width_ratio = 0.75f;
    if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(narrow, width_relaxed, detected) &&
                       detected.fallback_region.empty(),
                   "minimum zoneP width should be configurable")) return 1;
    width_relaxed.min_zonep_height_ratio = 0.90f;
    if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(narrow, width_relaxed, detected) &&
                       detected.fallback_reason == "zonep_too_small",
                   "minimum zoneP height should be independently configurable")) return 1;

    cv::Mat tilted(120, 160, CV_8U, cv::Scalar(0));
    const cv::RotatedRect tilted_rect(
        cv::Point2f(80.0f, 60.0f), cv::Size2f(140.0f, 102.0f), 5.0f);
    cv::Point2f tilted_corners_f[4];
    tilted_rect.points(tilted_corners_f);
    std::vector<cv::Point> tilted_corners;
    for (const auto& point : tilted_corners_f) {
        tilted_corners.emplace_back(cvRound(point.x), cvRound(point.y));
    }
    cv::fillConvexPoly(tilted, tilted_corners, cv::Scalar(220));
    if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(tilted, board, detected) &&
                       detected.fallback_region.empty(),
                   "slightly tilted zoneP should pass geometry and edge checks")) return 1;
    const cv::Point2f top_edge = detected.zonep_polygon[1] - detected.zonep_polygon[0];
    const float tilt_angle = std::abs(
        std::atan2(top_edge.y, top_edge.x) * 180.0f / static_cast<float>(CV_PI));
    if (AssertTrue(tilt_angle > 2.0f,
                   "zoneP corners should preserve the tilt in the zoneMono projection")) return 1;

    cv::Mat edge_to_edge(120, 160, CV_8U, cv::Scalar(40));
    if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(edge_to_edge, board, detected) &&
                       detected.fallback_reason == "weak_zonep_edge_support",
                   "an entirely bright frame should fail the outer-edge check")) return 1;

    auto invalid_projection = board;
    invalid_projection.zonemono_center_x_deg = 35.0f;
    if (AssertTrue(InspectionDLL::Internal::RegisterBoardZones(dark, invalid_projection, detected) &&
                       detected.fallback_region == "bottom_half" &&
                       detected.fallback_reason == "empty_projected_zonemono",
                   "an empty projection should use the geometric half-image fallback")) return 1;

    std::vector<cv::Point> mono_points;
    cv::findNonZero(registration.zonemono_mask, mono_points);
    const cv::Rect mono_rect = cv::boundingRect(mono_points);
    const cv::Rect defect_rect(
        mono_rect.x + 3, mono_rect.y + 3,
        std::min(8, mono_rect.width - 3), std::min(9, mono_rect.height - 3));
    cv::Mat defect_mask = cv::Mat::zeros(gray.size(), CV_8U);
    defect_mask(defect_rect).setTo(255);
    gray(defect_rect).setTo(80);

    InspectionDLL::DetectionResult detail{};
    detail.name = "Stain";
    detail.score = 0.9f;
    detail.x = 0.0f;
    detail.y = 0.0f;
    detail.w = static_cast<float>(gray.cols);
    detail.h = static_cast<float>(gray.rows);
    detail.mask = defect_mask;
    std::vector<InspectionDLL::DetectionResult> yolo_details = {detail};
    std::vector<InspectionDLL::DetectionResult> patchcore_details;
    std::vector<InspectionDLL::FilteredDetectionResult> diagnostics;
    auto filters = InspectionConfig::DefaultCategoryFilters();
    InspectionConfig::AbnormalFilterConfig abnormal;
    InspectionDLL::Internal::ApplyBoardZoneFinalFilter(
        yolo_details, patchcore_details, diagnostics, registration,
        gray, gray,
        InspectionDLL::Internal::ContrastCalculationMode::AdaptiveLocalPlane,
        filters, abnormal);
    if (AssertTrue(yolo_details.size() == 1 &&
                       yolo_details[0].name == "Stain" &&
                       yolo_details[0].score == 0.9f &&
                       yolo_details[0].area == defect_rect.area() &&
                       yolo_details[0].w == defect_rect.width &&
                       yolo_details[0].h == defect_rect.height,
                   "zoneMono should retain any mask intersection and recalculate geometry")) return 1;

    auto strict_filters = filters;
    strict_filters["Stain"].min_width = defect_rect.width + 1;
    yolo_details = {detail};
    InspectionDLL::Internal::ApplyBoardZoneFinalFilter(
        yolo_details, patchcore_details, diagnostics, registration,
        gray, gray,
        InspectionDLL::Internal::ContrastCalculationMode::AdaptiveLocalPlane,
        strict_filters, abnormal, true, false);
    if (AssertTrue(yolo_details.empty() && diagnostics.size() == 1 &&
                       diagnostics[0].detail.area == defect_rect.area(),
                   "recalculated zoneMono geometry should be checked against category thresholds and retained for green diagnostics")) return 1;

    cv::Point outside(-1, -1);
    for (int y = 0; y < registration.zonemono_mask.rows && outside.x < 0; ++y) {
        for (int x = 0; x < registration.zonemono_mask.cols; ++x) {
            if (registration.zonemono_mask.at<uchar>(y, x) == 0) {
                outside = cv::Point(x, y);
                break;
            }
        }
    }
    if (AssertTrue(outside.x >= 0, "fixed registration should leave pixels outside zoneMono")) return 1;
    cv::Mat shared_patchcore_mask = defect_mask.clone();
    shared_patchcore_mask.at<uchar>(outside) = 255;
    InspectionDLL::DetectionResult outside_patchcore{};
    outside_patchcore.name = "Abnormal";
    outside_patchcore.score = 2.0f;
    outside_patchcore.area = 1;
    outside_patchcore.x = static_cast<float>(outside.x);
    outside_patchcore.y = static_cast<float>(outside.y);
    outside_patchcore.w = 1.0f;
    outside_patchcore.h = 1.0f;
    outside_patchcore.mask = shared_patchcore_mask;
    patchcore_details = {outside_patchcore};
    yolo_details.clear();
    InspectionDLL::Internal::ApplyBoardZoneFinalFilter(
        yolo_details, patchcore_details, diagnostics, registration,
        gray, gray,
        InspectionDLL::Internal::ContrastCalculationMode::AdaptiveLocalPlane,
        filters, abnormal);
    if (AssertTrue(patchcore_details.empty(),
                   "each PatchCore detail must restrict the shared full-image mask to its own box")) return 1;
    return 0;
}

int TestBrightDefectRefinement() {
    cv::Mat gray(64, 64, CV_8U, cv::Scalar(100));
    gray(cv::Rect(26, 27, 5, 4)).setTo(220);

    InspectionDLL::DetectionResult detail;
    detail.name = "Bright_clusters";
    detail.x = 20.0f;
    detail.y = 20.0f;
    detail.w = 20.0f;
    detail.h = 20.0f;
    detail.area = 400;
    detail.score = 0.9f;

    const bool refined = InspectionDLL::Internal::RefineBrightDefectGeometryAdaptive(
        gray, detail, InspectionDLL::Internal::ContrastCalculationMode::AdaptiveLocalPlane);
    if (AssertTrue(refined, "bright defect should be refined")) return 1;
    if (AssertTrue(detail.x >= 25.0f && detail.x <= 27.0f &&
                       detail.y >= 26.0f && detail.y <= 28.0f &&
                       detail.w <= 7.0f && detail.h <= 6.0f && detail.area > 0,
                   "bright refinement should isolate the bright component")) return 1;

    InspectionDLL::DetectionResult oversized = detail;
    oversized.x = 10.0f;
    oversized.y = 10.0f;
    oversized.w = 31.0f;
    oversized.h = 30.0f;
    if (AssertTrue(!InspectionDLL::Internal::RefineBrightDefectGeometryAdaptive(gray, oversized),
                   "bright refinement should use the same 30x30 limit as dark refinement")) return 1;
    return 0;
}

int TestMaskGuidedDefectRefinement() {
    cv::Mat gray(80, 80, CV_8U, cv::Scalar(100));
    gray(cv::Rect(28, 29, 7, 5)).setTo(220);
    // A stronger but unrelated response inside the YOLO box must not win over
    // the component supported by the YOLO mask.
    gray(cv::Rect(39, 39, 2, 2)).setTo(245);

    cv::Mat yolo_mask(gray.size(), CV_8U, cv::Scalar(0));
    yolo_mask(cv::Rect(30, 30, 3, 3)).setTo(255);

    InspectionDLL::DetectionResult detail;
    detail.name = "Bright_clusters";
    detail.x = 25.0f;
    detail.y = 25.0f;
    detail.w = 18.0f;
    detail.h = 18.0f;
    detail.area = 9;
    detail.score = 0.9f;
    detail.mask = yolo_mask;

    const bool refined = InspectionDLL::Internal::RefineBrightDefectGeometryMaskGuided(
        gray, detail, InspectionDLL::Internal::ContrastCalculationMode::AdaptiveLocalPlane);
    if (AssertTrue(refined, "mask-guided bright defect should be refined")) return 1;
    if (AssertTrue(detail.x >= 27.0f && detail.x <= 29.0f &&
                       detail.y >= 28.0f && detail.y <= 30.0f &&
                       detail.w >= 6.0f && detail.w <= 8.0f &&
                       detail.h >= 4.0f && detail.h <= 6.0f &&
                       detail.area >= 28 && detail.area <= 42,
                   "mask-guided refinement should recover the supported defect boundary")) return 1;
    if (AssertTrue(detail.x + detail.w < 39.0f && detail.y + detail.h < 39.0f,
                   "mask-guided refinement should reject a distant stronger distractor")) return 1;

    cv::Mat halo_gray(80, 80, CV_8U, cv::Scalar(100));
    halo_gray(cv::Rect(27, 27, 11, 11)).setTo(112);
    halo_gray(cv::Rect(30, 30, 5, 5)).setTo(180);
    cv::Mat broad_mask(halo_gray.size(), CV_8U, cv::Scalar(0));
    broad_mask(cv::Rect(26, 26, 13, 13)).setTo(255);

    InspectionDLL::DetectionResult broad_detail;
    broad_detail.name = "Bright_clusters";
    broad_detail.x = 24.0f;
    broad_detail.y = 24.0f;
    broad_detail.w = 18.0f;
    broad_detail.h = 18.0f;
    broad_detail.area = 169;
    broad_detail.score = 0.9f;
    broad_detail.mask = broad_mask;

    const bool broad_refined = InspectionDLL::Internal::RefineBrightDefectGeometryMaskGuided(
        halo_gray, broad_detail,
        InspectionDLL::Internal::ContrastCalculationMode::AdaptiveLocalPlane);
    if (AssertTrue(broad_refined, "broad YOLO mask should still be refined")) return 1;
    if (AssertTrue(broad_detail.x >= 29.0f && broad_detail.x <= 31.0f &&
                       broad_detail.y >= 29.0f && broad_detail.y <= 31.0f &&
                       broad_detail.w <= 7.0f && broad_detail.h <= 7.0f &&
                       broad_detail.area <= 35,
                   "relative response threshold should trim a weak halo from a broad mask")) return 1;
    return 0;
}

int TestGrayAdaptiveV2UsesMaskAsSoftPrior() {
    cv::Mat gray(80, 80, CV_8U, cv::Scalar(100));
    const cv::Rect expected_defect(28, 29, 7, 5);
    gray(expected_defect).setTo(180);
    gray(cv::Rect(39, 39, 3, 3)).setTo(184);

    InspectionDLL::DetectionResult supported;
    supported.name = "Bright_clusters";
    supported.x = 25.0f;
    supported.y = 25.0f;
    supported.w = 18.0f;
    supported.h = 18.0f;
    supported.area = 35;
    supported.score = 0.9f;
    supported.mask = cv::Mat::zeros(gray.size(), CV_8U);
    supported.mask(expected_defect).setTo(255);

    const bool supported_refined =
        InspectionDLL::Internal::RefineBrightDefectGeometryAdaptiveV2(gray, supported);
    if (AssertTrue(supported_refined,
                   "gray-adaptive V2 should refine a mask-supported gray candidate")) return 1;
    if (AssertTrue(supported.x < 35.0f && supported.y < 35.0f &&
                       supported.w >= 6.0f && supported.h >= 4.0f,
                   "a reliable soft mask prior should break a close grayscale tie")) return 1;

    cv::Mat stronger_gray(80, 80, CV_8U, cv::Scalar(100));
    stronger_gray(expected_defect).setTo(220);
    stronger_gray(cv::Rect(39, 39, 3, 3)).setTo(180);
    InspectionDLL::DetectionResult misleading = supported;
    misleading.x = 25.0f;
    misleading.y = 25.0f;
    misleading.w = 18.0f;
    misleading.h = 18.0f;
    misleading.mask.setTo(0);
    misleading.mask(cv::Rect(39, 39, 3, 3)).setTo(255);

    const bool misleading_refined =
        InspectionDLL::Internal::RefineBrightDefectGeometryAdaptiveV2(stronger_gray, misleading);
    if (AssertTrue(misleading_refined,
                   "gray-adaptive V2 should survive an inaccurate YOLO mask")) return 1;
    if (AssertTrue(misleading.x < 35.0f && misleading.y < 35.0f &&
                       misleading.w >= 6.0f && misleading.h >= 4.0f,
                   "a weak mask-supported distractor must not override stronger gray evidence")) return 1;
    return 0;
}

int TestHybridCascadeFallsBackToGrayAdaptive() {
    cv::Mat gray(80, 80, CV_8U, cv::Scalar(100));
    gray(cv::Rect(28, 29, 7, 5)).setTo(220);

    InspectionDLL::DetectionResult detail;
    detail.name = "Bright_clusters";
    detail.x = 25.0f;
    detail.y = 25.0f;
    detail.w = 18.0f;
    detail.h = 18.0f;
    detail.area = 324;
    detail.score = 0.9f;
    // An empty mask makes the first cascade stage fail deterministically.
    detail.mask = cv::Mat();

    InspectionDLL::Internal::YoloDerived yolo;
    yolo.has_detections = true;
    yolo.score = detail.score;
    yolo.details.push_back(detail);

    InspectionDLL::Internal::PatchCoreDerived patchcore;
    InspectionDLL::Internal::ResultComposeContext context;
    context.aa_filter.enable = false;
    context.iqt_filter.enable = false;
    context.abnormal_filter.enable = false;
    auto& filter = context.category_filters.at("Bright_clusters");
    filter.refinement_method = InspectionConfig::DefectRefinementMethod::HybridCascade;
    filter.defect_polarity = InspectionConfig::DefectPolarity::Bright;
    filter.confidence_threshold = 0.0f;
    filter.contrast_threshold = 0.0f;
    filter.contrast_threshold_1 = 0.0f;
    filter.contrast_threshold_2 = 0.0f;

    InspectionDLL::InferenceResult output;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);

    if (AssertTrue(output.details.size() == 1,
                   "hybrid cascade should preserve the YOLO detection")) return 1;
    const auto& refined = output.details.front();
    if (AssertTrue(refined.x >= 27.0f && refined.x <= 29.0f &&
                       refined.y >= 28.0f && refined.y <= 30.0f &&
                       refined.w >= 6.0f && refined.w <= 8.0f &&
                       refined.h >= 4.0f && refined.h <= 6.0f &&
                       refined.area >= 28 && refined.area <= 42,
                   "hybrid cascade should fall back to gray-adaptive refinement")) return 1;
    return 0;
}

int TestDefectBoxExpansionClipsToImage() {
    const cv::Size image_size(20, 15);
    const cv::Rect centered = InspectionOverlay::ExpandDefectRectForTest(
        cv::Rect(5, 4, 5, 4), image_size);
    if (AssertTrue(centered == cv::Rect(2, 1, 11, 10),
                   "centered defect box should expand by three pixels on every side")) return 1;

    const cv::Rect at_edge = InspectionOverlay::ExpandDefectRectForTest(
        cv::Rect(0, 0, 5, 4), image_size);
    if (AssertTrue(at_edge == cv::Rect(0, 0, 8, 7),
                   "expanded defect box should be clipped at image boundaries")) return 1;
    return 0;
}

int TestLoggerLevelQuery() {
    const InspectionLogging::LoggerConfig original = InspectionLogging::GetLoggerConfig();
    InspectionLogging::LoggerConfig config;
    config.enabled = true;
    config.min_level = InspectionLogging::LogLevel::Info;
    config.log_to_stderr = false;
    InspectionLogging::SetLoggerConfig(config);

    const bool info_enabled =
        InspectionLogging::IsLogEnabled(InspectionLogging::LogLevel::Info);
    const bool debug_enabled =
        InspectionLogging::IsLogEnabled(InspectionLogging::LogLevel::Debug);
    InspectionLogging::SetLoggerConfig(original);

    if (AssertTrue(info_enabled, "info logging should be enabled at info level")) return 1;
    if (AssertTrue(!debug_enabled, "debug logging should be disabled at info level")) return 1;
    return 0;
}

int TestCombinedInferencePreprocessingMatchesLegacyPath() {
    cv::Mat input(96, 128, CV_32FC1);
    for (int y = 0; y < input.rows; ++y) {
        float* row = input.ptr<float>(y);
        for (int x = 0; x < input.cols; ++x) {
            row[x] = static_cast<float>((x * 7 + y * 13) % 257);
        }
    }
    input.rowRange(0, 10).setTo(0.0f);

    const cv::Mat legacy_patchcore =
        InspectionDLL::Internal::ProcessTIF32ForPatchcore(input);
    const cv::Mat legacy_yolo =
        InspectionDLL::Internal::ProcessForYolo(input);
    const InspectionDLL::Internal::InferenceImages combined =
        InspectionDLL::Internal::PrepareInferenceImages(input);

    if (AssertTrue(cv::norm(legacy_patchcore, combined.patchcore_bgr, cv::NORM_INF) == 0.0,
                   "combined PatchCore BGR preprocessing should match the legacy path")) return 1;
    if (AssertTrue(cv::norm(legacy_yolo, combined.yolo_bgr, cv::NORM_INF) == 0.0,
                   "combined YOLO BGR preprocessing should match the legacy path")) return 1;

    cv::Mat legacy_patchcore_gray;
    cv::Mat legacy_yolo_gray;
    cv::cvtColor(legacy_patchcore, legacy_patchcore_gray, cv::COLOR_BGR2GRAY);
    cv::cvtColor(legacy_yolo, legacy_yolo_gray, cv::COLOR_BGR2GRAY);
    if (AssertTrue(cv::norm(legacy_patchcore_gray, combined.patchcore_gray, cv::NORM_INF) == 0.0,
                   "combined PatchCore gray preprocessing should match the legacy path")) return 1;
    if (AssertTrue(cv::norm(legacy_yolo_gray, combined.yolo_gray, cv::NORM_INF) == 0.0,
                   "combined YOLO gray preprocessing should match the legacy path")) return 1;
    return 0;
}

int TestYoloPostprocessReusesBinaryMask() {
    cv::Mat gray(80, 80, CV_8U, cv::Scalar(100));
    gray(cv::Rect(20, 20, 10, 20)).setTo(50);
    gray(cv::Rect(30, 20, 10, 20)).setTo(200);

    YOLO::Detection detection{};
    detection.class_id = 2;
    detection.confidence = 0.9f;
    detection.x1 = 20.0f;
    detection.y1 = 20.0f;
    detection.x2 = 40.0f;
    detection.y2 = 40.0f;
    detection.mask = cv::Mat::zeros(gray.size(), CV_8U);
    detection.mask(cv::Rect(20, 20, 20, 20)).setTo(255);

    const InspectionDLL::Internal::YoloDerived result =
        InspectionDLL::Internal::AnalyzeYolo({detection}, gray);
    if (AssertTrue(result.details.size() == 1, "YOLO postprocess should keep the detection")) return 1;
    if (AssertTrue(result.details[0].name == "Stain",
                   "YOLO class 2 should map to Stain after postprocess")) return 1;
    if (AssertTrue(result.details[0].area == 400, "YOLO mask area should remain unchanged")) return 1;
    if (AssertTrue(result.details[0].mask.data == detection.mask.data,
                   "YOLO postprocess should share the existing binary mask")) return 1;
    if (AssertTrue(cv::norm(result.details[0].mask, detection.mask, cv::NORM_INF) == 0.0,
                   "shared YOLO mask contents should remain unchanged")) return 1;
    if (AssertTrue(result.details[0].contrast < 1.0f,
                   "default Stain polarity should calculate dark foreground contrast")) return 1;

    InspectionConfig::CategoryFilterMap filters = InspectionConfig::DefaultCategoryFilters();
    filters.at("Stain").defect_polarity = InspectionConfig::DefectPolarity::Bright;
    const InspectionDLL::Internal::YoloDerived bright_result =
        InspectionDLL::Internal::AnalyzeYolo(
            {detection}, gray,
            InspectionDLL::Internal::ContrastCalculationMode::AdaptiveLocalPlane,
            &filters);
    if (AssertTrue(bright_result.details.size() == 1 &&
                       bright_result.details[0].contrast > 1.0f,
                   "configured defect_polarity should control initial YOLO contrast")) return 1;

    cv::Mat large_gray(420, 420, CV_8U, cv::Scalar(100));
    YOLO::Detection large_detection{};
    large_detection.class_id = 2;
    large_detection.confidence = 0.9f;
    large_detection.x1 = 50.0f;
    large_detection.y1 = 60.0f;
    large_detection.x2 = 350.0f;
    large_detection.y2 = 360.0f;
    large_detection.mask = cv::Mat::zeros(large_gray.size(), CV_8U);
    large_detection.mask(cv::Rect(50, 60, 300, 300)).setTo(255);
    InspectionConfig::YoloLargeBoxShrinkConfig shrink_config;
    const InspectionDLL::Internal::YoloDerived shrunk_result =
        InspectionDLL::Internal::AnalyzeYolo(
            {large_detection}, large_gray,
            InspectionDLL::Internal::ContrastCalculationMode::LocalRing,
            nullptr, &shrink_config);
    if (AssertTrue(shrunk_result.details.size() == 1,
                   "large YOLO box should remain after shrinking")) return 1;
    const auto& shrunk = shrunk_result.details[0];
    if (AssertTrue(std::abs(shrunk.x - 57.5f) < 0.001f &&
                       std::abs(shrunk.y - 67.5f) < 0.001f &&
                       std::abs(shrunk.w - 285.0f) < 0.001f &&
                       std::abs(shrunk.h - 285.0f) < 0.001f,
                   "large YOLO box should shrink five percent around its center")) return 1;
    if (AssertTrue(shrunk.area == 285 * 285,
                   "mask area should be recomputed inside the shrunk box")) return 1;
    return 0;
}

int TestAllYoloClassMappingsAndPolarities() {
    constexpr const char* expected_names[] = {
        "Glue_overflow", "Decolorization", "Stain", "Stripes",
        "BrightStripes", "Bright_clusters", "Line_artifacts", "LineArtifacts",
        "Stripe_horizontal", "Stripe_vertical"
    };
    constexpr InspectionDLL::Internal::ContrastPolarity expected_polarities[] = {
        InspectionDLL::Internal::ContrastPolarity::Dark,
        InspectionDLL::Internal::ContrastPolarity::Dark,
        InspectionDLL::Internal::ContrastPolarity::Dark,
        InspectionDLL::Internal::ContrastPolarity::Auto,
        InspectionDLL::Internal::ContrastPolarity::Bright,
        InspectionDLL::Internal::ContrastPolarity::Bright,
        InspectionDLL::Internal::ContrastPolarity::Dark,
        InspectionDLL::Internal::ContrastPolarity::Bright,
        InspectionDLL::Internal::ContrastPolarity::Auto,
        InspectionDLL::Internal::ContrastPolarity::Auto,
    };

    for (int class_id = 0; class_id < 10; ++class_id) {
        const auto* category = InspectionDLL::Internal::FindYoloCategory(class_id);
        if (AssertTrue(category != nullptr, "every YOLO class id should have a definition")) return 1;
        if (AssertTrue(category->name == std::string(expected_names[class_id]),
                       "YOLO class id should map to the expected name")) return 1;
        if (AssertTrue(category->contrast_polarity == expected_polarities[class_id],
                       "YOLO class should use the configured contrast polarity")) return 1;
        if (AssertTrue(category->keep_contrast_below_threshold ==
                           (expected_polarities[class_id] == InspectionDLL::Internal::ContrastPolarity::Dark),
                       "only dark YOLO classes should keep contrast below the threshold")) return 1;
    }
    return 0;
}

int TestPatchCoreAnyYoloIouFiltering() {
    InspectionDLL::Internal::PatchCoreDerived patchcore;
    patchcore.score = 2.1f;
    patchcore.area_ratio = 0.5f;
    patchcore.has_defect = true;
    patchcore.area = 400;
    patchcore.x = 10;
    patchcore.y = 10;
    patchcore.w = 20;
    patchcore.h = 20;

    InspectionDLL::DetectionResult yolo_detail_1;
    yolo_detail_1.name = "BrightStripes";
    yolo_detail_1.score = 0.9f;
    yolo_detail_1.area = 400;
    yolo_detail_1.x = 80.0f;
    yolo_detail_1.y = 10.0f;
    yolo_detail_1.w = 20.0f;
    yolo_detail_1.h = 20.0f;

    InspectionDLL::DetectionResult yolo_detail_2 = yolo_detail_1;
    yolo_detail_2.x = 20.0f;

    InspectionDLL::Internal::YoloDerived yolo;
    yolo.has_detections = true;
    yolo.details = {yolo_detail_1, yolo_detail_2};

    InspectionDLL::Internal::ResultComposeContext context;
    context.patchcore_yolo_iou_threshold = 0.3f;
    context.draw_filtered_defects = true;
    InspectionDLL::InferenceResult output;
    const cv::Mat gray(128, 128, CV_8U, cv::Scalar(128));
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);

    if (AssertTrue(output.result == "NG", "IoU filtering should not change the NG decision")) return 1;
    if (AssertTrue(output.patchcore_score == patchcore.score,
                    "IoU filtering should preserve the PatchCore score")) return 1;
    if (AssertTrue(output.details.size() == 2 &&
                   output.details[0].name == "BrightStripes" &&
                   output.details[1].name == "BrightStripes",
                   "one YOLO IoU above the threshold should remove PatchCore details")) return 1;
    if (AssertTrue(output.filtered_details.size() == 1 &&
                       output.filtered_details[0].source == "PatchCore" &&
                       output.filtered_details[0].reason == "yolo_iou",
                   "removed PatchCore details should be available for diagnostic drawing")) return 1;

    context.patchcore_yolo_iou_threshold = 0.34f;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.size() == 3 && output.details[0].name == "Abnormal",
                   "all YOLO IoUs at or below the threshold should preserve PatchCore details")) return 1;

    context.patchcore_yolo_iou_threshold = 1.0f;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.size() == 3 && output.details[0].name == "Abnormal",
                   "an IoU threshold of one should preserve PatchCore details")) return 1;

    context.patchcore_yolo_iou_threshold = 0.0f;
    yolo.details = {yolo_detail_1, yolo_detail_2};
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.size() == 2 && output.details[0].name == "BrightStripes",
                   "a non-overlapping YOLO detail must not cancel another overlapping detail")) return 1;

    yolo.has_detections = false;
    yolo.details.clear();
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.size() == 1 && output.details[0].name == "Abnormal",
                   "no YOLO details should always preserve PatchCore details")) return 1;

    yolo.has_detections = true;
    yolo.details = {yolo_detail_2};
    context.patchcore_yolo_iou_threshold = 0.3f;
    context.aa_filter.enable = true;
    context.aa_filter.categories = {"BrightStripes"};
    context.aa_filter.center_y_min = 0.0f;
    context.aa_filter.center_y_max = 128.0f;
    context.aa_filter.min_width_height_ratio = 0.5f;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.empty() && output.result == "OK",
                   "AA-filtered YOLO should first suppress overlapping PatchCore and then yield OK")) return 1;
    if (AssertTrue(output.filtered_details.size() == 2 &&
                       output.filtered_details[0].source == "PatchCore" &&
                       output.filtered_details[1].source == "YOLO" &&
                       output.filtered_details[1].reason == "AA",
                   "IoU- and AA-filtered details should both be retained for drawing")) return 1;

    context.draw_filtered_defect_source = InspectionConfig::FilteredDefectSource::Yolo;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.filtered_details.size() == 1 &&
                       output.filtered_details[0].source == "YOLO",
                   "YOLO source selection should hide filtered PatchCore details")) return 1;

    context.draw_filtered_defect_source = InspectionConfig::FilteredDefectSource::PatchCore;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.filtered_details.size() == 1 &&
                       output.filtered_details[0].source == "PatchCore",
                   "PatchCore source selection should hide filtered YOLO details")) return 1;

    auto& size_filter = context.filtered_defect_size_filter;
    size_filter.enable = true;
    for (const auto& limits : {cv::Size2f(20.0f, 21.0f), cv::Size2f(21.0f, 20.0f)}) {
        size_filter.max_width = limits.width;
        size_filter.max_height = limits.height;
        InspectionDLL::Internal::ComposeOutputWithDefectFilter(
            patchcore, yolo, gray.size(), gray, gray, output, context);
        if (AssertTrue(output.filtered_details.empty() && output.details.empty() &&
                           output.result == "OK",
                       "a filtered box must be strictly below both display limits")) return 1;
    }
    size_filter.max_width = 21.0f;
    size_filter.max_height = 21.0f;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.filtered_details.size() == 1 &&
                       output.filtered_details[0].source == "PatchCore",
                   "filtered drawing should require both source and size to match")) return 1;

    context.draw_filtered_defect_categories = {"brightstripes", "Stain"};
    context.category_name_mapping["brightstripes"] = "Abnormal";
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.filtered_details.empty(),
                   "a matching category should still require a matching source")) return 1;

    context.draw_filtered_defect_source = InspectionConfig::FilteredDefectSource::All;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.filtered_details.size() == 1 &&
                       output.filtered_details[0].source == "YOLO" &&
                       output.filtered_details[0].detail.name == "Abnormal",
                   "filtered categories should match the original name before display mapping")) return 1;

    size_filter.max_height = 20.0f;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.filtered_details.empty() && output.details.empty() &&
                       output.result == "OK",
                   "a matching category should still require both size limits to pass")) return 1;

    context.draw_filtered_defect_categories.clear();
    context.category_name_mapping.erase("brightstripes");
    size_filter.enable = false;

    context.draw_filtered_defect_source = InspectionConfig::FilteredDefectSource::All;

    context.aa_filter.enable = false;
    context.iqt_filter.enable = true;
    context.iqt_filter.categories = {"BrightStripes"};
    context.iqt_filter.center_y_min = 0.0f;
    context.iqt_filter.center_y_max = 128.0f;
    context.iqt_filter.min_width_height_ratio = 0.5f;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.empty() && output.result == "OK",
                   "IQT-filtered YOLO should first suppress overlapping PatchCore and then yield OK")) return 1;
    if (AssertTrue(output.filtered_details.size() == 2 &&
                       output.filtered_details[1].reason == "IQT",
                   "IQT-filtered YOLO details should be retained for drawing")) return 1;
    return 0;
}

int TestAaYoloFilterRules() {
    auto MakeDetail = [](const std::string& name, float x, float y, float width, float height) {
        InspectionDLL::DetectionResult detail;
        detail.name = name;
        detail.x = x;
        detail.y = y;
        detail.w = width;
        detail.h = height;
        return detail;
    };

    std::vector<InspectionDLL::DetectionResult> details = {
        MakeDetail("Stain", 0.0f, 645.0f, 121.0f, 40.0f),
        MakeDetail("Stain", 0.0f, 680.0f, 60.0f, 20.0f),
        MakeDetail("Stain", 0.0f, 700.0f, 121.0f, 40.0f),
        MakeDetail("BrightStripes", 0.0f, 680.0f, 80.0f, 20.0f)
    };

    InspectionConfig::AaFilterConfig config;
    InspectionDLL::Internal::ApplyAaYoloFilter(details, config);
    if (AssertTrue(details.size() == 4, "disabled AA filter should preserve all details")) return 1;

    config.enable = true;
    config.categories = {"stain"};
    InspectionDLL::Internal::ApplyAaYoloFilter(details, config);
    if (AssertTrue(details.size() == 3,
                   "AA filter should remove only matching category, Y range, and ratio details")) return 1;
    if (AssertTrue(details[0].name == "Stain" && details[0].w == 60.0f,
                   "ratio equal to the threshold should be preserved")) return 1;
    if (AssertTrue(details[1].name == "Stain" && details[1].y == 700.0f,
                   "center Y above the configured range should be preserved")) return 1;
    if (AssertTrue(details[2].name == "BrightStripes",
                   "categories outside the configured list should be preserved")) return 1;

    std::vector<InspectionDLL::DetectionResult> width_details = {
        MakeDetail("Stain", 0.0f, 680.0f, 101.0f, 40.0f),
        MakeDetail("Stain", 0.0f, 680.0f, 100.0f, 40.0f),
        MakeDetail("Stain", 0.0f, 720.0f, 101.0f, 40.0f)
    };
    config.max_width = 100.0f;
    InspectionDLL::Internal::ApplyAaYoloFilter(width_details, config);
    if (AssertTrue(width_details.size() == 2,
                   "AA should filter a matching bottom-band detail that exceeds max width")) return 1;
    if (AssertTrue(width_details[0].w == 100.0f,
                   "AA should preserve a width equal to its threshold")) return 1;
    if (AssertTrue(width_details[1].y == 720.0f,
                   "AA width filtering should still require the configured center Y range")) return 1;

    std::vector<InspectionDLL::DetectionResult> position_details = {
        MakeDetail("Stain", 454.22f, 304.30f, 170.52f, 211.39f),
        MakeDetail("Stain", 429.0f, 304.30f, 170.52f, 211.39f),
        MakeDetail("BrightStripes", 454.22f, 304.30f, 170.52f, 211.39f)
    };
    config = {};
    config.position_filter_enable = true;
    config.position_categories = {"stain"};
    InspectionDLL::Internal::ApplyAaYoloFilter(position_details, config);
    if (AssertTrue(position_details.size() == 2,
                   "AA position filter should remove only details matching every configured range")) return 1;
    if (AssertTrue(position_details[0].name == "Stain" && position_details[0].x == 429.0f,
                   "a detail outside the left-coordinate range should be preserved")) return 1;
    if (AssertTrue(position_details[1].name == "BrightStripes",
                   "AA position filter should preserve categories outside its list")) return 1;

    std::vector<InspectionDLL::DetectionResult> location_details = {
        MakeDetail("Stain", 10.0f, 20.0f, 20.0f, 10.0f),
        MakeDetail("Stain", 10.0f, 20.0f, 20.0f, 10.0f),
        MakeDetail("BrightStripes", 90.0f, 100.0f, 20.0f, 40.0f),
        MakeDetail("BrightStripes", 90.0f, 100.0f, 20.0f, 40.0f)
    };
    location_details[0].contrast = 0.5f;
    location_details[0].area = 100;
    location_details[1].contrast = 0.7f;
    location_details[1].area = 100;
    location_details[2].contrast = 1.5f;
    location_details[2].area = 300;
    location_details[3].contrast = 1.5f;
    location_details[3].area = 301;

    config = {};
    auto& location_1 = config.location_filter_1;
    location_1.enable = true;
    location_1.categories = {"stain"};
    location_1.center_x_min = 19.0f;
    location_1.center_x_max = 21.0f;
    location_1.center_y_min = 24.0f;
    location_1.center_y_max = 26.0f;
    location_1.width_min = 19.0f;
    location_1.width_max = 21.0f;
    location_1.height_min = 9.0f;
    location_1.height_max = 11.0f;
    location_1.contrast_min = 0.4f;
    location_1.contrast_max = 0.6f;
    location_1.area_min = 90;
    location_1.area_max = 110;

    auto& location_2 = config.location_filter_2;
    location_2.enable = true;
    location_2.categories = {"BrightStripes"};
    location_2.center_x_min = 100.0f;
    location_2.center_x_max = 100.0f;
    location_2.center_y_min = 120.0f;
    location_2.center_y_max = 120.0f;
    location_2.width_min = 20.0f;
    location_2.width_max = 20.0f;
    location_2.height_min = 40.0f;
    location_2.height_max = 40.0f;
    location_2.contrast_min = 1.5f;
    location_2.contrast_max = 1.5f;
    location_2.area_min = 300;
    location_2.area_max = 300;

    InspectionDLL::Internal::ApplyAaYoloFilter(location_details, config);
    if (AssertTrue(location_details.size() == 2,
                   "two AA location filters should independently remove only all-range matches")) return 1;
    if (AssertTrue(location_details[0].name == "Stain" && location_details[0].contrast == 0.7f,
                   "AA location filtering should require the configured contrast range")) return 1;
    if (AssertTrue(location_details[1].name == "BrightStripes" && location_details[1].area == 301,
                   "AA location filtering should require the configured area range")) return 1;

    cv::Mat black_spot_image(220, 420, CV_8U, cv::Scalar(180));
    for (int y = 20; y < 200; ++y) {
        uchar* row = black_spot_image.ptr<uchar>(y);
        for (int x = 20; x < 200; ++x) {
            const float dx = static_cast<float>(x - 110) / 42.0f;
            const float dy = static_cast<float>(y - 110) / 55.0f;
            row[x] = static_cast<uchar>(180.0f - 85.0f * std::exp(-0.5f * (dx * dx + dy * dy)));
        }
    }
    std::vector<InspectionDLL::DetectionResult> black_spot_details = {
        MakeDetail("Stain", 20.0f, 20.0f, 180.0f, 180.0f),
        MakeDetail("Stain", 220.0f, 20.0f, 180.0f, 180.0f),
        MakeDetail("Stain", 20.0f, 20.0f, 100.0f, 100.0f)
    };
    black_spot_details[0].area = 12000;
    black_spot_details[1].area = 12000;
    black_spot_details[2].area = 12000;
    config = {};
    config.black_spot_filter_enable = true;
    InspectionDLL::Internal::ApplyAaYoloFilter(
        black_spot_details, config, nullptr, black_spot_image);
    if (AssertTrue(black_spot_details.size() == 2,
                   "AA black-spot filter should remove only a size-qualified radial dark spot")) return 1;
    if (AssertTrue(black_spot_details[0].x == 220.0f,
                   "AA black-spot filter should preserve a flat size-qualified region")) return 1;
    if (AssertTrue(black_spot_details[1].w == 100.0f,
                   "AA black-spot filter should skip appearance work outside the geometry range")) return 1;
    return 0;
}

int TestAaConfigParsing() {
    const std::filesystem::path config_path =
        std::filesystem::temp_directory_path() / "corona_aa_filter_smoke.ini";
    {
        std::ofstream stream(config_path);
        stream << "[yolo]\n"
               << "enabled=0\n"
               << "mask_threshold=0.45\n"
               << "large_box_shrink_enabled=0\n"
               << "large_box_shrink_min_width=201.5\n"
               << "large_box_shrink_min_height=202.5\n"
               << "large_box_shrink_ratio=0.08\n"
               << "[patchcore]\n"
               << "enabled=0\n"
               << "[post]\n"
               << "patchcore_yolo_iou_threshold=0.25\n"
               << "contrast_mode=2\n"
               << "draw_filtered_defects=1\n"
               << "draw_filtered_defect_source=yolo\n"
               << "draw_filtered_defect_categories= Stain, BrightStripes \n"
               << "draw_filtered_defect_size_filter_enabled=1\n"
               << "draw_filtered_defect_max_width=32.5\n"
               << "draw_filtered_defect_max_height=25\n"
               << "[board_zone_filter]\n"
               << "enabled=1\n"
               << "fixed_calibration_enabled=1\n"
               << "fixed_calibration_image_width=100\n"
               << "fixed_calibration_image_height=80\n"
               << "fixed_zonep_corner_0_x=1\n"
               << "fixed_zonep_corner_0_y=2\n"
               << "fixed_zonep_corner_1_x=98\n"
               << "fixed_zonep_corner_1_y=2\n"
               << "fixed_zonep_corner_2_x=98\n"
               << "fixed_zonep_corner_2_y=77\n"
               << "fixed_zonep_corner_3_x=1\n"
               << "fixed_zonep_corner_3_y=77\n"
               << "board_rotation_to_image=-45.5\n"
               << "white_gray_threshold=22\n"
               << "min_zonep_width_ratio=0.77\n"
               << "min_zonep_height_ratio=0.82\n"
               << "fallback_mono_mode=half_image\n"
               << "[AA]\n"
               << "enabled=1\n"
               << "center_y_min=100.5\n"
               << "center_y_max=200.5\n"
               << "min_width_height_ratio=4.5\n"
               << "max_width=90.5\n"
               << "categories= stain, LineArtifacts\n"
               << "position_filter_enabled=1\n"
               << "position_x_min=10.5\n"
               << "position_x_max=20.5\n"
               << "position_y_min=30.5\n"
               << "position_y_max=40.5\n"
               << "position_width_min=50.5\n"
               << "position_width_max=60.5\n"
               << "position_height_min=70.5\n"
               << "position_height_max=80.5\n"
               << "position_categories= stain, BrightStripes\n"
               << "location_filter_1_enabled=1\n"
               << "location_filter_1_categories= stain\n"
               << "location_filter_1_center_x_min=11.5\n"
               << "location_filter_1_center_x_max=12.5\n"
               << "location_filter_1_center_y_min=21.5\n"
               << "location_filter_1_center_y_max=22.5\n"
               << "location_filter_1_width_min=31.5\n"
               << "location_filter_1_width_max=32.5\n"
               << "location_filter_1_height_min=41.5\n"
               << "location_filter_1_height_max=42.5\n"
               << "location_filter_1_contrast_min=0.45\n"
               << "location_filter_1_contrast_max=0.55\n"
               << "location_filter_1_area_min=101\n"
               << "location_filter_1_area_max=202\n"
               << "location_filter_2_enabled=1\n"
               << "location_filter_2_categories= BrightStripes\n"
               << "location_filter_2_center_x_min=51.5\n"
               << "location_filter_2_center_x_max=52.5\n"
               << "location_filter_2_center_y_min=61.5\n"
               << "location_filter_2_center_y_max=62.5\n"
               << "location_filter_2_width_min=71.5\n"
               << "location_filter_2_width_max=72.5\n"
               << "location_filter_2_height_min=81.5\n"
               << "location_filter_2_height_max=82.5\n"
               << "location_filter_2_contrast_min=1.45\n"
               << "location_filter_2_contrast_max=1.55\n"
               << "location_filter_2_area_min=303\n"
               << "location_filter_2_area_max=404\n"
               << "black_spot_filter_enabled=1\n"
               << "black_spot_debug_log_enabled=1\n"
               << "black_spot_width_min=100.5\n"
               << "black_spot_width_max=210.5\n"
               << "black_spot_height_min=110.5\n"
               << "black_spot_height_max=220.5\n"
               << "black_spot_mask_area_min=1234\n"
               << "black_spot_mask_area_max=23456\n"
               << "black_spot_min_center_darkness=13.5\n"
               << "black_spot_min_monotonic_ratio=0.75\n"
               << "black_spot_monotonic_tolerance=2.5\n"
               << "black_spot_max_center_offset_ratio=0.35\n"
               << "black_spot_categories= stain\n"
               << "[IQT]\n"
               << "enabled=1\n"
               << "center_y_min=300.5\n"
               << "center_y_max=400.5\n"
               << "min_width_height_ratio=5.5\n"
               << "max_width=120.5\n"
               << "categories= BrightStripes, stain\n"
               << "[category_mapping]\n"
               << "Stain=SurfaceDefect\n"
               << "BrightStripes=BrightLine\n"
               << "[Stain_config]\n"
               << "traditional_measure_mode=dark\n"
               << "refinement_method=gray_adaptive\n"
               << "refinement_polarity=bright\n"
               << "defect_polarity=auto\n"
               << "contrast_threshold_1=0.8\n"
               << "contrast_threshold_2=0.9\n"
               << "contrast_threshold_3=1.0\n"
               << "contrast_direction=less_equal\n"
               << "confidence_threshold_0=0.4\n"
               << "min_width_0=2\n"
               << "min_height_0=3\n"
               << "min_area_0=12\n"
               << "confidence_threshold_1=0.5\n"
               << "min_width_1=5\n"
               << "min_height_1=6\n"
               << "min_area_1=30\n"
               << "confidence_threshold_2=0.7\n"
               << "min_width_2=10\n"
               << "min_height_2=12\n"
               << "min_area_2=60\n"
               << "confidence_threshold_3=0.8\n"
               << "min_width_3=15\n"
               << "min_height_3=16\n"
               << "min_area_3=100\n"
               << "[BrightStripes_config]\n"
               << "traditional_measure_mode=bright\n"
               << "refinement_method=mask_guided\n"
               << "defect_polarity=bright\n"
               << "[Bright_clusters_config]\n"
               << "refinement_method=hybrid_cascade\n"
               << "defect_polarity=bright\n"
               << "[Decolorization_config]\n"
               << "use_traditional_measure=1\n";
    }

    InspectionConfig::InspectionConfigData config;
    std::string error;
    const bool loaded = InspectionConfig::LoadInspectionConfig(config_path.string(), config, error);
    std::error_code remove_error;
    std::filesystem::remove(config_path, remove_error);

    if (AssertTrue(loaded, "AA config should load: " + error)) return 1;
    if (AssertTrue(config.yolo_mask_threshold == 0.45f,
                   "YOLO mask threshold should be parsed")) return 1;
    if (AssertTrue(!config.yolo_large_box_shrink.enable &&
                       config.yolo_large_box_shrink.min_width == 201.5f &&
                       config.yolo_large_box_shrink.min_height == 202.5f &&
                       config.yolo_large_box_shrink.ratio == 0.08f,
                   "YOLO large-box shrink settings should be parsed")) return 1;
    if (AssertTrue(config.patchcore_yolo_iou_threshold == 0.25f,
                   "PatchCore/YOLO IoU threshold should be parsed")) return 1;
    if (AssertTrue(config.contrast_mode == 2,
                   "contrast calculation mode should be parsed")) return 1;
    if (AssertTrue(config.draw_filtered_defects,
                   "filtered-defect drawing flag should be parsed")) return 1;
    if (AssertTrue(config.draw_filtered_defect_source ==
                       InspectionConfig::FilteredDefectSource::Yolo,
                   "filtered-defect source should be parsed")) return 1;
    if (AssertTrue(config.draw_filtered_defect_categories ==
                       std::vector<std::string>{"Stain", "BrightStripes"},
                   "filtered-defect category list should be split and trimmed")) return 1;
    if (AssertTrue(config.filtered_defect_size_filter.enable &&
                       config.filtered_defect_size_filter.max_width == 32.5f &&
                       config.filtered_defect_size_filter.max_height == 25.0f,
                   "filtered-defect display size settings should be parsed")) return 1;
    if (AssertTrue(config.board_zone_filter.enable &&
                       config.board_zone_filter.fixed_calibration_enable &&
                       config.board_zone_filter.fixed_calibration_image_width == 100 &&
                       config.board_zone_filter.fixed_calibration_image_height == 80 &&
                       config.board_zone_filter.fixed_zonep_corners[0] == 1.0f &&
                       config.board_zone_filter.fixed_zonep_corners[7] == 77.0f &&
                       config.board_zone_filter.board_rotation_to_image == -45.5f &&
                       config.board_zone_filter.white_gray_threshold == 22 &&
                       config.board_zone_filter.min_zonep_width_ratio == 0.77f &&
                       config.board_zone_filter.min_zonep_height_ratio == 0.82f &&
                       config.board_zone_filter.fallback_mono_mode ==
                           InspectionConfig::BoardZoneFallbackMode::HalfImage,
                   "board-zone configuration and fixed calibration should be parsed")) return 1;
    if (AssertTrue(config.aa_filter.enable, "AA config enabled flag should be parsed")) return 1;
    if (AssertTrue(config.aa_filter.center_y_min == 100.5f &&
                   config.aa_filter.center_y_max == 200.5f,
                   "AA center Y range should be parsed")) return 1;
    if (AssertTrue(config.aa_filter.min_width_height_ratio == 4.5f,
                   "AA ratio should be parsed")) return 1;
    if (AssertTrue(config.aa_filter.max_width == 90.5f,
                   "AA maximum width should be parsed")) return 1;
    if (AssertTrue(config.aa_filter.categories.size() == 2 &&
                   config.aa_filter.categories[0] == "stain" &&
                   config.aa_filter.categories[1] == "LineArtifacts",
                   "AA category list should be trimmed and parsed")) return 1;
    if (AssertTrue(config.aa_filter.position_filter_enable,
                   "AA position filter enabled flag should be parsed")) return 1;
    if (AssertTrue(config.aa_filter.position_x_min == 10.5f &&
                   config.aa_filter.position_x_max == 20.5f &&
                   config.aa_filter.position_y_min == 30.5f &&
                   config.aa_filter.position_y_max == 40.5f,
                   "AA position coordinate ranges should be parsed")) return 1;
    if (AssertTrue(config.aa_filter.position_width_min == 50.5f &&
                   config.aa_filter.position_width_max == 60.5f &&
                   config.aa_filter.position_height_min == 70.5f &&
                   config.aa_filter.position_height_max == 80.5f,
                   "AA position size ranges should be parsed")) return 1;
    if (AssertTrue(config.aa_filter.position_categories.size() == 2 &&
                   config.aa_filter.position_categories[0] == "stain" &&
                   config.aa_filter.position_categories[1] == "BrightStripes",
                   "AA position category list should be trimmed and parsed")) return 1;
    const auto& loaded_location_1 = config.aa_filter.location_filter_1;
    if (AssertTrue(loaded_location_1.enable && loaded_location_1.center_x_min == 11.5f &&
                       loaded_location_1.center_x_max == 12.5f &&
                       loaded_location_1.center_y_min == 21.5f &&
                       loaded_location_1.center_y_max == 22.5f &&
                       loaded_location_1.width_min == 31.5f && loaded_location_1.width_max == 32.5f &&
                       loaded_location_1.height_min == 41.5f && loaded_location_1.height_max == 42.5f &&
                       loaded_location_1.contrast_min == 0.45f && loaded_location_1.contrast_max == 0.55f &&
                       loaded_location_1.area_min == 101 && loaded_location_1.area_max == 202,
                   "AA location filter 1 ranges should be parsed")) return 1;
    if (AssertTrue(loaded_location_1.categories.size() == 1 &&
                       loaded_location_1.categories[0] == "stain",
                   "AA location filter 1 categories should be parsed")) return 1;
    const auto& loaded_location_2 = config.aa_filter.location_filter_2;
    if (AssertTrue(loaded_location_2.enable && loaded_location_2.center_x_min == 51.5f &&
                       loaded_location_2.center_x_max == 52.5f &&
                       loaded_location_2.center_y_min == 61.5f &&
                       loaded_location_2.center_y_max == 62.5f &&
                       loaded_location_2.width_min == 71.5f && loaded_location_2.width_max == 72.5f &&
                       loaded_location_2.height_min == 81.5f && loaded_location_2.height_max == 82.5f &&
                       loaded_location_2.contrast_min == 1.45f && loaded_location_2.contrast_max == 1.55f &&
                       loaded_location_2.area_min == 303 && loaded_location_2.area_max == 404,
                   "AA location filter 2 ranges should be parsed")) return 1;
    if (AssertTrue(loaded_location_2.categories.size() == 1 &&
                       loaded_location_2.categories[0] == "BrightStripes",
                   "AA location filter 2 categories should be parsed")) return 1;
    if (AssertTrue(config.aa_filter.black_spot_filter_enable,
                   "AA black-spot filter enabled flag should be parsed")) return 1;
    if (AssertTrue(config.aa_filter.black_spot_debug_log_enable,
                   "AA black-spot debug-log flag should be parsed")) return 1;
    if (AssertTrue(config.aa_filter.black_spot_width_min == 100.5f &&
                   config.aa_filter.black_spot_width_max == 210.5f &&
                   config.aa_filter.black_spot_height_min == 110.5f &&
                   config.aa_filter.black_spot_height_max == 220.5f,
                   "AA black-spot size ranges should be parsed")) return 1;
    if (AssertTrue(config.aa_filter.black_spot_mask_area_min == 1234 &&
                   config.aa_filter.black_spot_mask_area_max == 23456,
                   "AA black-spot mask-area range should be parsed")) return 1;
    if (AssertTrue(config.aa_filter.black_spot_min_center_darkness == 13.5f &&
                   config.aa_filter.black_spot_min_monotonic_ratio == 0.75f &&
                   config.aa_filter.black_spot_monotonic_tolerance == 2.5f &&
                   config.aa_filter.black_spot_max_center_offset_ratio == 0.35f,
                   "AA black-spot appearance thresholds should be parsed")) return 1;
    if (AssertTrue(config.aa_filter.black_spot_categories.size() == 1 &&
                   config.aa_filter.black_spot_categories[0] == "stain",
                   "AA black-spot category list should be parsed")) return 1;
    if (AssertTrue(config.iqt_filter.enable, "IQT config enabled flag should be parsed")) return 1;
    if (AssertTrue(config.iqt_filter.center_y_min == 300.5f &&
                   config.iqt_filter.center_y_max == 400.5f,
                   "IQT center Y range should be parsed independently from AA")) return 1;
    if (AssertTrue(config.iqt_filter.min_width_height_ratio == 5.5f,
                   "IQT ratio should be parsed independently from AA")) return 1;
    if (AssertTrue(config.iqt_filter.max_width == 120.5f,
                   "IQT maximum width should be parsed")) return 1;
    if (AssertTrue(config.iqt_filter.categories.size() == 2 &&
                   config.iqt_filter.categories[0] == "BrightStripes" &&
                   config.iqt_filter.categories[1] == "stain",
                   "IQT category list should be trimmed and parsed")) return 1;
    if (AssertTrue(config.category_filters.size() == 10,
                   "all ten YOLO category filters should be available")) return 1;
    if (AssertTrue(config.category_name_mapping.size() == 2 &&
                   config.category_name_mapping.at("stain") == "SurfaceDefect" &&
                   config.category_name_mapping.at("brightstripes") == "BrightLine",
                   "category output-name mappings should be parsed case-insensitively")) return 1;
    if (AssertTrue(config.category_filters.at("Stain").traditional_measure_mode ==
                       InspectionConfig::TraditionalMeasureMode::Dark,
                    "Stain dark refinement should be configuration-driven")) return 1;
    const auto& stain_filter = config.category_filters.at("Stain");
    if (AssertTrue(stain_filter.refinement_method ==
                       InspectionConfig::DefectRefinementMethod::GrayAdaptive &&
                       stain_filter.defect_polarity == InspectionConfig::DefectPolarity::Auto,
                   "defect_polarity should override the legacy polarity")) return 1;
    if (AssertTrue(stain_filter.contrast_threshold_1 == 0.8f &&
                       stain_filter.contrast_threshold_2 == 0.9f &&
                       stain_filter.contrast_threshold_3 == 1.0f &&
                       stain_filter.contrast_direction ==
                           InspectionConfig::ContrastFilterDirection::LessEqual &&
                       stain_filter.confidence_threshold_0 == 0.4f &&
                       stain_filter.min_width_0 == 2 && stain_filter.min_height_0 == 3 &&
                       stain_filter.min_area_0 == 12 &&
                       stain_filter.confidence_threshold_1 == 0.5f &&
                       stain_filter.min_width_1 == 5 && stain_filter.min_height_1 == 6 &&
                       stain_filter.min_area_1 == 30 &&
                       stain_filter.confidence_threshold_2 == 0.7f &&
                       stain_filter.min_width_2 == 10 && stain_filter.min_height_2 == 12 &&
                       stain_filter.min_area_2 == 60 &&
                       stain_filter.confidence_threshold_3 == 0.8f &&
                       stain_filter.min_width_3 == 15 && stain_filter.min_height_3 == 16 &&
                       stain_filter.min_area_3 == 100,
                   "four-tier Stain contrast and geometry settings should be parsed")) return 1;
    if (AssertTrue(config.category_filters.at("BrightStripes").traditional_measure_mode ==
                       InspectionConfig::TraditionalMeasureMode::Bright,
                    "bright refinement should be configuration-driven")) return 1;
    if (AssertTrue(config.category_filters.at("BrightStripes").refinement_method ==
                       InspectionConfig::DefectRefinementMethod::MaskGuided &&
                       config.category_filters.at("BrightStripes").defect_polarity ==
                       InspectionConfig::DefectPolarity::Bright,
                   "mask-guided refinement method and unified polarity should be parsed")) return 1;
    if (AssertTrue(config.category_filters.at("Bright_clusters").refinement_method ==
                       InspectionConfig::DefectRefinementMethod::HybridCascade &&
                       config.category_filters.at("Bright_clusters").defect_polarity ==
                       InspectionConfig::DefectPolarity::Bright,
                   "hybrid-cascade refinement method should be parsed")) return 1;
    if (AssertTrue(config.category_filters.at("Decolorization").traditional_measure_mode ==
                       InspectionConfig::TraditionalMeasureMode::Dark,
                    "legacy traditional measurement should map to dark refinement")) return 1;
    if (AssertTrue(config.category_filters.at("Decolorization").refinement_method ==
                       InspectionConfig::DefectRefinementMethod::GrayAdaptive &&
                       config.category_filters.at("Decolorization").defect_polarity ==
                       InspectionConfig::DefectPolarity::Dark,
                   "legacy boolean should map to gray-adaptive dark refinement")) return 1;
    if (AssertTrue(config.category_filters.at("Glue_overflow").traditional_measure_mode ==
                       InspectionConfig::TraditionalMeasureMode::None,
                    "other categories should not enable refinement by default")) return 1;
    return 0;
}

int TestResultCategoryMapping() {
    InspectionConfig::CategoryNameMap mapping = {
        {"stain", "SurfaceDefect"},
        {"abnormal", "GenericDefect"},
        {"stripe_horizontal", "Abnormal"},
        {"stripe_vertical", "Abnormal"},
    };
    InspectionDLL::DetectionResult stain;
    stain.name = "Stain";
    InspectionDLL::DetectionResult unchanged;
    unchanged.name = "BrightStripes";
    InspectionDLL::DetectionResult horizontal_stripe;
    horizontal_stripe.name = "Stripe_horizontal";
    InspectionDLL::DetectionResult vertical_stripe;
    vertical_stripe.name = "Stripe_vertical";
    std::vector<InspectionDLL::DetectionResult> details = {
        stain, unchanged, horizontal_stripe, vertical_stripe};

    InspectionDLL::Internal::ApplyResultCategoryMapping(details, mapping);
    if (AssertTrue(details[0].name == "SurfaceDefect",
                   "configured result category should be renamed")) return 1;
    if (AssertTrue(details[1].name == "BrightStripes",
                   "unconfigured result category should retain its internal name")) return 1;
    if (AssertTrue(details[2].name == "Abnormal" && details[3].name == "Abnormal",
                   "new stripe categories should map to Abnormal")) return 1;

    InspectionDLL::Internal::PatchCoreDerived patchcore;
    InspectionDLL::Internal::YoloDerived yolo;
    yolo.details = {stain};
    InspectionDLL::Internal::ResultComposeContext context;
    context.category_name_mapping = mapping;
    InspectionDLL::InferenceResult output;
    const cv::Mat gray(32, 32, CV_8U, cv::Scalar(128));
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.size() == 1 &&
                   output.details[0].name == "SurfaceDefect",
                   "category mapping should be applied to the final composed output")) return 1;
    return 0;
}

int TestGlobalFovContrastExcludesBlackFrame() {
    cv::Mat gray(100, 100, CV_8U, cv::Scalar(0));
    gray(cv::Rect(20, 20, 60, 60)).setTo(100);
    const cv::Rect defect_rect(40, 40, 20, 20);
    cv::Mat mask = cv::Mat::zeros(gray.size(), CV_8U);
    mask(defect_rect).setTo(255);

    gray(defect_rect).setTo(50);
    const float dark_ratio = InspectionDLL::Internal::CalculateContrastRatioByMode(
        gray, mask, defect_rect.x, defect_rect.y, defect_rect.width, defect_rect.height,
        InspectionDLL::Internal::ContrastPolarity::Dark,
        InspectionDLL::Internal::ContrastCalculationMode::GlobalFovMedian);
    if (AssertTrue(std::abs(dark_ratio - 0.5f) < 1e-5f,
                   "global FOV mode should return the absolute dark deviation from background")) return 1;

    gray(defect_rect).setTo(150);
    const float bright_ratio = InspectionDLL::Internal::CalculateContrastRatioByMode(
        gray, mask, defect_rect.x, defect_rect.y, defect_rect.width, defect_rect.height,
        InspectionDLL::Internal::ContrastPolarity::Bright,
        InspectionDLL::Internal::ContrastCalculationMode::GlobalFovMedian);
    if (AssertTrue(std::abs(bright_ratio - 0.5f) < 1e-5f,
                   "global FOV mode should return the absolute bright deviation from background")) return 1;
    return 0;
}

int TestAdaptiveContrastUsesExpandedLocalBackground() {
    cv::Mat gray(80, 80, CV_8U);
    for (int y = 0; y < gray.rows; ++y) {
        uchar* row = gray.ptr<uchar>(y);
        for (int x = 0; x < gray.cols; ++x) {
            row[x] = static_cast<uchar>(80 + x / 2 + y / 4);
        }
    }

    const cv::Rect defect_rect(38, 39, 4, 3);
    cv::Mat mask(gray.size(), CV_8U, cv::Scalar(0));
    mask(defect_rect).setTo(255);
    gray(defect_rect).setTo(70);
    const float center_ratio = InspectionDLL::Internal::CalculateContrastRatioAdaptive(
        gray, mask, defect_rect.x, defect_rect.y, defect_rect.width, defect_rect.height,
        InspectionDLL::Internal::ContrastPolarity::Dark);
    if (AssertTrue(InspectionDLL::Internal::IsContrastRatioValid(center_ratio) &&
                       center_ratio > 0.55f && center_ratio < 0.80f,
                   "expanded adaptive background should recover a dark defect on a gradient")) return 1;

    const cv::Rect edge_rect(1, 2, 4, 3);
    mask.setTo(0);
    mask(edge_rect).setTo(255);
    gray(edge_rect).setTo(55);
    const float edge_ratio = InspectionDLL::Internal::CalculateContrastRatioAdaptive(
        gray, mask, edge_rect.x, edge_rect.y, edge_rect.width, edge_rect.height,
        InspectionDLL::Internal::ContrastPolarity::Dark);
    if (AssertTrue(InspectionDLL::Internal::IsContrastRatioValid(edge_ratio) &&
                       edge_ratio > 0.50f && edge_ratio < 0.85f,
                   "adaptive ring expansion should retain enough background near an image edge")) return 1;
    return 0;
}

int TestIqtYoloFilterRules() {
    auto MakeDetail = [](const std::string& name, float y, float width, float height) {
        InspectionDLL::DetectionResult detail;
        detail.name = name;
        detail.y = y;
        detail.w = width;
        detail.h = height;
        return detail;
    };

    std::vector<InspectionDLL::DetectionResult> details = {
        MakeDetail("Stain", 285.0f, 81.0f, 20.0f),
        MakeDetail("Stain", 285.0f, 80.0f, 20.0f),
        MakeDetail("Stain", 285.0f, 101.0f, 40.0f),
        MakeDetail("Stain", 285.0f, 100.0f, 40.0f),
        MakeDetail("Stain", 385.0f, 81.0f, 20.0f),
        MakeDetail("BrightStripes", 285.0f, 81.0f, 20.0f)
    };

    InspectionConfig::IqtFilterConfig config;
    config.enable = true;
    config.center_y_min = 290.0f;
    config.center_y_max = 310.0f;
    config.min_width_height_ratio = 4.0f;
    config.max_width = 100.0f;
    config.categories = {"stain"};
    InspectionDLL::Internal::ApplyIqtYoloFilter(details, config);

    if (AssertTrue(details.size() == 4,
                   "IQT should filter matching details that exceed either ratio or width")) return 1;
    if (AssertTrue(details[0].w == 80.0f,
                   "IQT should preserve a ratio equal to its threshold")) return 1;
    if (AssertTrue(details[1].w == 100.0f,
                   "IQT should preserve a width equal to its threshold")) return 1;
    if (AssertTrue(details[2].y == 385.0f,
                   "IQT should preserve a center Y outside its configured range")) return 1;
    if (AssertTrue(details[3].name == "BrightStripes",
                   "IQT should preserve categories outside its list")) return 1;
    return 0;
}

int TestContrastThresholdUsesCategoryDirection() {
    InspectionDLL::DetectionResult yolo_detail;
    yolo_detail.name = "Stain";
    yolo_detail.score = 0.9f;
    yolo_detail.contrast = 0.7f;
    yolo_detail.area = 25;
    yolo_detail.w = 5.0f;
    yolo_detail.h = 5.0f;

    InspectionDLL::Internal::YoloDerived yolo;
    yolo.has_detections = true;
    yolo.details.push_back(yolo_detail);

    InspectionDLL::Internal::PatchCoreDerived patchcore;
    InspectionDLL::Internal::ResultComposeContext context;
    context.category_filters["Stain"].contrast_threshold = 0.8f;

    InspectionDLL::InferenceResult output;
    const cv::Mat gray(32, 32, CV_8U, cv::Scalar(128));
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.size() == 1,
                   "Stain contrast below the threshold should be preserved")) return 1;

    yolo.details[0].contrast = 0.8f;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.empty(),
                   "Stain contrast equal to the threshold should be filtered")) return 1;

    yolo.details[0].contrast = 0.9f;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.empty(),
                   "Stain contrast above the threshold should be filtered")) return 1;

    yolo.details[0].name = "BrightStripes";
    yolo.details[0].contrast = 0.7f;
    context.category_filters["BrightStripes"].contrast_threshold = 0.8f;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.empty(),
                   "BrightStripes contrast below the threshold should be filtered")) return 1;

    yolo.details[0].contrast = 0.8f;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.size() == 1,
                   "BrightStripes contrast equal to the threshold should be preserved")) return 1;

    yolo.details[0].name = "LineArtifacts";
    yolo.details[0].contrast = 0.9f;
    context.category_filters["LineArtifacts"].contrast_threshold = 0.8f;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.size() == 1,
                   "LineArtifacts contrast above the threshold should be preserved")) return 1;

    context.category_filters["LineArtifacts"].contrast_threshold = 0.0f;
    yolo.details[0].contrast = 0.1f;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.size() == 1,
                   "zero contrast threshold should disable contrast filtering")) return 1;

    yolo = {};
    patchcore.score = 2.1f;
    patchcore.area_ratio = 0.5f;
    patchcore.has_defect = true;
    patchcore.area = 100;
    patchcore.w = 10;
    patchcore.h = 10;
    patchcore.contrast = 0.7f;
    context.abnormal_filter.contrast_threshold = 0.8f;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.empty(),
                   "PatchCore contrast below the threshold should be filtered")) return 1;

    patchcore.contrast = 0.8f;
    InspectionDLL::Internal::ComposeOutputWithDefectFilter(
        patchcore, yolo, gray.size(), gray, gray, output, context);
    if (AssertTrue(output.details.size() == 1 && output.details[0].name == "Abnormal",
                   "PatchCore contrast equal to the threshold should be preserved")) return 1;
    return 0;
}

int TestTieredYoloContrastAndSizeFiltering() {
    InspectionDLL::DetectionResult detail;
    detail.name = "Stain";
    detail.score = 0.9f;
    detail.contrast = 0.8f;
    detail.area = 25;
    detail.w = 2.0f;
    detail.h = 2.0f;

    InspectionDLL::Internal::YoloDerived yolo;
    yolo.has_detections = true;
    yolo.details.push_back(detail);
    InspectionDLL::Internal::PatchCoreDerived patchcore;
    InspectionDLL::Internal::ResultComposeContext context;
    auto& filter = context.category_filters["Stain"];
    filter.contrast_threshold_1 = 0.8f;
    filter.contrast_threshold_2 = 0.9f;
    filter.contrast_threshold_3 = 1.0f;
    filter.contrast_direction = InspectionConfig::ContrastFilterDirection::LessEqual;
    filter.confidence_threshold_0 = 0.4f;
    filter.min_width_0 = 3;
    filter.min_height_0 = 4;
    filter.min_area_0 = 12;
    filter.confidence_threshold_1 = 0.5f;
    filter.min_width_1 = 5;
    filter.min_height_1 = 6;
    filter.min_area_1 = 30;
    filter.confidence_threshold_2 = 0.7f;
    filter.min_width_2 = 10;
    filter.min_height_2 = 12;
    filter.min_area_2 = 60;
    filter.confidence_threshold_3 = 0.8f;
    filter.min_width_3 = 15;
    filter.min_height_3 = 16;
    filter.min_area_3 = 100;

    InspectionDLL::InferenceResult output;
    const cv::Mat gray(32, 32, CV_8U, cv::Scalar(128));
    auto compose = [&]() {
        InspectionDLL::Internal::ComposeOutputWithDefectFilter(
            patchcore, yolo, gray.size(), gray, gray, output, context);
    };

    compose();
    if (AssertTrue(output.details.empty(),
                   "contrast <= threshold 1 should use dark strong-band group 0")) return 1;
    yolo.details[0].w = 3.0f;
    yolo.details[0].h = 4.0f;
    yolo.details[0].area = 12;
    yolo.details[0].score = 0.39f;
    compose();
    if (AssertTrue(output.details.empty(),
                   "dark strong band should use confidence threshold 0")) return 1;
    yolo.details[0].score = 0.4f;
    compose();
    if (AssertTrue(output.details.size() == 1,
                   "dark strong band should include all group 0 boundaries")) return 1;
    yolo.details[0].contrast = 0.9f;
    compose();
    if (AssertTrue(output.details.empty(),
                   "middle contrast band should use size group 1")) return 1;
    yolo.details[0].w = 5.0f;
    yolo.details[0].h = 6.0f;
    compose();
    if (AssertTrue(output.details.empty(),
                   "middle contrast band should also use area group 1")) return 1;
    yolo.details[0].area = 30;
    yolo.details[0].score = 0.49f;
    compose();
    if (AssertTrue(output.details.empty(),
                   "middle contrast band should use confidence threshold 1")) return 1;
    yolo.details[0].score = 0.5f;
    compose();
    if (AssertTrue(output.details.size() == 1,
                   "middle contrast band should include all group 1 boundaries")) return 1;
    yolo.details[0].contrast = 0.95f;
    yolo.details[0].score = 0.9f;
    compose();
    if (AssertTrue(output.details.empty(),
                   "contrast above threshold 2 should use size group 2")) return 1;
    yolo.details[0].w = 10.0f;
    yolo.details[0].h = 12.0f;
    compose();
    if (AssertTrue(output.details.empty(),
                   "high contrast band should also use area group 2")) return 1;
    yolo.details[0].area = 60;
    yolo.details[0].score = 0.69f;
    compose();
    if (AssertTrue(output.details.empty(),
                   "high contrast band should use confidence threshold 2")) return 1;
    yolo.details[0].score = 0.7f;
    compose();
    if (AssertTrue(output.details.size() == 1,
                   "high contrast band should include all group 2 boundaries")) return 1;
    yolo.details[0].contrast = 1.0f;
    compose();
    if (AssertTrue(output.details.size() == 1,
                   "Stain contrast equal to threshold 3 should remain in group 2")) return 1;
    yolo.details[0].contrast = 1.05f;
    compose();
    if (AssertTrue(output.details.empty(),
                   "Stain contrast above threshold 3 should use size group 3")) return 1;
    yolo.details[0].w = 15.0f;
    yolo.details[0].h = 16.0f;
    yolo.details[0].area = 100;
    yolo.details[0].score = 0.79f;
    compose();
    if (AssertTrue(output.details.empty(),
                   "Stain fourth band should use confidence threshold 3")) return 1;
    yolo.details[0].score = 0.8f;
    compose();
    if (AssertTrue(output.details.size() == 1,
                   "Stain fourth band should include all group 3 boundaries")) return 1;

    detail.name = "BrightStripes";
    detail.contrast = 1.2f;
    detail.w = 2.0f;
    detail.h = 2.0f;
    yolo.details[0] = detail;
    auto& bright_filter = context.category_filters["BrightStripes"];
    bright_filter.contrast_threshold_1 = 1.1f;
    bright_filter.contrast_threshold_2 = 1.2f;
    bright_filter.contrast_direction = InspectionConfig::ContrastFilterDirection::GreaterEqual;
    bright_filter.confidence_threshold_0 = 0.4f;
    bright_filter.min_width_0 = 3;
    bright_filter.min_height_0 = 4;
    bright_filter.min_area_0 = 12;
    bright_filter.confidence_threshold_1 = 0.5f;
    bright_filter.min_width_1 = 5;
    bright_filter.min_height_1 = 6;
    bright_filter.min_area_1 = 30;
    bright_filter.confidence_threshold_2 = 0.7f;
    bright_filter.min_width_2 = 10;
    bright_filter.min_height_2 = 12;
    bright_filter.min_area_2 = 60;
    compose();
    if (AssertTrue(output.details.empty(),
                   "bright-polarity contrast >= threshold 2 should use high group 2")) return 1;
    yolo.details[0].w = 10.0f;
    yolo.details[0].h = 12.0f;
    yolo.details[0].area = 60;
    yolo.details[0].score = 0.69f;
    compose();
    if (AssertTrue(output.details.empty(),
                   "bright high band should use confidence threshold 2")) return 1;
    yolo.details[0].score = 0.7f;
    compose();
    if (AssertTrue(output.details.size() == 1,
                   "bright high band should include all group 2 boundaries")) return 1;
    yolo.details[0].contrast = 1.1f;
    yolo.details[0].w = 5.0f;
    yolo.details[0].h = 6.0f;
    yolo.details[0].area = 30;
    yolo.details[0].score = 0.49f;
    compose();
    if (AssertTrue(output.details.empty(),
                   "bright-polarity middle band should use confidence group 1")) return 1;
    yolo.details[0].score = 0.5f;
    compose();
    if (AssertTrue(output.details.size() == 1,
                   "bright middle band should include all group 1 boundaries")) return 1;
    yolo.details[0].contrast = 1.0f;
    yolo.details[0].w = 2.0f;
    yolo.details[0].h = 2.0f;
    yolo.details[0].area = 12;
    yolo.details[0].score = 0.9f;
    compose();
    if (AssertTrue(output.details.empty(),
                   "bright low band should use size group 0")) return 1;
    yolo.details[0].w = 3.0f;
    yolo.details[0].h = 4.0f;
    yolo.details[0].score = 0.39f;
    compose();
    if (AssertTrue(output.details.empty(),
                   "bright low band should use confidence threshold 0")) return 1;
    yolo.details[0].score = 0.4f;
    compose();
    if (AssertTrue(output.details.size() == 1,
                   "bright low band should include all group 0 boundaries")) return 1;

    bright_filter.contrast_threshold_1 = 0.0f;
    bright_filter.contrast_threshold_2 = 0.0f;
    bright_filter.confidence_threshold_1 = 0.99f;
    bright_filter.confidence_threshold_2 = 0.99f;
    bright_filter.confidence_threshold = 0.8f;
    yolo.details[0].score = 0.79f;
    compose();
    if (AssertTrue(output.details.empty(),
                   "base confidence threshold should remain active when tiering is disabled")) return 1;
    yolo.details[0].score = 0.8f;
    compose();
    if (AssertTrue(output.details.size() == 1,
                   "tier confidence thresholds should be ignored when tiering is disabled")) return 1;
    return 0;
}

}  // namespace

int main() {
    if (TestOverlayTextFit()) return 1;
    if (TestFloatOverlayFileIs8Bit()) return 1;
    if (TestFilteredOverlayUsesGreenAndDetectionLabels()) return 1;
    if (TestConfigDefaults()) return 1;
    if (TestBoardZoneGeometryAndFinalFilter()) return 1;
    if (TestBrightDefectRefinement()) return 1;
    if (TestMaskGuidedDefectRefinement()) return 1;
    if (TestGrayAdaptiveV2UsesMaskAsSoftPrior()) return 1;
    if (TestHybridCascadeFallsBackToGrayAdaptive()) return 1;
    if (TestAaYoloFilterRules()) return 1;
    if (TestIqtYoloFilterRules()) return 1;
    if (TestAaConfigParsing()) return 1;
    if (TestResultCategoryMapping()) return 1;
    if (TestContrastThresholdUsesCategoryDirection()) return 1;
    if (TestTieredYoloContrastAndSizeFiltering()) return 1;
    if (TestPatchCoreAnyYoloIouFiltering()) return 1;
    if (TestAllYoloClassMappingsAndPolarities()) return 1;
    if (TestYoloPostprocessReusesBinaryMask()) return 1;
    if (TestGlobalFovContrastExcludesBlackFrame()) return 1;
    if (TestAdaptiveContrastUsesExpandedLocalBackground()) return 1;
    if (TestDefectBoxExpansionClipsToImage()) return 1;
    if (TestLoggerLevelQuery()) return 1;
    if (TestCombinedInferencePreprocessingMatchesLegacyPath()) return 1;
    std::cout << "[PASS] smoke_tests" << std::endl;
    return 0;
}
