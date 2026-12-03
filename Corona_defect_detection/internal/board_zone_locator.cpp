#include "board_zone_locator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include <opencv2/imgproc.hpp>

namespace InspectionDLL::Internal {
namespace {

constexpr double kDegreesToRadians = CV_PI / 180.0;

std::vector<cv::Point2f> OrderQuad(const std::vector<cv::Point2f>& points) {
    if (points.size() != 4) return {};
    std::vector<cv::Point2f> ordered(4);
    auto min_sum = std::min_element(points.begin(), points.end(), [](const auto& a, const auto& b) {
        return a.x + a.y < b.x + b.y;
    });
    auto max_sum = std::max_element(points.begin(), points.end(), [](const auto& a, const auto& b) {
        return a.x + a.y < b.x + b.y;
    });
    auto min_diff = std::min_element(points.begin(), points.end(), [](const auto& a, const auto& b) {
        return a.y - a.x < b.y - b.x;
    });
    auto max_diff = std::max_element(points.begin(), points.end(), [](const auto& a, const auto& b) {
        return a.y - a.x < b.y - b.x;
    });
    ordered[0] = *min_sum;   // TL
    ordered[1] = *min_diff;  // TR
    ordered[2] = *max_sum;   // BR
    ordered[3] = *max_diff;  // BL
    return ordered;
}

cv::Point2f AngleToBoardPixel(
    float angle_x_deg,
    float angle_y_deg,
    const InspectionConfig::BoardZoneFilterConfig& config) {
    const double pitch_mm = static_cast<double>(config.pixel_size_um) * 0.001;
    const double x = static_cast<double>(config.board_width_px) * 0.5 +
        static_cast<double>(config.efl_mm) *
            std::tan(static_cast<double>(angle_x_deg) * kDegreesToRadians) / pitch_mm;
    const double y = static_cast<double>(config.board_height_px) * 0.5 +
        static_cast<double>(config.efl_mm) *
            std::tan(static_cast<double>(angle_y_deg) * kDegreesToRadians) / pitch_mm;
    return cv::Point2f(static_cast<float>(x), static_cast<float>(y));
}

std::vector<cv::Point2f> CalculateRotatedZoneCorners(
    const InspectionConfig::BoardZoneFilterConfig& config,
    bool mono_zone) {
    const float center_x = mono_zone ? config.zonemono_center_x_deg : config.zonep_center_x_deg;
    const float center_y = mono_zone ? config.zonemono_center_y_deg : config.zonep_center_y_deg;
    const float width = mono_zone ? config.zonemono_width_deg : config.zonep_width_deg;
    const float height = mono_zone ? config.zonemono_height_deg : config.zonep_height_deg;
    const float left = center_x - width * 0.5f;
    const float right = center_x + width * 0.5f;
    const float top = center_y - height * 0.5f;
    const float bottom = center_y + height * 0.5f;

    const std::array<cv::Point2f, 4> board_points = {
        AngleToBoardPixel(left, top, config),
        AngleToBoardPixel(right, top, config),
        AngleToBoardPixel(right, bottom, config),
        AngleToBoardPixel(left, bottom, config),
    };
    std::vector<cv::Point2f> rotated;
    rotated.reserve(4);
    for (const auto& point : board_points) {
        rotated.emplace_back(
            static_cast<float>(config.board_height_px - 1) - point.y,
            point.x);
    }
    return OrderQuad(rotated);
}

float QuadAspectRatio(const std::vector<cv::Point2f>& quad) {
    if (quad.size() != 4) return 0.0f;
    const float width = 0.5f * (
        static_cast<float>(cv::norm(quad[1] - quad[0])) +
        static_cast<float>(cv::norm(quad[2] - quad[3])));
    const float height = 0.5f * (
        static_cast<float>(cv::norm(quad[3] - quad[0])) +
        static_cast<float>(cv::norm(quad[2] - quad[1])));
    return height > 0.0f ? width / height : 0.0f;
}

std::vector<cv::Point2f> ContourToQuad(const std::vector<cv::Point>& contour) {
    const double perimeter = cv::arcLength(contour, true);
    std::vector<cv::Point> approximation;
    cv::approxPolyDP(contour, approximation, 0.02 * perimeter, true);
    std::vector<cv::Point2f> points;
    if (approximation.size() == 4 && cv::isContourConvex(approximation)) {
        for (const auto& point : approximation) {
            points.emplace_back(static_cast<float>(point.x), static_cast<float>(point.y));
        }
    } else {
        cv::Point2f corners[4];
        cv::minAreaRect(contour).points(corners);
        points.assign(corners, corners + 4);
    }
    return OrderQuad(points);
}

bool ConvertToGrayU8(const cv::Mat& gray, cv::Mat& gray_u8) {
    double source_min = 0.0;
    double source_max = 0.0;
    cv::minMaxLoc(gray, &source_min, &source_max);
    if (!std::isfinite(source_min) || !std::isfinite(source_max) ||
        source_max - source_min <= 2.0) {
        return false;
    }
    if (gray.type() == CV_8U) {
        gray_u8 = gray;
    } else {
        gray.convertTo(gray_u8, CV_8U, 255.0 / (source_max - source_min),
                       -source_min * 255.0 / (source_max - source_min));
    }
    return true;
}

float QuadAgreementScore(
    const std::vector<cv::Point2f>& quad,
    const std::vector<cv::Point2f>& prior) {
    if (quad.size() != 4 || prior.size() != 4) return 0.0f;
    const double quad_area = std::abs(cv::contourArea(quad));
    const double prior_area = std::abs(cv::contourArea(prior));
    if (quad_area <= 1.0 || prior_area <= 1.0) return 0.0f;
    const float quad_aspect = QuadAspectRatio(quad);
    const float prior_aspect = QuadAspectRatio(prior);
    if (quad_aspect <= 0.0f || prior_aspect <= 0.0f) return 0.0f;

    const float diagonal = std::max(1.0f, static_cast<float>(
        cv::norm(prior[2] - prior[0])));
    float mean_corner_distance = 0.0f;
    for (size_t i = 0; i < 4; ++i) {
        mean_corner_distance += static_cast<float>(cv::norm(quad[i] - prior[i]));
    }
    mean_corner_distance *= 0.25f;
    const float corner_score = std::exp(-mean_corner_distance / (diagonal * 0.15f));
    const float area_score = static_cast<float>(std::exp(
        -std::abs(std::log(quad_area / prior_area))));
    const float aspect_score = std::exp(
        -std::abs(std::log(quad_aspect / prior_aspect)));
    return 0.50f * corner_score + 0.25f * area_score + 0.25f * aspect_score;
}

struct FittedSide {
    bool valid = false;
    cv::Point2f point;
    cv::Point2f direction;
    float coverage = 0.0f;
};

float SignedSideDistance(
    const cv::Point2f& point,
    const cv::Point2f& start,
    const cv::Point2f& direction,
    float length) {
    return (direction.x * (point.y - start.y) -
            direction.y * (point.x - start.x)) / length;
}

float UndirectedAngleDifference(const cv::Point2f& lhs, const cv::Point2f& rhs) {
    const float dot = std::abs(lhs.dot(rhs));
    const float lhs_length = std::max(1e-6f, std::sqrt(lhs.dot(lhs)));
    const float rhs_length = std::max(1e-6f, std::sqrt(rhs.dot(rhs)));
    return std::acos(std::clamp(dot / (lhs_length * rhs_length), 0.0f, 1.0f));
}

bool FitSideNearPrior(
    const std::vector<cv::Point>& edge_points,
    const cv::Point2f& start,
    const cv::Point2f& end,
    float search_band,
    FittedSide& fitted) {
    const cv::Point2f side = end - start;
    const float length = static_cast<float>(cv::norm(side));
    if (length < 8.0f) return false;
    const float length_squared = length * length;
    std::vector<cv::Point2f> nearby;
    nearby.reserve(edge_points.size() / 8 + 1);
    for (const auto& edge_point : edge_points) {
        const cv::Point2f point(static_cast<float>(edge_point.x), static_cast<float>(edge_point.y));
        const float projection = (point - start).dot(side) / length_squared;
        if (projection < -0.05f || projection > 1.05f) continue;
        const float offset = SignedSideDistance(point, start, side, length);
        if (std::abs(offset) > search_band) continue;
        nearby.push_back(point);
    }
    const size_t minimum_support = static_cast<size_t>(std::max(10.0f, length * 0.12f));
    if (nearby.size() < minimum_support) return false;

    cv::Vec4f robust_line;
    cv::fitLine(nearby, robust_line, cv::DIST_WELSCH, 0.0, 0.01, 0.01);
    const cv::Point2f robust_point(robust_line[2], robust_line[3]);
    const cv::Point2f robust_direction(robust_line[0], robust_line[1]);
    std::vector<cv::Point2f> support;
    support.reserve(nearby.size());
    float min_projection = 1.0f;
    float max_projection = 0.0f;
    for (const auto& point : nearby) {
        const cv::Point2f delta = point - robust_point;
        const float line_distance = std::abs(
            robust_direction.x * delta.y - robust_direction.y * delta.x);
        if (line_distance > 2.5f) continue;
        support.push_back(point);
        const float projection = std::clamp((point - start).dot(side) / length_squared, 0.0f, 1.0f);
        min_projection = std::min(min_projection, projection);
        max_projection = std::max(max_projection, projection);
    }
    if (support.size() < minimum_support) return false;

    cv::Vec4f line;
    cv::fitLine(support, line, cv::DIST_L2, 0.0, 0.01, 0.01);
    cv::Point2f direction(line[0], line[1]);
    const cv::Point2f prior_direction = side * (1.0f / length);
    if (UndirectedAngleDifference(direction, prior_direction) > 15.0f * CV_PI / 180.0f) {
        return false;
    }
    const float coverage = max_projection - min_projection;
    if (coverage < 0.20f) return false;
    fitted.valid = true;
    fitted.point = cv::Point2f(line[2], line[3]);
    fitted.direction = direction;
    fitted.coverage = coverage;
    return true;
}

cv::Point2f ProjectOntoLine(const cv::Point2f& point, const FittedSide& line) {
    const cv::Point2f delta = point - line.point;
    return line.point + line.direction * delta.dot(line.direction);
}

bool IntersectLines(const FittedSide& lhs, const FittedSide& rhs, cv::Point2f& intersection) {
    const float denominator = lhs.direction.x * rhs.direction.y -
        lhs.direction.y * rhs.direction.x;
    if (std::abs(denominator) < 1e-4f) return false;
    const cv::Point2f delta = rhs.point - lhs.point;
    const float t = (delta.x * rhs.direction.y - delta.y * rhs.direction.x) / denominator;
    intersection = lhs.point + lhs.direction * t;
    return std::isfinite(intersection.x) && std::isfinite(intersection.y);
}

bool RefineFixedQuadFromEdges(
    const cv::Mat& gray_u8,
    const std::vector<cv::Point2f>& fixed_quad,
    std::vector<cv::Point2f>& refined_quad,
    float& confidence) {
    if (fixed_quad.size() != 4) return false;
    cv::Mat edges;
    cv::Canny(gray_u8, edges, 30, 90);
    std::vector<cv::Point> edge_points;
    cv::findNonZero(edges, edge_points);
    if (edge_points.empty()) return false;

    const float prior_diagonal = std::max(
        1.0f, static_cast<float>(cv::norm(fixed_quad[2] - fixed_quad[0])));
    const float search_band = std::clamp(prior_diagonal * 0.045f, 6.0f, 40.0f);
    std::array<FittedSide, 4> sides;
    int matched_sides = 0;
    float coverage_sum = 0.0f;
    for (size_t i = 0; i < 4; ++i) {
        if (FitSideNearPrior(
                edge_points, fixed_quad[i], fixed_quad[(i + 1) % 4],
                search_band, sides[i])) {
            ++matched_sides;
            coverage_sum += sides[i].coverage;
        }
    }
    if (matched_sides < 2) return false;

    refined_quad = fixed_quad;
    for (size_t corner = 0; corner < 4; ++corner) {
        const size_t previous_side = (corner + 3) % 4;
        const size_t next_side = corner;
        if (sides[previous_side].valid && sides[next_side].valid) {
            cv::Point2f intersection;
            if (IntersectLines(sides[previous_side], sides[next_side], intersection)) {
                refined_quad[corner] = intersection;
            }
        } else if (sides[previous_side].valid) {
            refined_quad[corner] = ProjectOntoLine(fixed_quad[corner], sides[previous_side]);
        } else if (sides[next_side].valid) {
            refined_quad[corner] = ProjectOntoLine(fixed_quad[corner], sides[next_side]);
        }
    }

    if (!cv::isContourConvex(refined_quad)) return false;
    const double fixed_area = std::abs(cv::contourArea(fixed_quad));
    const double refined_area = std::abs(cv::contourArea(refined_quad));
    if (fixed_area <= 1.0 || refined_area / fixed_area < 0.70 ||
        refined_area / fixed_area > 1.30) return false;
    for (size_t i = 0; i < 4; ++i) {
        if (cv::norm(refined_quad[i] - fixed_quad[i]) > search_band * 2.5f) return false;
    }
    const float agreement = QuadAgreementScore(refined_quad, fixed_quad);
    const float mean_coverage = coverage_sum / static_cast<float>(matched_sides);
    confidence = std::min(
        1.0f, 0.56f + 0.08f * static_cast<float>(matched_sides) +
                  0.12f * mean_coverage + 0.12f * agreement);
    return true;
}

bool FindZonePQuad(
    const cv::Mat& gray,
    const std::vector<cv::Point2f>& theoretical_zonep,
    const std::vector<cv::Point2f>* fixed_prior,
    std::vector<cv::Point2f>& best_quad,
    float& best_score) {
    cv::Mat gray_u8;
    if (!ConvertToGrayU8(gray, gray_u8)) return false;

    std::vector<cv::Mat> candidates;
    cv::Mat binary;
    cv::threshold(gray_u8, binary, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    candidates.push_back(binary);
    candidates.push_back(255 - binary);
    cv::Mat edges;
    cv::Canny(gray_u8, edges, 30, 90);
    cv::morphologyEx(edges, edges, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
    candidates.push_back(edges);

    const float expected_aspect = QuadAspectRatio(theoretical_zonep);
    const double image_area = static_cast<double>(gray.rows) * gray.cols;
    best_score = 0.0f;
    for (const auto& candidate : candidates) {
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(candidate.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        for (const auto& contour : contours) {
            const double contour_area = std::abs(cv::contourArea(contour));
            if (contour_area < image_area * 0.05) continue;
            auto quad = ContourToQuad(contour);
            if (quad.size() != 4) continue;
            const double quad_area = std::abs(cv::contourArea(quad));
            // Without a fixed prior, zoneP is expected to be the large
            // non-black projection area. Reject a remaining half-white block
            // as an incomplete zoneP instead of mapping it as the full board.
            const double minimum_area_ratio = fixed_prior ? 0.05 : 0.55;
            if (quad_area < image_area * minimum_area_ratio) continue;
            // Threshold inversion commonly turns the entire image background
            // into one external contour. It carries no zoneP boundary data.
            if (quad_area > image_area * 0.95) continue;
            const float aspect = QuadAspectRatio(quad);
            if (aspect <= 0.0f || expected_aspect <= 0.0f) continue;
            const float aspect_score = std::exp(-std::abs(std::log(aspect / expected_aspect)));
            const float area_score = std::min(1.0f, static_cast<float>(quad_area / (image_area * 0.5)));
            const float score = fixed_prior && fixed_prior->size() == 4
                ? QuadAgreementScore(quad, *fixed_prior)
                : 0.65f * aspect_score + 0.35f * area_score;
            if (score > best_score) {
                best_score = score;
                best_quad = std::move(quad);
            }
        }
    }

    if (fixed_prior && fixed_prior->size() == 4) {
        std::vector<cv::Point2f> edge_refined;
        float edge_score = 0.0f;
        // A complete contour contains stronger perspective information than
        // independently fitted partial sides. Use side refinement only when
        // no sufficiently complete prior-consistent contour was found.
        if (best_score < 0.75f &&
            RefineFixedQuadFromEdges(gray_u8, *fixed_prior, edge_refined, edge_score) &&
            edge_score > best_score) {
            best_score = edge_score;
            best_quad = std::move(edge_refined);
        }
    }
    return best_quad.size() == 4;
}

bool LoadFixedQuad(
    const cv::Size& image_size,
    const InspectionConfig::BoardZoneFilterConfig& config,
    std::vector<cv::Point2f>& quad) {
    if (!config.fixed_calibration_enable ||
        config.fixed_calibration_image_width <= 0 ||
        config.fixed_calibration_image_height <= 0) return false;
    const float scale_x = static_cast<float>(image_size.width) /
        static_cast<float>(config.fixed_calibration_image_width);
    const float scale_y = static_cast<float>(image_size.height) /
        static_cast<float>(config.fixed_calibration_image_height);
    if (std::abs(scale_x - scale_y) > 1e-3f) return false;
    quad.clear();
    for (int i = 0; i < 4; ++i) {
        quad.emplace_back(
            config.fixed_zonep_corners[static_cast<size_t>(i * 2)] * scale_x,
            config.fixed_zonep_corners[static_cast<size_t>(i * 2 + 1)] * scale_y);
    }
    quad = OrderQuad(quad);
    return quad.size() == 4 && std::abs(cv::contourArea(quad)) > 1.0;
}

bool BuildLeftHalfFallback(
    const cv::Size& image_size,
    const InspectionConfig::BoardZoneFilterConfig& config,
    BoardZoneRegistration& result) {
    const int half_width = image_size.width / 2;
    if (half_width <= 0 || image_size.height <= 0) {
        result.error = "input image is too small for the left-half zoneMono fallback";
        return false;
    }
    const int inset_x = cvRound(
        static_cast<float>(half_width) * config.fallback_mono_inset_ratio);
    const int inset_y = cvRound(
        static_cast<float>(image_size.height) * config.fallback_mono_inset_ratio);
    const cv::Rect fallback_rect(
        inset_x,
        inset_y,
        half_width - inset_x * 2,
        image_size.height - inset_y * 2);
    if (fallback_rect.width <= 0 || fallback_rect.height <= 0) {
        result.error = "left-half zoneMono fallback is empty after applying inset";
        return false;
    }

    result.zonemono_mask = cv::Mat::zeros(image_size, CV_8U);
    result.zonemono_mask(fallback_rect).setTo(255);
    const float left = static_cast<float>(fallback_rect.x);
    const float top = static_cast<float>(fallback_rect.y);
    const float right = static_cast<float>(fallback_rect.x + fallback_rect.width - 1);
    const float bottom = static_cast<float>(fallback_rect.y + fallback_rect.height - 1);
    result.zonemono_polygon = {
        {left, top}, {right, top}, {right, bottom}, {left, bottom}};
    result.valid = true;
    result.confidence = 0.0f;
    result.used_left_half_fallback = true;
    return true;
}

}  // namespace

bool RegisterBoardZones(
    const cv::Mat& gray_image,
    const InspectionConfig::BoardZoneFilterConfig& config,
    BoardZoneRegistration& result) {
    result = {};
    result.enabled = config.enable;
    result.draw_zonemono = config.draw_zonemono;
    if (!config.enable) return true;
    if (gray_image.empty() || gray_image.channels() != 1) {
        result.error = "board zone registration requires a non-empty grayscale image";
        return false;
    }

    const auto theoretical_zonep = CalculateRotatedZoneCorners(config, false);
    const auto theoretical_mono = CalculateRotatedZoneCorners(config, true);
    std::vector<cv::Point2f> fixed_zonep;
    const bool fixed_available = LoadFixedQuad(gray_image.size(), config, fixed_zonep);
    result.used_fixed_prior = fixed_available;
    std::vector<cv::Point2f> image_zonep;
    float confidence = 0.0f;
    const bool detected = FindZonePQuad(
        gray_image, theoretical_zonep,
        fixed_available ? &fixed_zonep : nullptr,
        image_zonep, confidence) &&
        confidence >= config.min_registration_confidence;
    if (!detected) {
        return BuildLeftHalfFallback(gray_image.size(), config, result);
    }

    const cv::Mat homography = cv::getPerspectiveTransform(theoretical_zonep, image_zonep);
    if (homography.empty()) {
        result.error = "failed to calculate board-to-image homography";
        return false;
    }
    std::vector<cv::Point2f> image_mono;
    cv::perspectiveTransform(theoretical_mono, image_mono, homography);
    cv::Mat mono_mask = cv::Mat::zeros(gray_image.size(), CV_8U);
    cv::Mat zonep_mask = cv::Mat::zeros(gray_image.size(), CV_8U);
    std::vector<cv::Point> mono_polygon;
    std::vector<cv::Point> zonep_polygon;
    for (const auto& point : image_mono) {
        mono_polygon.emplace_back(cvRound(point.x), cvRound(point.y));
    }
    for (const auto& point : image_zonep) {
        zonep_polygon.emplace_back(cvRound(point.x), cvRound(point.y));
    }
    cv::fillConvexPoly(mono_mask, mono_polygon, cv::Scalar(255));
    cv::fillConvexPoly(zonep_mask, zonep_polygon, cv::Scalar(255));
    cv::bitwise_and(mono_mask, zonep_mask, result.zonemono_mask);
    if (cv::countNonZero(result.zonemono_mask) == 0) {
        result.error = "projected zoneMono polygon is empty";
        return false;
    }
    std::vector<std::vector<cv::Point>> clipped_contours;
    cv::findContours(
        result.zonemono_mask.clone(), clipped_contours,
        cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    const auto largest = std::max_element(
        clipped_contours.begin(), clipped_contours.end(),
        [](const auto& lhs, const auto& rhs) {
            return std::abs(cv::contourArea(lhs)) < std::abs(cv::contourArea(rhs));
        });
    image_mono.clear();
    if (largest != clipped_contours.end()) {
        std::vector<cv::Point> approximation;
        cv::approxPolyDP(*largest, approximation, 1.0, true);
        for (const auto& point : approximation) {
            image_mono.emplace_back(static_cast<float>(point.x), static_cast<float>(point.y));
        }
    }
    if (image_mono.size() < 3) {
        result.error = "failed to extract clipped zoneMono outline";
        return false;
    }
    result.valid = true;
    result.confidence = confidence;
    result.zonep_polygon = image_zonep;
    result.zonemono_polygon = std::move(image_mono);
    return true;
}

std::vector<cv::Point2f> CalculateRotatedZoneCornersForTest(
    const InspectionConfig::BoardZoneFilterConfig& config,
    bool mono_zone) {
    return CalculateRotatedZoneCorners(config, mono_zone);
}

}  // namespace InspectionDLL::Internal
