#include "board_zone_locator.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include <opencv2/imgproc.hpp>

namespace InspectionDLL::Internal {
namespace {

constexpr double kDegreesToRadians = CV_PI / 180.0;

cv::Point2f QuadCenter(const std::vector<cv::Point2f>& quad) {
    return (quad[0] + quad[1] + quad[2] + quad[3]) * 0.25f;
}

void OrderQuadClockwise(std::vector<cv::Point2f>& quad) {
    const cv::Point2f center = QuadCenter(quad);
    std::sort(quad.begin(), quad.end(), [&](const auto& a, const auto& b) {
        return std::atan2(a.y - center.y, a.x - center.x) <
            std::atan2(b.y - center.y, b.x - center.x);
    });
}

void MatchQuadCorners(
    std::vector<cv::Point2f>& quad,
    const std::vector<cv::Point2f>& reference) {
    std::array<cv::Point2f, 4> edges;
    std::array<cv::Point2f, 4> reference_edges;
    for (size_t i = 0; i < edges.size(); ++i) {
        const size_t next = (i + 1) % edges.size();
        const cv::Point2f edge = quad[next] - quad[i];
        const cv::Point2f reference_edge = reference[next] - reference[i];
        edges[i] = edge * (1.0 / cv::norm(edge));
        reference_edges[i] = reference_edge * (1.0 / cv::norm(reference_edge));
    }

    // The angle sort can start on a different corner near a diagonal.
    // Match directed edges before passing the four pairs to the homography.
    size_t best_shift = 0;
    float best_score = -std::numeric_limits<float>::infinity();
    for (size_t shift = 0; shift < edges.size(); ++shift) {
        float score = 0.0f;
        for (size_t i = 0; i < edges.size(); ++i) {
            score += edges[(i + shift) % edges.size()].dot(reference_edges[i]);
        }
        if (score > best_score) {
            best_score = score;
            best_shift = shift;
        }
    }
    std::rotate(quad.begin(), quad.begin() + best_shift, quad.end());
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
    const double angle = std::remainder(config.board_rotation_to_image, 360.0) * kDegreesToRadians;
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    const double center_u = (config.board_width_px - 1) * 0.5;
    const double center_v = (config.board_height_px - 1) * 0.5;
    const double rotated_center_x = std::abs(cosine) * center_u + std::abs(sine) * center_v;
    const double rotated_center_y = std::abs(sine) * center_u + std::abs(cosine) * center_v;
    for (const auto& point : board_points) {
        const double u = point.x - center_u;
        const double v = point.y - center_v;
        rotated.emplace_back(
            static_cast<float>(rotated_center_x + cosine * u - sine * v),
            static_cast<float>(rotated_center_y + sine * u + cosine * v));
    }
    OrderQuadClockwise(rotated);
    return rotated;
}

cv::Size2f QuadSize(const std::vector<cv::Point2f>& quad) {
    return {
        static_cast<float>((cv::norm(quad[1] - quad[0]) + cv::norm(quad[2] - quad[3])) * 0.5),
        static_cast<float>((cv::norm(quad[3] - quad[0]) + cv::norm(quad[2] - quad[1])) * 0.5)
    };
}

cv::Size2f QuadImageSpan(const std::vector<cv::Point2f>& quad) {
    const auto x = std::minmax_element(quad.begin(), quad.end(), [](const auto& a, const auto& b) {
        return a.x < b.x;
    });
    const auto y = std::minmax_element(quad.begin(), quad.end(), [](const auto& a, const auto& b) {
        return a.y < b.y;
    });
    return {x.second->x - x.first->x, y.second->y - y.first->y};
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
    return points;
}

bool HasEdgeSupport(
    const cv::Mat& bright,
    const std::vector<cv::Point2f>& quad,
    const cv::Size2f& size) {
    constexpr int sample_count = 24;
    const float probe_distance = std::clamp(std::min(size.width, size.height) * 0.025f, 2.0f, 12.0f);
    const cv::Point2f center = QuadCenter(quad);
    const cv::Rect bounds(0, 0, bright.cols, bright.rows);
    for (size_t i = 0; i < quad.size(); ++i) {
        const cv::Point2f start = quad[i];
        const cv::Point2f side = quad[(i + 1) % quad.size()] - start;
        const float length = static_cast<float>(cv::norm(side));
        if (length <= 0.0f) return false;
        cv::Point2f normal(-side.y / length, side.x / length);
        if ((center - start).dot(normal) < 0.0f) normal *= -1.0f;

        int supported = 0;
        int run = 0;
        int longest_run = 0;
        for (int sample = 0; sample < sample_count; ++sample) {
            const float fraction = (sample + 0.5f) / sample_count;
            const cv::Point2f point = start + side * fraction;
            const cv::Point2f inside = point + normal * probe_distance;
            const cv::Point2f outside = point - normal * probe_distance;
            const cv::Point inner(cvRound(inside.x), cvRound(inside.y));
            const cv::Point outer(cvRound(outside.x), cvRound(outside.y));
            if (bounds.contains(inner) && bounds.contains(outer) &&
                bright.at<uchar>(inner) != 0 && bright.at<uchar>(outer) == 0) {
                ++supported;
                longest_run = std::max(longest_run, ++run);
            } else {
                run = 0;
            }
        }
        if (supported < 10 || longest_run < 5) return false;
    }
    return true;
}

const char* FindZonePQuad(
    const cv::Mat& gray,
    const InspectionConfig::BoardZoneFilterConfig& config,
    const std::vector<cv::Point2f>& theoretical_zonep,
    const std::vector<cv::Point2f>& fixed_zonep,
    std::vector<cv::Point2f>& image_zonep) {
    cv::Mat gray_u8 = gray;
    if (gray.depth() != CV_8U) {
        cv::normalize(gray, gray_u8, 0, 255, cv::NORM_MINMAX, CV_8U);
    }
    cv::Mat bright;
    cv::compare(gray_u8, cv::Scalar(config.white_gray_threshold), bright, cv::CMP_GT);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bright, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    const auto largest = std::max_element(
        contours.begin(), contours.end(), [](const auto& lhs, const auto& rhs) {
            return std::abs(cv::contourArea(lhs)) < std::abs(cv::contourArea(rhs));
        });
    if (largest == contours.end() || std::abs(cv::contourArea(*largest)) <= 1.0) {
        return "no_white_contour";
    }

    auto quad = ContourToQuad(*largest);
    OrderQuadClockwise(quad);
    if (!cv::isContourConvex(quad)) return "invalid_white_quad";
    MatchQuadCorners(quad, theoretical_zonep);
    const cv::Size2f size = QuadSize(quad);
    const cv::Size2f span = QuadImageSpan(quad);
    if (span.width + 1.0f < gray.cols * config.min_zonep_width_ratio ||
        span.height + 1.0f < gray.rows * config.min_zonep_height_ratio ||
        size.width <= 0.0f || size.height <= 0.0f) {
        return "zonep_too_small";
    }

    const cv::Size2f reference_size = QuadSize(fixed_zonep.empty() ? theoretical_zonep : fixed_zonep);
    const float relative_aspect = (size.width / size.height) /
        (reference_size.width / reference_size.height);
    if (!std::isfinite(relative_aspect) || relative_aspect < 0.80f || relative_aspect > 1.25f) {
        return "unexpected_zonep_aspect";
    }
    const cv::Point2f reference_center = fixed_zonep.empty()
        ? cv::Point2f((gray.cols - 1) * 0.5f, (gray.rows - 1) * 0.5f)
        : QuadCenter(fixed_zonep);
    const cv::Point2f center_offset = QuadCenter(quad) - reference_center;
    if (std::abs(center_offset.x) > gray.cols * 0.15f ||
        std::abs(center_offset.y) > gray.rows * 0.15f) {
        return "unexpected_zonep_center";
    }
    if (!HasEdgeSupport(bright, quad, size)) return "weak_zonep_edge_support";

    image_zonep = quad;
    return nullptr;
}

bool LoadFixedQuad(
    const cv::Size& image_size,
    const InspectionConfig::BoardZoneFilterConfig& config,
    const std::vector<cv::Point2f>& theoretical_zonep,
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
    OrderQuadClockwise(quad);
    if (!cv::isContourConvex(quad) || std::abs(cv::contourArea(quad)) <= 1.0) return false;
    MatchQuadCorners(quad, theoretical_zonep);
    return true;
}

bool BuildFallback(
    const cv::Size& image_size,
    const InspectionConfig::BoardZoneFilterConfig& config,
    const std::vector<cv::Point2f>& theoretical_zonep,
    const std::vector<cv::Point2f>& theoretical_mono,
    const char* reason,
    BoardZoneRegistration& result) {
    cv::Rect region(0, 0, image_size.width, image_size.height);
    result.fallback_region = "full_image";
    if (config.fallback_mono_mode == InspectionConfig::BoardZoneFallbackMode::HalfImage) {
        const cv::Point2f offset = QuadCenter(theoretical_mono) - QuadCenter(theoretical_zonep);
        const cv::Size2f size = QuadImageSpan(theoretical_zonep);
        if (std::abs(offset.x / size.width) >= std::abs(offset.y / size.height)) {
            region.width /= 2;
            if (offset.x > 0.0f) region.x = image_size.width - region.width;
            result.fallback_region = offset.x > 0.0f ? "right_half" : "left_half";
        } else {
            region.height /= 2;
            if (offset.y > 0.0f) region.y = image_size.height - region.height;
            result.fallback_region = offset.y > 0.0f ? "bottom_half" : "top_half";
        }
    }
    result.fallback_reason = reason;
    if (region.empty()) {
        result.error = "input image is too small for the configured zoneMono fallback";
        return false;
    }

    result.zonemono_mask = cv::Mat::zeros(image_size, CV_8U);
    result.zonemono_mask(region).setTo(255);
    const float left = static_cast<float>(region.x);
    const float top = static_cast<float>(region.y);
    const float right = static_cast<float>(region.x + region.width - 1);
    const float bottom = static_cast<float>(region.y + region.height - 1);
    result.zonemono_polygon = {{left, top}, {right, top}, {right, bottom}, {left, bottom}};
    result.valid = true;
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
    const auto fallback = [&](const char* reason) {
        return BuildFallback(gray_image.size(), config, theoretical_zonep, theoretical_mono, reason, result);
    };
    std::vector<cv::Point2f> fixed_zonep;
    result.used_fixed_prior = LoadFixedQuad(gray_image.size(), config, theoretical_zonep, fixed_zonep);
    if (!result.used_fixed_prior) fixed_zonep.clear();

    std::vector<cv::Point2f> image_zonep;
    const char* rejection = FindZonePQuad(
        gray_image, config, theoretical_zonep, fixed_zonep, image_zonep);
    if (rejection) return fallback(rejection);

    const cv::Mat homography = cv::getPerspectiveTransform(theoretical_zonep, image_zonep);
    if (homography.empty() || !cv::checkRange(homography)) {
        return fallback("invalid_homography");
    }
    std::vector<cv::Point2f> image_mono;
    cv::perspectiveTransform(theoretical_mono, image_mono, homography);
    constexpr double safe_pixel_limit = std::numeric_limits<int>::max() / 4.0;
    if (!cv::checkRange(cv::Mat(image_mono), true, nullptr, -safe_pixel_limit, safe_pixel_limit) ||
        !cv::isContourConvex(image_mono)) {
        return fallback("invalid_projected_zonemono");
    }
    std::vector<cv::Point> mono_polygon;
    for (const auto& point : image_mono) {
        mono_polygon.emplace_back(cvRound(point.x), cvRound(point.y));
    }
    // zoneP supplies the transform. Rasterizing on the image-sized mask clips zoneMono to the image.
    result.zonemono_mask = cv::Mat::zeros(gray_image.size(), CV_8U);
    cv::fillConvexPoly(result.zonemono_mask, mono_polygon, cv::Scalar(255));
    std::vector<std::vector<cv::Point>> clipped_contours;
    cv::findContours(
        result.zonemono_mask, clipped_contours,
        cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (clipped_contours.empty()) {
        return fallback("empty_projected_zonemono");
    }
    const auto largest = std::max_element(
        clipped_contours.begin(), clipped_contours.end(),
        [](const auto& lhs, const auto& rhs) {
            return std::abs(cv::contourArea(lhs)) < std::abs(cv::contourArea(rhs));
        });
    std::vector<cv::Point> approximation;
    cv::approxPolyDP(*largest, approximation, 1.0, true);
    result.valid = true;
    result.zonep_polygon = image_zonep;
    result.zonemono_polygon.assign(approximation.begin(), approximation.end());
    return true;
}

std::vector<cv::Point2f> CalculateRotatedZoneCornersForTest(
    const InspectionConfig::BoardZoneFilterConfig& config,
    bool mono_zone) {
    return CalculateRotatedZoneCorners(config, mono_zone);
}

}  // namespace InspectionDLL::Internal
