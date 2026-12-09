#ifndef OBSTACLE_DETECTION_HPP_
#define OBSTACLE_DETECTION_HPP_

/******************************************************************************
 * Obstacle Detection — Adaptive Clustering + Polar Density Filter + OBB + Tracking
 *
 * Pipeline:
 *   1. polarDensityFilter   → حذف نویز پراکنده دوربین عمق (فیلتر چگالی پلاری)
 *   2. adaptiveClustering   → کلاسترینگ اقلیدسی با eps وابسته به فاصله
 *   3. computeOBB           → جعبه محصورکننده جهت‌دار (PCA + تراز با جاذبه)
 *   4. dimensional filtering→ حذف دیوار/ساختمان/کلاسترهای نامعتبر
 *   5. updateTracks         → ردیابی زمانی با ID پایدار
 *
 * دیباگ: بعد از هر فراخوانی detect()، اطلاعات هر کلاستر (اندازه، ابعاد OBB،
 * فاصله، دلیل قبول/رد) در lastDebugInfo() و ابر فیلترشده پلاری در
 * lastFilteredCloud() در دسترس است — برای پاسخ به این سؤال که «چرا جعبه در
 * نیمی از فریم‌ها تشخیص داده نمی‌شود».
 ******************************************************************************/

#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/search/kdtree.h>
#include <pcl/common/centroid.h>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <limits>

using PointT = pcl::PointXYZ;

// ============================================================
//  پارامترها
// ============================================================
struct ObstacleParams {
    // ── فیلتر چگالی پلاری (حذف نویز دوربین عمق) ─────────────────────────
    bool   use_polar_filter  = true;    // فعال/غیرفعال
    double polar_radial_bin  = 0.5;     // [m]  اندازه بازه شعاعی هر سلول
    double polar_angular_bin = 1.0;     // [deg] اندازه بازه زاویایی هر سلول
    int    polar_min_points  = 2;       // حداقل نقطه در همسایگی 3×3 سلول پلاری
    // v2: برای نواحی دور (مانع کم‌نقطه) آستانه کمتر — ۱ = عملاً فیلتر غیرفعال
    double polar_far_range       = 2.5; // [m] از این فاصله به بعد آستانهٔ دور applies
    int    polar_min_points_far  = 1;   // حداقل نقطه در همسایگی برای r > polar_far_range

    // ── Adaptive Euclidean Clustering ─────────────────────────────────────
    bool   adaptive_clustering = true;  // eps متغیر با فاصله
    double cluster_eps_near    = 0.15;  // [m] eps در فاصله صفر از سنسور
    double cluster_eps_slope   = 0.02;  // [m/m] نرخ رشد eps با فاصله
    double cluster_eps_max     = 0.80;  // [m] سقف eps
    double cluster_eps_fixed   = 0.30;  // [m] eps ثابت (وقتی adaptive=false)

    // ── اندازه کلاستر ─────────────────────────────────────────────────────
    int    min_cluster_size     = 10;   // حداقل نقاط کلاستر (فاصله نزدیک)
    int    far_min_cluster_size = 3;    // حداقل نقاط برای موانع دور
    double far_range            = 2.5;  // [m] آستانه «دور»
    int    max_cluster_size     = 100000; // سقف اندازه کلاستر (0 = بی‌نهایت)

    // ── فیلتر ابعادی (روی OBB) ────────────────────────────────────────────
    double min_obstacle_height = 0.10;  // [m] کوتاه‌تر از این نادیده گرفته می‌شود (نزدیک)
    double min_obstacle_height_far = 0.02;  // [m] حداقل ارتفاع در برد دور
    double height_far_range      = 3.0; // [m] مرجع درون‌یابی خطی ارتفاع با فاصله
    // گیت ارتفاع نسبت به کف: برای موانع خیلی مسطح، ضخامت OBB فقط ضخامت
    // «لایه نقاط دیده‌شده» است، نه ارتفاع واقعی جسم از کف. با این گزینه،
    // ارتفاع = بیشترین فاصله نقاط کلاستر از صفحه/سطح کف.
    bool   use_floor_height_gate = true;
    double floor_z               = 0.0;  // [m] fallback وقتی صفحه کف در دسترس نیست
    int    min_track_hits        = 1;   // حداقل فریم‌های متوالی دیده‌شدن قبل از انتشار مارکر (۱ = خاموش)
    double max_obstacle_height = 1.80;  // [m] بلندتر از این = دیوار/ساختمان
    double max_obstacle_width  = 1.50;  // [m] بزرگ‌ترین بعد افقی مجاز
    double max_obstacle_volume = 8.00;  // [m³]
    double wall_aspect_ratio   = 3.00;  // حداکثر نسبت ارتفاع/عرض
    double wall_min_width      = 1.00;  // [m] عرض min افقی برای تشخیص «دیوار»

    // ── ردیابی زمانی ──────────────────────────────────────────────────────
    bool   enable_tracking = true;
    double tracking_gate   = 0.80;      // [m] حداکثر جابجایی بین دو فریم
    int    track_max_age   = 5;         // تعداد فریم گم‌شدنی قبل از حذف track

    // ── تشخیص شکل (صفحه چوبی / جعبه) ──────────────────────────────────────
    bool   enable_shape_classification = true;
    double board_thickness_max  = 0.08;  // [m] حداکثر ضخامت صفحه
    double board_planarity_min  = 0.75;  // حداقل planarity برای صفحه (۰..۱)
    double board_min_area       = 0.04;  // [m²] حداقل مساحت بزرگ‌ترین وجه صفحه
    double box_min_dim          = 0.10;  // [m] حداقل کوچک‌ترین بعد جعبه
    double box_max_dim          = 1.50;  // [m] حداکثر بزرگ‌ترین بعد جعبه
    bool   keep_boards_only     = false; // true → فقط صفحه‌ها نگه داشته می‌شوند
    bool   keep_boxes_only      = false; // true → فقط جعبه‌ها نگه داشته می‌شوند

    // ── سایر ──────────────────────────────────────────────────────────────
    double min_range = 0.20;            // [m] نادیده گرفتن نقاط نزدیک‌تر از این
};

// ============================================================
//  کلاس شکل تشخیص‌داده‌شده
// ============================================================
enum class ShapeClass {
    UNKNOWN = 0,   // نامشخص
    BOARD   = 1,   // صفحه/تخته (مثل صفحه چوبی تست)
    BOX     = 2    // جعبه‌مانند
};

// ============================================================
//  دلیل رد شدن یک کلاستر (برای دیباگ)
// ============================================================
enum class RejectReason {
    NONE = 0,          // قبول شده
    TOO_FEW_POINTS,    // کمتر از min_cluster_size (و نه در محدودهٔ far)
    TOO_MANY_POINTS,   // بیشتر از max_cluster_size
    OBB_FAILED,        // computeOBB ناموفق (کلاستر خیلی کوچک/منحط)
    TOO_SHORT,         // h < min_obstacle_height
    TOO_TALL,          // h > max_obstacle_height
    TOO_WIDE,          // پهن‌ترین بعد افقی > max_obstacle_width
    TOO_BIG_VOLUME,    // حجم OBB > max_obstacle_volume
    WALL,              // الگوی دیوار (پهن در هر دو جهت + نسبت h/w بالا)
    NOT_BOARD,         // keep_boards_only فعال ولی کلاستر BOARD نیست
    NOT_BOX            // keep_boxes_only فعال ولی کلاستر BOX نیست
};

inline const char* rejectReasonStr(RejectReason r)
{
    switch (r) {
        case RejectReason::NONE:            return "PASS";
        case RejectReason::TOO_FEW_POINTS:  return "TOO_FEW_POINTS";
        case RejectReason::TOO_MANY_POINTS: return "TOO_MANY_POINTS";
        case RejectReason::OBB_FAILED:      return "OBB_FAILED";
        case RejectReason::TOO_SHORT:       return "TOO_SHORT";
        case RejectReason::TOO_TALL:        return "TOO_TALL";
        case RejectReason::TOO_WIDE:        return "TOO_WIDE";
        case RejectReason::TOO_BIG_VOLUME:  return "TOO_BIG_VOLUME";
        case RejectReason::WALL:            return "WALL";
        case RejectReason::NOT_BOARD:       return "NOT_BOARD";
        case RejectReason::NOT_BOX:         return "NOT_BOX";
    }
    return "?";
}

// ============================================================
//  اطلاعات دیباگ یک کلاستر در آخرین فراخوانی detect()
//  (ابعاد OBB فقط وقتی معتبرند که computeOBB موفق شده باشد)
// ============================================================
struct ClusterDebugInfo {
    int    point_count = 0;
    double range       = 0.0;   // فاصلهٔ مرکز از مبدأ در صفحهٔ xy [m]
    double dx = 0.0, dy = 0.0, dz = 0.0;   // ابعاد OBB [m]
    double h_floor     = -1.0;  // بیشترین ارتفاع نقاط از کف [m] (−1 = نامشخص)
    RejectReason reason = RejectReason::NONE;
    std::vector<PointT> pts;    // نقاط کلاستر (برای انتشار /debug/rejected_clusters)
};

// ============================================================
//  جعبه محصورکننده جهت‌دار (OBB) با محور z تراز با جاذبه
// ============================================================
struct OrientedBox {
    Eigen::Vector3f center     = Eigen::Vector3f::Zero();
    Eigen::Matrix3f axes       = Eigen::Matrix3f::Identity();  // ستون‌ها = بردارهای واحد محورها
    Eigen::Vector3f dimensions = Eigen::Vector3f::Zero();      // طول هر بعد روی محورها [m]
    Eigen::Vector3f eigenvalues = Eigen::Vector3f::Zero();     // λ1 ≥ λ2 ≥ λ3 از PCA
    ShapeClass shape_class = ShapeClass::UNKNOWN;              // نتیجه classifyShape
    int    point_count = 0;
    double range       = 0.0;   // فاصله مرکز از سنسور در صفحه xy [m]
};

// ============================================================
//  مانع ردیابی‌شده
// ============================================================
struct TrackedObstacle {
    int id = -1;
    OrientedBox box;
    Eigen::Vector2f velocity = Eigen::Vector2f::Zero();  // [m/s] در صفحه xy
    int age   = 0;    // چند فریم متوالی دیده شده
    int missed = 0;   // چند فریم پشت سر هم گم شده
};

// ============================================================
//  کلاس اصلی
// ============================================================
class ObstacleDetector {
public:
    ObstacleParams params;

    // pipeline کامل. dt = فاصله زمانی از فریم قبلی [s] (برای سرعت)
    std::vector<TrackedObstacle> detect(const pcl::PointCloud<PointT>::Ptr& obstacle_cloud,
                                        double dt);

    // مراحل جداگانه (برای تست/دیباگ)
    pcl::PointCloud<PointT>::Ptr polarDensityFilter(const pcl::PointCloud<PointT>::Ptr& cloud);
    std::vector<std::vector<int>> adaptiveClustering(
        const pcl::PointCloud<PointT>::Ptr& cloud,
        std::vector<ClusterDebugInfo>* size_rejects = nullptr);
    bool computeOBB(const pcl::PointCloud<PointT>::Ptr& cloud,
                    const std::vector<int>& indices,
                    OrientedBox& box);
    void classifyShape(OrientedBox& box) const;   // BOARD / BOX / UNKNOWN
    std::vector<TrackedObstacle> updateTracks(const std::vector<OrientedBox>& boxes, double dt);

    void resetTracks();

    // صفحه کف فریم جاری (اگر segmentation آن را برآورد کرده باشد).
    // نرمال باید رو به بالا باشد تا فاصلهٔ علامت‌دار مثبت = بالای کف.
    void setFloorPlane(const Eigen::Vector4f& plane) {
        floor_plane_ = plane;
        has_floor_plane_ = true;
    }
    void clearFloorPlane() { has_floor_plane_ = false; }

    // ── خروجی دیباگ آخرین فراخوانی detect() ───────────────────────────────
    const std::vector<ClusterDebugInfo>& lastDebugInfo() const { return debug_info_; }
    pcl::PointCloud<PointT>::Ptr lastFilteredCloud() const { return last_filtered_cloud_; }
    int lastPolarIn()  const { return polar_in_; }
    int lastPolarOut() const { return polar_out_; }

private:
    double epsForRange(double range) const;

    pcl::search::KdTree<PointT>::Ptr tree_;

    // وضعیت ردیابی
    std::vector<TrackedObstacle> tracks_;
    int next_id_ = 1;

    // صفحه کف برای گیت ارتفاع نسبت به زمین
    Eigen::Vector4f floor_plane_ = Eigen::Vector4f::Zero();
    bool            has_floor_plane_ = false;

    // ── وضعیت دیباگ (هر فریم بازنویسی می‌شود) ─────────────────────────────
    std::vector<ClusterDebugInfo>  debug_info_;
    pcl::PointCloud<PointT>::Ptr   last_filtered_cloud_;
    int polar_in_ = 0, polar_out_ = 0;
};

#endif // OBSTACLE_DETECTION_HPP_
