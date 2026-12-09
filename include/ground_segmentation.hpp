#ifndef GROUND_SEGMENTATION_HPP_
#define GROUND_SEGMENTATION_HPP_

#include <CSF.h>
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/features/normal_3d.h>
#include <pcl/search/kdtree.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/passthrough.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/radius_outlier_removal.h>
#include <Eigen/Dense>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <limits>
#include <numeric>
#include <algorithm>

using PointT = pcl::PointXYZ;

// ============================================================
//  ساختار خروجی مشترک هر سه الگوریتم
// ============================================================
struct SegmentationOutput {
    pcl::PointCloud<PointT>::Ptr ground;
    pcl::PointCloud<PointT>::Ptr obstacle;
    SegmentationOutput() {
        ground   = pcl::PointCloud<PointT>::Ptr(new pcl::PointCloud<PointT>);
        obstacle = pcl::PointCloud<PointT>::Ptr(new pcl::PointCloud<PointT>);
    }
};


// ╔══════════════════════════════════════════════════════════════╗
// ║               الگوریتم ۱: CSF + RANSAC                      ║
// ╚══════════════════════════════════════════════════════════════╝
class GroundSegmentation {
public:
    GroundSegmentation();
    virtual ~GroundSegmentation() = default;

    bool convertAndFilter(const pcl::PointCloud<PointT>::Ptr& input_cloud, std::vector<PointT>& valid_points, std::vector<csf::Point>& csf_points);
    void runCSF(const std::vector<PointT>& valid_points, const std::vector<csf::Point>& csf_points, pcl::PointCloud<PointT>::Ptr& ground_raw, pcl::PointCloud<PointT>::Ptr& obstacle_csf);
    void applyNormalFilter(const pcl::PointCloud<PointT>::Ptr& ground_raw, pcl::PointCloud<PointT>::Ptr& ground_cloud, pcl::PointCloud<PointT>::Ptr& normal_obstacle);
    pcl::PointCloud<PointT>::Ptr voxelDownsample(const pcl::PointCloud<PointT>::Ptr& input);
    void applyPassThrough(const pcl::PointCloud<PointT>::Ptr& input, pcl::PointCloud<PointT>::Ptr& filtered, pcl::PointCloud<PointT>::Ptr& rejected);
    void applyRadiusOutlierRemoval(const pcl::PointCloud<PointT>::Ptr& input, pcl::PointCloud<PointT>::Ptr& clean, pcl::PointCloud<PointT>::Ptr& rejected);
    void runRANSAC(const pcl::PointCloud<PointT>::Ptr& input, pcl::PointCloud<PointT>::Ptr& ground_out, pcl::PointCloud<PointT>::Ptr& obstacle_out, bool save_plane = false);
    void mergeClouds(pcl::PointCloud<PointT>::Ptr& ground_final,
                     pcl::PointCloud<PointT>::Ptr& obstacle_final,
                     const pcl::PointCloud<PointT>::Ptr& ground_in_obstacle,
                     const pcl::PointCloud<PointT>::Ptr& passthrough_rejected,
                     const pcl::PointCloud<PointT>::Ptr& outlier_rejected,
                     const pcl::PointCloud<PointT>::Ptr& obstacle_csf,
                     const pcl::PointCloud<PointT>::Ptr& normal_obstacle,
                     const pcl::PointCloud<PointT>::Ptr& ransac2_obstacle);
    void process(const pcl::PointCloud<PointT>::Ptr& input_cloud, SegmentationOutput& csf_output, SegmentationOutput& ransac1_output, SegmentationOutput& ransac2_output, SegmentationOutput& final_output);

    // صفحهٔ کف RANSAC1 فریم جاری (a,b,c,d)، با نرمال رو به بالا.
    // برای گیت ارتفاع نسبت به کف در obstacle detector استفاده می‌شود.
    bool lastFloorPlane(Eigen::Vector4f& plane) const {
        if (!has_floor_plane_) return false;
        plane = last_floor_plane_;
        return true;
    }

    struct Parameters {
        // ── Enable / Disable مراحل ─────────────────────────────────────────
        bool enable_csf         = true;
        bool enable_voxel       = true;
        bool enable_passthrough = true;
        bool enable_outlier     = true;
        bool enable_ransac1     = true;
        bool enable_ransac2     = true;

        // ── CSF ────────────────────────────────────────────────────────────
        // false = صحنه راست‌گرد (زمین در پایین/حداقل z) — داده فیوژن فعلی
        // true  = نصب معکوس سنسور (زمین در بالا/بیشترین z) → نیاز به فلیپ z
        bool   invert_z         = false;
        double cloth_resolution = 0.4;
        int    rigidness        = 2;
        double time_step        = 0.65;
        double class_threshold  = 0.3;
        int    iterations       = 500;

        // ── Normal filter ──────────────────────────────────────────────────
        int    normal_k_search    = 30;
        double normal_z_threshold = 0.85;

        // ── Voxel ──────────────────────────────────────────────────────────
        double voxel_leaf_x = 0.05;
        double voxel_leaf_y = 0.05;
        double voxel_leaf_z = 0.02;

        // ── PassThrough ────────────────────────────────────────────────────
        double passthrough_min_z = -2.0;
        double passthrough_max_z =  2.0;

        // ── Radius Outlier ─────────────────────────────────────────────────
        double radius_search = 0.5;
        int    min_neighbors = 2;

        // ── RANSAC ─────────────────────────────────────────────────────────
        int    ransac_max_iterations     = 600;
        double ransac_distance_threshold = 0.03;
        double ransac_eps_angle_deg      = 10.0;
        double ransac_inlier_threshold   = 0.04;

        // ── بازیابی اجسام کوتاه (low-band recovery) ───────────────────────
        // CSF هر نقطه زیر class_threshold را زمین می‌گیرد؛ اجسام کوتاه
        // (ابزار، سنگ، لبه پله) این‌طوری بلعیده می‌شوند. اگر low_band_min > 0
        // باشد، بعد از فیت صفحه کف RANSAC، نقاط «زمین» که فاصله‌شان از صفحه
        // در باند [low_band_min, class_threshold) است به مانع برمی‌گردند.
        // مقدار منطقی: کمی بالاتر از نویز صفحه (۰٫۰۴–۰٫۰۵) و کمتر از ارتفاع
        // کوتاه‌ترین جسم هدف.
        double low_band_min = 0.0;   // [m] 0 = خاموش (رفتار قبلی)
    } params;

private:
    GroundSegmentation(const GroundSegmentation&) = delete;
    GroundSegmentation& operator=(const GroundSegmentation&) = delete;

    std::vector<PointT>     valid_points_;

    // آخرین صفحهٔ کف RANSAC1 (نرمال‌شده) — برای بازیابی باند پایین
    Eigen::Vector4f last_floor_plane_ = Eigen::Vector4f::Zero();
    bool            has_floor_plane_  = false;
    std::vector<csf::Point> csf_points_;

    pcl::PointCloud<PointT>::Ptr ground_raw_           = pcl::PointCloud<PointT>::Ptr(new pcl::PointCloud<PointT>);
    pcl::PointCloud<PointT>::Ptr obstacle_csf_         = pcl::PointCloud<PointT>::Ptr(new pcl::PointCloud<PointT>);
    pcl::PointCloud<PointT>::Ptr ground_cloud_         = pcl::PointCloud<PointT>::Ptr(new pcl::PointCloud<PointT>);
    pcl::PointCloud<PointT>::Ptr normal_obstacle_      = pcl::PointCloud<PointT>::Ptr(new pcl::PointCloud<PointT>);
    pcl::PointCloud<PointT>::Ptr cloud_filtered_       = pcl::PointCloud<PointT>::Ptr(new pcl::PointCloud<PointT>);
    pcl::PointCloud<PointT>::Ptr passthrough_rejected_ = pcl::PointCloud<PointT>::Ptr(new pcl::PointCloud<PointT>);
    pcl::PointCloud<PointT>::Ptr cloud_clean_          = pcl::PointCloud<PointT>::Ptr(new pcl::PointCloud<PointT>);
    pcl::PointCloud<PointT>::Ptr outlier_rejected_     = pcl::PointCloud<PointT>::Ptr(new pcl::PointCloud<PointT>);
    pcl::PointCloud<PointT>::Ptr ground_in_obstacle_   = pcl::PointCloud<PointT>::Ptr(new pcl::PointCloud<PointT>);
};


// ╔══════════════════════════════════════════════════════════════╗
// ║               الگوریتم ۲: GEM                               ║
// ║  Grid Elevation Map — بدون CSF و RANSAC                      ║
// ║  مناسب برای لیدارهایی که زمین در بالاست (نصب معکوس)         ║
// ╚══════════════════════════════════════════════════════════════╝

// ── ساختار داخلی سلول شبکه ────────────────────────────────────
struct CellInfo {
    float max_z     = -std::numeric_limits<float>::infinity();
    float min_z     =  std::numeric_limits<float>::infinity();
    float sum_z     = 0.0f;
    int   count     = 0;
    bool  valid     = false;
    float elevation = 0.0f;
};

struct GridKey {
    int ix, iy;
    bool operator==(const GridKey& o) const { return ix == o.ix && iy == o.iy; }
};

struct GridKeyHash {
    size_t operator()(const GridKey& k) const {
        return std::hash<int>()(k.ix) ^ (std::hash<int>()(k.iy) << 16);
    }
};

using ElevationMap = std::unordered_map<GridKey, CellInfo, GridKeyHash>;

class GEMSegmentation {
public:
    GEMSegmentation();
    virtual ~GEMSegmentation() = default;

    void process(const pcl::PointCloud<PointT>::Ptr& input_cloud,
                 SegmentationOutput& gem_output,
                 SegmentationOutput& final_output);

    struct Parameters {
        // ── تنظیمات نصب سنسور ─────────────────────────────────────────────
        // false = صحنه راست‌گرد (زمین در پایین → elevation از min_z سلول)
        // true  = نصب معکوس سنسور (زمین در بالا → elevation از max_z سلول)
        bool  invert_z        = false;
        float lidar_height    = 0.4f;   // [m] فاصله لیدار تا زمین

        // ── GEM ────────────────────────────────────────────────────────────
        float cell_size       = 0.15f;  // [m] اندازه هر سلول شبکه
        float th_ground       = 0.15f;  // [m] حداکثر فاصله از سطح تخمینی زمین
        // ── بازیابی اجسام کوتاه (low-band recovery — همانند CSF) ─────────
        // نقاطی که GEM به‌خاطر th_ground به‌عنوان «زمین» گرفته ولی ارتفاعشان
        // نسبت به elevation سلول در باند [low_band_min, th_ground) است،
        // در واقع سطحِ جسمِ کوتاه‌اند نه کف → به مانع برمی‌گردند.
        // 0 = خاموش (رفتار قبلی). مقدار: کمی بالاتر از نویز صفحه (۰٫۰۴).
        float low_band_min = 0.0f;  // [m]
        float th_height_diff  = 0.30f;  // [m] اختلاف ارتفاع مجاز داخل یک سلول
        int   min_cell_points = 1;      //     حداقل نقطه برای معتبر بودن سلول
        int   smooth_radius   = 1;      //     شعاع صاف‌سازی نقشه ارتفاعی

        // ── Normal filter ──────────────────────────────────────────────────
        int   normal_k_search    = 30;
        float normal_z_threshold = 0.85f;

        // ── Voxel ──────────────────────────────────────────────────────────
        float voxel_leaf_x = 0.05f;
        float voxel_leaf_y = 0.05f;
        float voxel_leaf_z = 0.02f;

        // ── PassThrough (z) ────────────────────────────────────────────────
        // ⚠️ مقدار قبلی [0.8, 2.2] برای نصب معکوس بود و کل زمینِ راست‌گرد
        //    را به obstacle می‌ریخت — برای صحنه راست‌گرد دور باند کف تنظیم شد
        float passthrough_min_z = -0.5f;
        float passthrough_max_z =  0.5f;

        // ── Radius Outlier ─────────────────────────────────────────────────
        float radius_search = 0.5f;
        int   min_neighbors = 2;
    } params;

private:
    GEMSegmentation(const GEMSegmentation&) = delete;
    GEMSegmentation& operator=(const GEMSegmentation&) = delete;

    bool         convertAndFilter(const pcl::PointCloud<PointT>::Ptr& input,
                                  pcl::PointCloud<PointT>::Ptr& output);
    GridKey      toGridKey(float x, float y) const;
    ElevationMap buildElevationMap(const pcl::PointCloud<PointT>::Ptr& cloud);
    void         smoothElevationMap(ElevationMap& em);
    void         runGEM(const pcl::PointCloud<PointT>::Ptr& input,
                        pcl::PointCloud<PointT>::Ptr& ground_out,
                        pcl::PointCloud<PointT>::Ptr& obstacle_out);
    void         applyNormalFilter(const pcl::PointCloud<PointT>::Ptr& ground_raw,
                                   pcl::PointCloud<PointT>::Ptr& ground_cloud,
                                   pcl::PointCloud<PointT>::Ptr& normal_obstacle);
    pcl::PointCloud<PointT>::Ptr voxelDownsample(const pcl::PointCloud<PointT>::Ptr& input);
    void         applyPassThrough(const pcl::PointCloud<PointT>::Ptr& input,
                                  pcl::PointCloud<PointT>::Ptr& filtered,
                                  pcl::PointCloud<PointT>::Ptr& rejected);
    void         applyRadiusOutlierRemoval(const pcl::PointCloud<PointT>::Ptr& input,
                                           pcl::PointCloud<PointT>::Ptr& clean,
                                           pcl::PointCloud<PointT>::Ptr& rejected);
};


// ╔══════════════════════════════════════════════════════════════╗
// ║               الگوریتم ۳: GPF                               ║
// ║  Ground Plane Fitting — برازش تکراری صفحه زمین با SVD        ║
// ║  مناسب برای لیدارهایی که زمین در بالاست (نصب معکوس)         ║
// ╚══════════════════════════════════════════════════════════════╝
class GPFSegmentation {
public:
    GPFSegmentation();
    virtual ~GPFSegmentation() = default;

    bool lastPlane(Eigen::Vector4f& plane) const {
        if (!has_last_plane_) return false;
        plane = last_plane_;
        return true;
    }

    // gpf_output:   خروجی خام GPF قبل از post-processing
    // final_output: خروجی نهایی بعد از normal filter + voxel + passthrough + outlier
    void process(const pcl::PointCloud<PointT>::Ptr& input_cloud,
                 SegmentationOutput& gpf_output,
                 SegmentationOutput& final_output);

    struct Parameters {
        // ── GPF ────────────────────────────────────────────────────────────
        // false = صحنه راست‌گرد (بذر از پایین‌ترین z)
        // true  = نصب معکوس (بذر از بالاترین z — رفتار قبلی)
        bool  invert_z  = false;
        // [m] ارتفاع مورد انتظار کف در فریم پردازش — پایهٔ GPF:
        // ارتفاع نصب سنسور معلوم است (در base_link، کفِ رانش ≈ 0)
        float ground_z_hint = 0.0f;
        int   num_iter  = 5;      //     تعداد تکرار اصلاح صفحه
        int   num_lpr   = 200;    //     (منسوخ — LPR اکنون با هیستوگرام z
                                  //     محاسبه می‌شود؛ فقط برای سازگاری نگه‌داشته شده)
        float th_seeds  = 0.40f;  // [m] آستانه پایین‌تر از LPR برای انتخاب seed
        float th_dist   = 0.20f;  // [m] حداکثر فاصله از صفحه → زمین
        // ── بازیابی اجسام کوتاه (low-band recovery — همانند CSF) ─────────
        // GPF هر نقطه نزدیک‌تر از th_dist به صفحه را زمین می‌گیرد؛ اجسام
        // کوتاه‌تر از th_dist کامل بلعیده می‌شوند. اگر low_band_min > 0
        // باشد، نقاط «زمین» با فاصلهٔ علامت‌دار از صفحه در باند
        // [low_band_min, th_dist) به مانع برمی‌گردند.
        // ⚠️ مانعِ کوتاه‌تر از low_band_min هنوز گم می‌شود (مثل CSF).
        float low_band_min = 0.0f;  // [m]

        // ── Normal filter ──────────────────────────────────────────────────
        int   normal_k_search    = 30;
        float normal_z_threshold = 0.85f;

        // ── Voxel ──────────────────────────────────────────────────────────
        float voxel_leaf_x = 0.05f;
        float voxel_leaf_y = 0.05f;
        float voxel_leaf_z = 0.02f;

        // ── PassThrough (z) ────────────────────────────────────────────────
        // ⚠️ مقدار قبلی [0.8, 2.2] برای نصب معکوس بود — برای صحنه راست‌گرد
        //    دور باند کف (z≈0) تنظیم شد
        float passthrough_min_z = -0.5f;
        float passthrough_max_z =  0.5f;

        // ── Radius Outlier ─────────────────────────────────────────────────
        float radius_search = 0.5f;
        int   min_neighbors = 2;
    } params;

private:
    GPFSegmentation(const GPFSegmentation&) = delete;
    GPFSegmentation& operator=(const GPFSegmentation&) = delete;

    // آخرین صفحهٔ GPF (نرمال‌شده، نرمال رو به بالا) — برای بازیابی باند پایین
    // و تحویل به گیت ارتفاعِ نود فیوژن (همانند CSF::lastFloorPlane)
    Eigen::Vector4f last_plane_ = Eigen::Vector4f::Zero();
    bool            has_last_plane_ = false;

    bool convertAndFilter(const pcl::PointCloud<PointT>::Ptr& input,
                          pcl::PointCloud<PointT>::Ptr& output);
    void runGPF(const pcl::PointCloud<PointT>::Ptr& input,
                pcl::PointCloud<PointT>::Ptr& ground_out,
                pcl::PointCloud<PointT>::Ptr& obstacle_out);
    void applyNormalFilter(const pcl::PointCloud<PointT>::Ptr& ground_raw,
                           pcl::PointCloud<PointT>::Ptr& ground_cloud,
                           pcl::PointCloud<PointT>::Ptr& normal_obstacle);
    pcl::PointCloud<PointT>::Ptr voxelDownsample(const pcl::PointCloud<PointT>::Ptr& input);
    void applyPassThrough(const pcl::PointCloud<PointT>::Ptr& input,
                          pcl::PointCloud<PointT>::Ptr& filtered,
                          pcl::PointCloud<PointT>::Ptr& rejected);
    void applyRadiusOutlierRemoval(const pcl::PointCloud<PointT>::Ptr& input,
                                   pcl::PointCloud<PointT>::Ptr& clean,
                                   pcl::PointCloud<PointT>::Ptr& rejected);
};

#endif // GROUND_SEGMENTATION_HPP_