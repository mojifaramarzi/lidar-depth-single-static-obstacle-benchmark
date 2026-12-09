#ifndef GROUND_SEGMENTATION_FUSION_ROS_HPP_
#define GROUND_SEGMENTATION_FUSION_ROS_HPP_

/******************************************************************************
 * Ground Segmentation + Obstacle Detection — Fusion Node
 *  نسخهٔ قابل‌پیکربندی: ۱ تا ۳ سنسور (۲ لیدار + ۱ دوربین عمق)
 *
 * سنسورها (طبق all_sensors_tf.launch.py):
 *   لیدار ۱ → frame: airy1_link  (z=1.50, متمایل)   topic: /airy1/points
 *   لیدار ۲ → frame: airy2_link  (z=0.00, نزدیک کف) topic: /airy2/points
 *   دوربین عمق → frame: camera_depth_optical_frame   topic: /camera/camera/depth/color/points
 *
 * هر سنسور با پارامتر enable_lidar1 / enable_lidar2 / enable_depth قابل
 * فعال/غیرفعال کردن است — برای اعتبارسنجی تک‌سنسوره (مثلاً فقط یک RoboSense)
 * بدون تغییر در بقیهٔ pipeline (سگمنتشن + تشخیص مانع + مارکرها یکسان می‌ماند).
 *
 * هم‌زمانی سنسورها: قبل از فیوژن، اختلاف stamp پیام‌های سنسورهای فعال با
 * پارامتر max_sync_diff [s] کنترل می‌شود؛ فریم‌هایی با اختلاف بیش از آستانه
 * رد و شمرده می‌شوند (قبلاً فقط «آخرین پیام» هر سنسور بدون هیچ کنترلی ترکیب
 * می‌شد و فیوژن غیرهم‌زمان ممکن بود).
 *
 * تبدیل TF: ابتدا ترانسفورم در زمان stamp پیام خوانده می‌شود؛ اگر در دسترس
 * نبود (مثلاً TF استاتیک قدیمی)، آخرین ترانسفورم موجود استفاده می‌شود.
 *
 * الگوریتم‌ها: csf / gem / gpf
 *
 * معماری فیوژن (پیش‌فرض fusion.segment_per_sensor=true):
 *   ابتدا ground/obstacle segmentation برای هر سنسور به‌صورت مستقل انجام
 *   می‌شود؛ سپس فقط obstacle cloudها در فریم مشترک ادغام شده و clustering/OBB
 *   روی خروجی ادغام‌شده اجرا می‌گردد. با false رفتار قبلی (raw fusion قبل از
 *   segmentation) حفظ می‌شود. علاوه بر این، در حالت پیش‌فرض obstacle دوربین
 *   فقط با شواهد obstacle لیدار در همان ناحیه تأیید می‌شود؛ مانع LiDAR-only
 *   حذف نمی‌شود، اما Camera-only به‌تنهایی خروجی جدید نمی‌سازد.
 *
 * خروجی‌های obstacle:
 *   /obstacle_markers  ← جعبه‌های 3D (OBB) + شناسه track در RViz2
 *   /obstacle_poses    ← مرکز هر مانع
 *
 * Obstacle Detection:
 *   فیلتر چگالی پلاری + Adaptive Euclidean Clustering + OBB + ردیابی
 *
 * دیباگ (obs.debug_mode:=true):
 *   لاگ [DEBUG] per-cluster: تعداد نقاط، ابعاد OBB، فاصله، و دلیل دقیق
 *   قبول/رد (TOO_SHORT / TOO_TALL / TOO_WIDE / WALL / ...) — برای پاسخ به
 *   «چرا جعبه در نیمی از فریم‌ها رد می‌شود».
 *   /debug/obstacle_after_polar  ← ابر obstacle بعد از فیلتر پلاری
 *   /debug/rejected_clusters     ← نقاط کلاسترهای ردشده (قابل دیدن در RViz)
 ******************************************************************************/

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/float64.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <geometry_msgs/msg/pose_array.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_sensor_msgs/tf2_sensor_msgs.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/passthrough.h>
#include <mutex>
#include <chrono>

#include "ground_segmentation.hpp"
#include "obstacle_detection.hpp"

using PointT = pcl::PointXYZ;

struct FusionSegmentationOutput {
    pcl::PointCloud<PointT>::Ptr ground;
    pcl::PointCloud<PointT>::Ptr obstacle;
    Eigen::Vector4f floor_plane = Eigen::Vector4f::Zero();
    bool            has_floor_plane = false;
    FusionSegmentationOutput() {
        ground   = pcl::PointCloud<PointT>::Ptr(new pcl::PointCloud<PointT>);
        obstacle = pcl::PointCloud<PointT>::Ptr(new pcl::PointCloud<PointT>);
    }
};

// ============================================================
//  Plugin Interface
// ============================================================
class FusionAlgorithmPlugin {
public:
    virtual ~FusionAlgorithmPlugin() = default;
    virtual std::string getName() const = 0;
    virtual void declareParameters(rclcpp::Node* node) = 0;
    virtual void fetchParameters(rclcpp::Node* node) = 0;
    virtual void process(const pcl::PointCloud<PointT>::Ptr& input,
                         FusionSegmentationOutput& output) = 0;
};

class CSFFusionPlugin : public FusionAlgorithmPlugin {
public:
    std::string getName() const override { return "csf"; }
    void declareParameters(rclcpp::Node* node) override;
    void fetchParameters(rclcpp::Node* node) override;
    void process(const pcl::PointCloud<PointT>::Ptr& input,
                 FusionSegmentationOutput& output) override;
private:
    GroundSegmentation seg_;
};

class GEMFusionPlugin : public FusionAlgorithmPlugin {
public:
    std::string getName() const override { return "gem"; }
    void declareParameters(rclcpp::Node* node) override;
    void fetchParameters(rclcpp::Node* node) override;
    void process(const pcl::PointCloud<PointT>::Ptr& input,
                 FusionSegmentationOutput& output) override;
private:
    GEMSegmentation seg_;
};

class GPFFusionPlugin : public FusionAlgorithmPlugin {
public:
    std::string getName() const override { return "gpf"; }
    void declareParameters(rclcpp::Node* node) override;
    void fetchParameters(rclcpp::Node* node) override;
    void process(const pcl::PointCloud<PointT>::Ptr& input,
                 FusionSegmentationOutput& output) override;
private:
    GPFSegmentation seg_;
};

// ============================================================
//  Fusion + Obstacle Detection Node
// ============================================================
class GroundSegmentationFusionNode : public rclcpp::Node {
public:
    GroundSegmentationFusionNode();

private:
    // شناسهٔ سنسورها (برای محافظت در برابر پردازش مجدد پیام تکراری)
    enum class SensorId : int { LIDAR1 = 0, LIDAR2 = 1, DEPTH = 2, COUNT = 3 };

    std::unique_ptr<FusionAlgorithmPlugin> createPlugin(const std::string& name);

    void lidar1Callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
    void lidar2Callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
    void depthCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
    void tryProcessFusion();

    // قبول/رد پیام بر اساس stamp + تشخیص پخش مجدد bag (--loop / replay)
    bool acceptMessage(const rclcpp::Time& stamp,
                       SensorId sensor,
                       const std::string& frame_id);

    void detectObstacles(const pcl::PointCloud<PointT>::Ptr& obstacle_cloud,
                         const std_msgs::msg::Header& header);

    void declareObstacleParameters();
    void fetchObstacleParameters();

    pcl::PointCloud<PointT>::Ptr transformCloud(
        const sensor_msgs::msg::PointCloud2& msg,
        const std::string& source_frame,
        const std::string& target_frame);

    pcl::PointCloud<PointT>::Ptr voxelDownsample(
        const pcl::PointCloud<PointT>::Ptr& cloud, double leaf_size);

    pcl::PointCloud<PointT>::Ptr cropByRange(
        const pcl::PointCloud<PointT>::Ptr& cloud, double max_range);

    pcl::PointCloud<PointT>::Ptr cropByZMin(
        const pcl::PointCloud<PointT>::Ptr& cloud, double z_min);

    // PassThrough روی ابر فیوژن‌شده — یک فیلتر با فیلد و بازهٔ داده‌شده
    pcl::PointCloud<PointT>::Ptr applyPassThrough(
        const pcl::PointCloud<PointT>::Ptr& cloud,
        const std::string& field,
        double min_val,
        double max_val);

    // خوشه‌های obstacle دوربین فقط با شواهد obstacle لیدار تأیید می‌شوند؛
    // مانع LiDAR-only همچنان معتبر می‌ماند.
    pcl::PointCloud<PointT>::Ptr filterDepthObstaclesByLidar(
        const pcl::PointCloud<PointT>::Ptr& depth_obstacles,
        const pcl::PointCloud<PointT>::Ptr& lidar_obstacles);

    void publishCloud(
        const std_msgs::msg::Header& header,
        const pcl::PointCloud<PointT>::Ptr& cloud,
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr& pub);

    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar1_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar2_sub_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr depth_sub_;

    std::unique_ptr<FusionAlgorithmPlugin> algorithm_;
    std::string algorithm_name_;

    // ── Publishers ───────────────────────────────────────────────────────
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr fused_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr ground_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr obstacle_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr algo_ground_pub_;
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr algo_obstacle_pub_;

    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr obstacle_markers_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr obstacle_poses_pub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr board_poses_pub_;   // فقط صفحه‌ها
    rclcpp::Publisher<geometry_msgs::msg::PoseArray>::SharedPtr box_poses_pub_;     // فقط جعبه‌ها
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr seg_runtime_pub_;  // runtime سگمنتاسیون [ms]
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr pipeline_runtime_pub_;  // کل پردازش: شروع چرخه تا انتشار مارکرها [ms]
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr raw_precluster_pub_; // /obstacle_raw_precluster — نقاط obstacle قبل از کلاسترینگ (همیشه فعال، برای ارزیابی raw FP)

    // ── Publishers دیباگ (فقط وقتی obs.debug_mode=true معنا دارند) ────────
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr debug_polar_pub_;    // /debug/obstacle_after_polar
    rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr debug_rejected_pub_; // /debug/rejected_clusters

    // ── Parameters ───────────────────────────────────────────────────────
    std::string lidar1_topic_;     // پیش‌فرض: /airy1/points  (frame: airy1_link)
    std::string lidar2_topic_;     // پیش‌فرض: /airy2/points  (frame: airy2_link)
    std::string depth_topic_;      // پیش‌فرض: /camera/camera/depth/color/points
    std::string target_frame_;     // پیش‌فرض: base_link (باید با فریم فایل‌های GT یکی باشد)
    bool   enable_lidar1_ = true;  // فعال‌سازی هر سنسور — برای اعتبارسنجی تک‌سنسوره
    bool   enable_lidar2_ = true;  //   (مثلاً فقط enable_lidar1=true → یک RoboSense)
    bool   enable_depth_  = true;
    double max_sync_diff_ = 0.0;     // [s] حداکثر اختلاف stamp سنسورهای فعال (≤0 = off)
    double lidar_voxel_leaf_;
    double depth_voxel_leaf_;
    double depth_max_range_ = 3.0;   // [m] برد مؤثر دوربین عمق (0 = بدون محدودیت)
    double max_range_;             // [m] حذف نقاط دورتر از این (ROI)
    double z_min_crop_;            // [m] حذف نقاط پایین‌تر از این (−1000 = غیرفعال)
    bool   use_passthrough_ = true;  // فیلتر ۱ (فعال/غیرفعال)
    std::string passthrough_field_ = "z"; // نام فیلد ۱ ("x" | "y" | "z")
    double passthrough_min_ = -0.5;  // حد پایین بازهٔ ۱
    double passthrough_max_ =  1.5;  // حد بالای بازهٔ ۱
    bool   use_passthrough2_ = true; // فیلتر ۲
    std::string passthrough2_field_ = "x";
    double passthrough2_min_ = -5.0;
    double passthrough2_max_ = -1.0;
    bool   use_passthrough3_ = true; // فیلتر ۳
    std::string passthrough3_field_ = "y";
    double passthrough3_min_ = -1.0;
    double passthrough3_max_ =  1.5;
    double min_process_interval_;  // [s] حداقل فاصله بین دو پردازش (throttle)

    // ── obstacle-cloud-level fusion ─────────────────────────────────────
    bool   segment_per_sensor_ = true;       // true: segmentation جداگانه، سپس ادغام obstacleها
    double floor_plane_max_tilt_deg_ = 30.0; // صفحه کف بیش از این انحراف نباید داشته باشد
    double floor_plane_max_offset_   = 1.0;  // [m] حداکثر فاصله کف از مبدأ در z

    // Camera→LiDAR confirmation: مانع LiDAR-only حذف نمی‌شود، اما مانع
    // Camera-only فقط در صورت وجود شواهد لیدار در همان ناحیه وارد خروجی می‌شود.
    bool   confirm_depth_with_lidar_       = true;
    double depth_cluster_tolerance_        = 0.25; // [m] خوشه‌بندی نقاط obstacle دوربین
    int    depth_min_cluster_points_       = 3;    // حداقل نقاط هر خوشه obstacle دوربین
    double depth_confirm_radius_xy_        = 0.35; // [m] شعاع تطابق افقی با مانع لیدار
    double depth_confirm_max_dz_           = 0.30; // [m] حداکثر اختلاف ارتفاع با مانع لیدار
    int    depth_confirm_min_lidar_points_ = 2;    // حداقل نقاط obstacle لیدار برای تأیید

    // ── آمار هم‌زمانی ────────────────────────────────────────────────────
    long   sync_skip_count_    = 0;  // فریم‌های ردشده به‌خاطر اختلاف stamp بیش از حد
    long   sync_ok_count_      = 0;  // فریم‌های پردازش‌شده با هم‌زمانی معتبر
    double sync_diff_sum_ms_   = 0.0;  // مجموع اختلاف stampها (برای گزارش میانگین)
    double sync_diff_max_ms_   = 0.0;  // بدترین اختلاف stamp دیده‌شده

    // ── Obstacle Detection ───────────────────────────────────────────────
    ObstacleDetector obstacle_detector_;
    bool   obs_debug_mode_ = true;   // لاگ [DEBUG] per-cluster + تاپیک‌های /debug/...
    rclcpp::Time last_obstacle_stamp_{0, 0, RCL_ROS_TIME};
    bool has_last_stamp_ = false;

    rclcpp::Time last_process_time_{0, 0, RCL_ROS_TIME};   // برای throttle
    bool has_last_process_ = false;

    // آخرین پیام هر سنسور + آخرین استamp پردازش‌شدهٔ آن سنسور
    // (تا پیام‌های تکراری/قدیمی یک سنسور باعث پردازش مجدد همان داده نشوند؛
    //  در صورت برگشت استamp (پخش مجدد bag) در acceptMessage ریست می‌شود)
    sensor_msgs::msg::PointCloud2::SharedPtr latest_lidar1_msg_;
    sensor_msgs::msg::PointCloud2::SharedPtr latest_lidar2_msg_;
    sensor_msgs::msg::PointCloud2::SharedPtr latest_depth_msg_;
    rclcpp::Time last_fused_stamp_[static_cast<int>(SensorId::COUNT)] = {
        rclcpp::Time(0, 0, RCL_ROS_TIME),
        rclcpp::Time(0, 0, RCL_ROS_TIME),
        rclcpp::Time(0, 0, RCL_ROS_TIME)};
    std::mutex buffer_mutex_;
};

#endif // GROUND_SEGMENTATION_FUSION_ROS_HPP_
