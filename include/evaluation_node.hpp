#ifndef EVALUATION_NODE_HPP_
#define EVALUATION_NODE_HPP_

/******************************************************************************
 * EvaluationNode — نود ارزیابی (با ROI/GT برای نرخ کشف و FP)
 *
 * کاملاً مجزا از نودهای پردازش؛ subscribe می‌کند:
 *
 *   input_topic    ← ابر ورودی پردازش (/fused_cloud یا ابر خام سنسور)
 *   ground_topic   ← /ground_cloud
 *   obstacle_topic ← /obstacle_cloud
 *   markers_topic  ← /obstacle_markers  (جعبه‌های OBB)
 *   raw_topic      ← /obstacle_raw_precluster (نقاط obstacle قبل از کلاسترینگ)
 *
 * تعریف ROI و معیارها (A1):
 *   - هر جسم GT یک سیلندر است: مرکز (gt_x[i], gt_y[i])، شعاع roi_radius_xy،
 *     بازه‌ی z در [roi_z_min, roi_z_max].
 *   - Detected: مرکز هندسی مارکر CUBE داخل سیلندر جسم (چند مارکر روی یک
 *     جسم = یک detection).
 *   - FP (کلاستر): مارکر داخل «ناحیه‌ی آزاد» ولی خارج همه‌ی سیلندرها.
 *   - ناحیه‌ی آزاد: جعبه‌ی fp_roi_{x,y,z}{_min,_max}؛ مارکرهای خارج آن
 *     شمرده نمی‌شوند (outside_roi).
 *   - Raw FP points (A3): نقاط raw_topic داخل ناحیه‌ی آزاد و خارج همه‌ی
 *     سیلندرها — پیش‌از کلاسترینگ.
 *
 * پشتیبانی چند جسم (A2): پارامترهای distances_m / object_x_m / object_y_m.
 *
 * خروجی‌ها در:  output_dir/<experiment_id>/
 *   frames.csv  timing.csv  summary.txt
 * و یک ردیف جمع در: output_dir/results_table.csv (با ستون‌های detection_rate،
 * FP و raw FP — A4).
 ******************************************************************************/

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/float64.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>

#include <cstdint>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <unordered_set>
#include <vector>

#include "metrics.hpp"

// پیام همراه با زمان wall-clock رسیدن (برای latency و پشتیبانی از --loop)
template <typename T>
struct Timed {
    T msg;
    double arrival_sec = 0.0;   // steady_clock هنگام دریافت
};

class EvaluationNode : public rclcpp::Node
{
public:
    EvaluationNode();
    ~EvaluationNode() override = default;

    // پس از توقف rclcpp::spin صدا زده می‌شود تا summary و جدول نتایج نوشته شود
    void writeSummaryAndClose();

private:
    struct InputArrival {
        std::uint64_t id = 0;
        rclcpp::Time stamp;
        sensor_msgs::msg::PointCloud2 msg;
        double arrival_sec = 0.0;
    };

    // ── callback ها ────────────────────────────────────────────────────────
    void inputCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
    void groundCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
    void obstacleCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
    void rawCallback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
    void markersCallback(const visualization_msgs::msg::MarkerArray::SharedPtr msg);
    void segRuntimeCallback(const std_msgs::msg::Float64::SharedPtr msg);
    void pipelineRuntimeCallback(const std_msgs::msg::Float64::SharedPtr msg);

    // ── همگام‌سازی پیام‌ها با stamp مشترک ─────────────────────────────────
    void tryProcessFrame();
    template <typename MsgT>
    const Timed<MsgT>* findByStamp(const std::map<rclcpp::Time, Timed<MsgT>>& buf,
                                   const rclcpp::Time& stamp, double tol) const;

    // ── اجرای ارزیابی روی یک فریم همگام ────────────────────────────────────
    void processFrame(const InputArrival& arrival,
                      const Timed<sensor_msgs::msg::PointCloud2>* ground,
                      const Timed<sensor_msgs::msg::PointCloud2>* obstacle,
                      const Timed<visualization_msgs::msg::MarkerArray>* markers,
                      const Timed<sensor_msgs::msg::PointCloud2>* raw);

    // ── خروجی ──────────────────────────────────────────────────────────────
    void openCsvFiles();

    // ── پارامترها ──────────────────────────────────────────────────────────
    std::string algorithm_;   // نام الگوریتم (gem/gpf/csf) — فقط برای جدول نتایج
    std::string experiment_id_;
    std::string output_dir_;
    std::string input_topic_;
    std::string ground_topic_;
    std::string obstacle_topic_;
    std::string markers_topic_;
    std::string raw_topic_;          // A3 — تاپیک نقاط قبل از کلاسترینگ؛ خالی = غیرفعال
    double sync_tol_;        // [s]
    double distance_m_;      // فاصلهٔ nominal جسم از دوربین عمق [m] (-1 = نامشخص)
    bool   use_x_distance_ = false;  // true = فاصله/خطا فقط روی محور x محاسبه شود
    int    expected_frames_ = 0;     // تعداد فریم‌های bag؛ 0 = استفاده از فریم‌های ثبت‌شده
    bool   dedup_by_stamp_ = false;  // true = در پخش --loop bag، stamp تکراری دوباره شمرده نشود
    std::string sensor_;     // برچسب سنسور/پیکربندی
    std::string scenario_;   // برچسب سناریو

    // ── GT / ROI (A1, A2) ──────────────────────────────────────────────────
    std::vector<double> gt_x_;       // مختصات x اجسام GT در base_link
    std::vector<double> gt_y_;       // مختصات y اجسام GT در base_link
    double roi_radius_xy_ = 0.5;     // [m] شعاع سیلندر ROI هر جسم
    std::vector<double> ign_x_, ign_y_;  // نواحی ثابت شناخته‌شده (مثلاً مخروط/سه‌پایه) که FP حساب نشوند
    double ign_radius_xy_ = 0.3;     // [m]
    double roi_z_min_ = -0.2;        // [m]
    double roi_z_max_ = 1.0;         // [m]
    // ناحیه‌ی آزاد صحنه — فقط داخل آن FP معنا دارد
    double fp_x_min_ = -6.0, fp_x_max_ = 6.0;
    double fp_y_min_ = -3.0, fp_y_max_ = 3.0;
    double fp_z_min_ = -0.5, fp_z_max_ = 2.0;

    // ── بافر پیام‌ها ───────────────────────────────────────────────────────
    std::vector<InputArrival> input_arrivals_;
    std::map<rclcpp::Time, Timed<sensor_msgs::msg::PointCloud2>> ground_buf_;
    std::map<rclcpp::Time, Timed<sensor_msgs::msg::PointCloud2>> obstacle_buf_;
    std::map<rclcpp::Time, Timed<sensor_msgs::msg::PointCloud2>> raw_buf_;
    std::map<rclcpp::Time, Timed<visualization_msgs::msg::MarkerArray>> markers_buf_;
    std::unordered_set<std::uint64_t> processed_ids_;
    std::unordered_set<std::int64_t> processed_stamps_;   // برای dedup_by_stamp
    std::uint64_t next_arrival_id_ = 1;

    // ── داده‌های جمع‌شده برای summary ─────────────────────────────────────
    std::vector<double> latency_ms_vec_;
    std::vector<double> e2e_latency_ms_vec_;   // fused_cloud -> markers
    long n_input_received_ = 0;
    long n_dedup_skipped_  = 0;
    std::vector<double> pipeline_ms_vec_;   // کل پردازش: شروع چرخه تا مارکرها
    std::vector<double> seg_rt_ms_vec_;   // runtime اندازه‌گیری‌شده داخل نود segmentation
    std::vector<int>    det_count_vec_;   // تعداد مارکرهای معتبر داخل صحنه در هر فریم
    std::vector<double> det_range_vec_;   // میانگین فاصلهٔ xy تشخیص‌های تطبیق‌یافته [m]
    std::vector<double> range_err_vec_;   // خطای فاصله نسبت به GT تطبیق‌یافته [m]
    std::vector<long>   n_input_vec_;     // تعداد نقاط ابر ورودی در هر فریم
    std::vector<long>   n_ground_vec_;
    std::vector<long>   n_obstacle_vec_;
    long frame_count_   = 0;
    long latency_invalid_n_ = 0; // نمونه‌های منفی (تحویل نامرتب زیر فشار صف)

    // ── A1/A4: آمار detection / FP ─────────────────────────────────────────
    std::vector<std::vector<int>> det_flags_vec_; // پرچم detected هر جسم در هر فریم
    std::vector<int>  fp_cluster_vec_;            // تعداد FP کلاستر در هر فریم
    std::vector<int>  outside_roi_vec_;           // مارکرهای خارج ناحیه‌ی آزاد
    std::vector<long> raw_fp_vec_;                // raw FP points در هر فریم (-1 = ناموجود)

    // ── فایل‌ها ────────────────────────────────────────────────────────────
    std::ofstream f_frames_, f_timing_, f_summary_;
    std::string exp_dir_;
    bool files_open_ = false;
    bool table_header_written_ = false;

    // ── Subscriber ها ──────────────────────────────────────────────────────
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_input_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_ground_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_obstacle_;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr sub_raw_;
    rclcpp::Subscription<visualization_msgs::msg::MarkerArray>::SharedPtr sub_markers_;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr sub_seg_rt_;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr sub_pipeline_rt_;
};

#endif // EVALUATION_NODE_HPP_
