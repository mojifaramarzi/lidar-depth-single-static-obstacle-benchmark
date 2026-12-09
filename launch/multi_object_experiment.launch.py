# multi_object_experiment.launch.py — ارزیابی سه جسم (1m, 1m, 2.5m) با یک دستور
#
# اجرا:
#   ros2 bag play <bag> --clock
#   ros2 launch fusion_obstacle multi_object_experiment.launch.py
#
# ■ نکته: distances_m فاصلهٔ «اولیهٔ هر جسم در لحظهٔ شروع حرکت» است.
#   اگر ربات ایستاست، APPROACH_SPEED = 0.0 بگذارید (سناریوی STATIC و
#   expected_i = d0_i ثابت می‌شود).
import os
from launch import LaunchDescription
from launch.actions import ExecuteProcess, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

TF_LAUNCH = os.path.expanduser('~/ros2_ws/src/fusion_obstacle/launch/all_sensors_tf.launch_after.py')
CONFIG    = os.path.expanduser('~/ros2_ws/src/fusion_obstacle/config/obstacle_detection_multi3.yaml')
FAKE_ODOM = os.path.expanduser('~/ros2_ws/fake_odom_publisher.py')
DOCTOR    = os.path.expanduser('~/ros2_ws/stamp_doctor.py')

# ── تنظیمات آزمایش ─────────────────────────────────────────────────────
START_TIME     = 1790342387.0
# ■ با سه جسم (دو تا در 1m) سرعت را کم بگیرید تا پنجرهٔ ارزیابی طولانی شود.
#   0.0 = ربات ایستا (STATIC). 0.2-0.3 m/s برای approach توصیه می‌شود.
APPROACH_SPEED = 0.3        # [m/s] باید با --vx فیک‌ادومتری یکی باشد
# ■ فاصلهٔ اولیهٔ هر جسم در لحظهٔ START_TIME [m]
DISTANCES_M    = [1.0, 1.0, 2.5]
EXPERIMENT_ID  = 'EXP_MULTI3_001'
ALGORITHM      = 'csf'


def generate_launch_description():
    return LaunchDescription([
        # ۱) TFهای ساکن سنسورها
        IncludeLaunchDescription(PythonLaunchDescriptionSource(TF_LAUNCH)),

        # ۲) odom مصنوعی — اگر APPROACH_SPEED=0 همچنان اجرا شود ضرری ندارد
        ExecuteProcess(cmd=[
            'python3', FAKE_ODOM,
            '--vx', str(APPROACH_SPEED), '--axis', 'x',
            '--start-time', str(START_TIME),
            '--ros-args', '-p', 'use_sim_time:=true']),

        # ۳) نرمال‌ساز stampها به دامنهٔ /clock
        ExecuteProcess(cmd=[
            'python3', DOCTOR,
            '/airy1/points', '/airy2/points', '/camera/camera/depth/color/points',
            '--ros-args', '-p', 'use_sim_time:=true']),

        # ۴) نود فیوژن
        Node(
            package='fusion_obstacle',
            executable='ground_segmentation_fusion_node',
            parameters=[
                CONFIG,
                {'lidar1_topic': '/fix/airy1/points'},
                {'lidar2_topic': '/fix/airy2/points'},
                {'depth_topic': '/fix/camera/camera/depth/color/points'},
                {'depth_stamp_shift_ms': 0.0},
                {'use_sim_time': True},
            ],
            output='screen'),

        # ۵) نود ارزیابی — distances_m لیست سه جسم
        Node(
            package='fusion_obstacle',
            executable='evaluation_node',
            parameters=[{
                'algorithm': ALGORITHM,
                'experiment_id': EXPERIMENT_ID,
                'sensor': 'fusion_2lidar_1depth',
                'scenario': 'multi3_approach' if APPROACH_SPEED > 0 else 'multi3_static',
                'distances_m': DISTANCES_M,          # ← جدید: لیست چند جسم
                'distance_m': -1.0,                  # ← legacy، استفاده نمی‌شود
                'approach_speed': APPROACH_SPEED,
                'motion_start_time': START_TIME,
                # ── A1/A2: اجسام GT و ROI (مقادیر را با موقعیت واقعی در base_link
                #    مطابقت بده — به علامت x توجه کن!) ──
                'object_x_m': [-1.0, -1.0, -2.5],
                'object_y_m': [0.0, 0.0, 0.0],
                'roi_radius_xy': 0.5,
                'roi_z_min': -0.2,
                'roi_z_max': 1.0,
                'fp_roi_x': [-6.0, 6.0],
                'fp_roi_y': [-3.0, 3.0],
                'fp_roi_z': [-0.5, 2.0],
                'raw_obstacle_topic': '/obstacle_raw_precluster',
                'use_sim_time': True,
            }],
            output='screen'),
    ])
