import os
import shlex

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

_SHARE = get_package_share_directory("florence2_ros")
_DEFAULT_SRC = os.path.abspath(os.path.join(_SHARE, "..", "..", "..", "..", "src"))


def _is_true(value):
    return value.strip().lower() in ("true", "1", "yes", "on")


def _launch_setup(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    src = arg("ws_src")
    tl_dir = os.path.join(src, "traffic_light_detection")
    image_topic = arg("image_topic")
    use_tl = _is_true(arg("use_traffic_light"))
    unbuffered = {"PYTHONUNBUFFERED": "1"}
    actions = []

    tl_python = arg("traffic_light_python") or os.path.join(tl_dir, ".venv", "bin", "python")
    if use_tl and not os.path.exists(tl_python):
        actions.append(LogInfo(msg=(
            f"[WARN] 信号検出用 python が見つかりません: {tl_python}\n"
            "       信号検出は起動せず、カメラ画像は ROS にだけ流します。\n"
            "       venv を作るか traffic_light_python:=<python のパス> を指定してください。"
        )))
        use_tl = False

    bag = arg("bag").strip()
    if bag:
        bag = os.path.abspath(os.path.expanduser(bag))
        if not os.path.exists(bag):
            actions.append(LogInfo(msg=f"[WARN] rosbag が見つかりません: {bag}"))
    use_camera = _is_true(arg("use_camera")) and not bag
    triggers = [t.strip() for t in arg("trigger_service").split(",") if t.strip()]
    trigger = triggers[0] if triggers else ""
    bag_cmd = ["ros2", "bag", "play", bag] + shlex.split(arg("bag_args"))
    if bag and not trigger:
        actions.append(ExecuteProcess(cmd=bag_cmd, name="rosbag_play", output="screen"))

    sender_cmd = [
        "python3", os.path.join(tl_dir, "camera_image_sender.py"),
        "--camera", arg("camera"),
        "--interval", arg("interval"),
        "--ros-topic", image_topic,
        "--width", arg("width"),
        "--height", arg("height"),
        "--fps", arg("fps"),
        "--fourcc", arg("fourcc"),
    ]
    sender_cmd.append("--no-http")
    if use_camera and not trigger:
        actions.append(ExecuteProcess(
            cmd=sender_cmd, cwd=tl_dir, name="camera_image_sender",
            output="screen", additional_env=unbuffered,
        ))

    if trigger and (bag or use_camera):
        source_cmd, label = ((bag_cmd, "rosbag 再生") if bag else (sender_cmd, "カメラ送信"))
        actions.append(Node(
            package="florence2_ros",
            executable="tl_source_control",
            name="tl_source_control",
            output="screen",
            parameters=[{
                "service_names": triggers,
                "command": shlex.join(source_cmd),
                "cwd": tl_dir,
                "label": label,
                "autostart": _is_true(arg("trigger_autostart")),
            }],
        ))

    if use_tl:
        tl_args = shlex.split(arg("traffic_light_args"))
        if "--ros-go" in tl_args:
            tl_args.remove("--ros-go")
            actions.append(LogInfo(msg=(
                "[WARN] traffic_light_args の --ros-go は無視します。ゴーサインは florence2_node が"
                "送ります（config の go_enable / go_robot_id など）。")))
        actions.append(ExecuteProcess(
            cmd=[tl_python, os.path.join(tl_dir, "traffic_light_realtime_detect.py"),
                 "--ros-input", image_topic] + tl_args,
            cwd=tl_dir, name="traffic_light_detect",
            output="screen", additional_env=unbuffered,
        ))

    if _is_true(arg("use_florence2")):
        fl_python = arg("florence2_python") or os.path.join(src, "florence2_venv", "bin", "python")
        fl_overrides = {}
        if arg("tl_source"):
            fl_overrides["tl_source"] = arg("tl_source")
        if arg("go_mode"):
            fl_overrides["go_mode"] = arg("go_mode")
        if trigger:
            fl_overrides["go_control_service"] = trigger
        else:
            actions.append(LogInfo(msg=(
                "[INFO] trigger_service が空なので、カメラ/rosbag はすぐに起動します。"
                "go_mode=service の場合ゴーサインは送られません。")))
        actions.append(Node(
            package="florence2_ros",
            executable="florence2_node",
            name="florence2_node",
            exec_name="florence2_node",
            output="screen",
            prefix=fl_python,
            parameters=[arg("config"), fl_overrides],
            remappings=[("image", image_topic)],
        ))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("ws_src", default_value=_DEFAULT_SRC,
                              description="florence2_ws/src のパス"),
        DeclareLaunchArgument("use_camera", default_value="true",
                              description="USBカメラ送信を起動するか（rosbag 再生時は false）"),
        DeclareLaunchArgument("bag", default_value="",
                              description="指定するとこの rosbag を再生し、カメラは起動しない"),
        DeclareLaunchArgument("bag_args", default_value="",
                              description='ros2 bag play への追加引数 例: "--loop --rate 0.5"'),
        DeclareLaunchArgument("trigger_service", default_value="/mission/control_B1,/mission/control_B2",
                              description="指定すると std_srvs/SetBool サービスを提供し、true でカメラ/rosbag を起動、"
                                          "false で停止。カンマ区切りで複数可。空にするとカメラ/rosbag をすぐ起動"),
        DeclareLaunchArgument("trigger_autostart", default_value="false",
                              description="trigger_service 使用時、サービスを待たずに最初から起動するか"),
        DeclareLaunchArgument("camera", default_value="0", description="USBカメラ番号（/dev/videoN の N）"),
        DeclareLaunchArgument("width", default_value="1280"),
        DeclareLaunchArgument("height", default_value="720"),
        DeclareLaunchArgument("fps", default_value="30"),
        DeclareLaunchArgument("fourcc", default_value="MJPG",
                              description="カメラの画素形式（YUYV は高解像度で FPS が落ちる）"),
        DeclareLaunchArgument("interval", default_value="0.01", description="画像送信間隔[秒]"),
        DeclareLaunchArgument("image_topic", default_value="/image_raw"),
        DeclareLaunchArgument("use_traffic_light", default_value="true",
                              description="信号検出(YOLO26)を起動するか"),
        DeclareLaunchArgument("traffic_light_python", default_value="",
                              description="信号検出用 python（空なら traffic_light_detection/.venv/bin/python）"),
        DeclareLaunchArgument("traffic_light_args", default_value="",
                              description='信号検出への追加引数 例: "--device cpu"'),
        DeclareLaunchArgument("use_florence2", default_value="true"),
        DeclareLaunchArgument("florence2_python", default_value="",
                              description="Florence-2 用 python（空なら src/florence2_venv/bin/python）"),
        DeclareLaunchArgument("config",
                              default_value=os.path.join(_SHARE, "config", "florence2.yaml")),
        DeclareLaunchArgument("go_mode", default_value="",
                              description='ゴーサイン方式: "service"(next_wp Trigger) / "topic"（空なら config の値）'),
        DeclareLaunchArgument("tl_source", default_value="",
                              description='信号機の位置: "yolo" / "florence"（空なら config の値）'),
        OpaqueFunction(function=_launch_setup),
    ])
