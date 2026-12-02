import os
import shlex
import signal
import subprocess
import threading

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool
from std_srvs.srv import SetBool


class SourceControlNode(Node):
    def _publish_active(self, value):
        if rclpy.ok(context=self.context):
            self._active_pub.publish(Bool(data=value))

    def __init__(self):
        super().__init__("tl_source_control")
        self.declare_parameter("service_name", "/mission/control_B")
        self.declare_parameter("command", "")
        self.declare_parameter("cwd", "")
        self.declare_parameter("label", "image source")
        self.declare_parameter("stop_timeout_sec", 5.0)
        self.declare_parameter("autostart", False)
        self.declare_parameter("active_topic", "/traffic_light/active")
        self.command = shlex.split(self.get_parameter("command").value)
        if not self.command:
            raise ValueError("command が空です")
        self.cwd = self.get_parameter("cwd").value or None
        self.label = self.get_parameter("label").value
        self.stop_timeout = float(self.get_parameter("stop_timeout_sec").value)
        self._lock = threading.Lock()
        self._proc = None
        self._active_pub = self.create_publisher(
            Bool, self.get_parameter("active_topic").value,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._publish_active(False)
        service_name = self.get_parameter("service_name").value
        self._srv = self.create_service(SetBool, service_name, self._on_control)
        self.create_timer(1.0, self._watch)
        self.get_logger().info(
            f"{self._srv.srv_name} (std_srvs/SetBool) を待機中: true で {self.label} を起動、false で停止")
        if self.get_parameter("autostart").value:
            self._start()

    def _running(self):
        return self._proc is not None and self._proc.poll() is None

    def _start(self):
        if self._running():
            return "既に動作中"
        try:
            self._proc = subprocess.Popen(self.command, cwd=self.cwd, start_new_session=True,
                                          env=dict(os.environ, PYTHONUNBUFFERED="1"))
        except OSError as error:
            self._proc = None
            raise RuntimeError(f"{self.label} の起動に失敗: {error}") from error
        self.get_logger().info(f"{self.label} を起動 (pid={self._proc.pid}): {shlex.join(self.command)}")
        self._publish_active(True)
        return "動作中"

    def _stop(self):
        proc = self._proc
        self._proc = None
        self._publish_active(False)
        if proc is None or proc.poll() is not None:
            return "停止中"
        for sig, wait in ((signal.SIGINT, self.stop_timeout), (signal.SIGTERM, 2.0), (signal.SIGKILL, 2.0)):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                proc.wait(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                continue
        self.get_logger().info(f"{self.label} を停止")
        return "停止中"

    def _on_control(self, request, response):
        with self._lock:
            try:
                response.message = self._start() if request.data else self._stop()
                response.success = True
            except RuntimeError as error:
                self.get_logger().error(str(error))
                response.success = False
                response.message = str(error)
        return response

    def _watch(self):
        with self._lock:
            if self._proc is not None and self._proc.poll() is not None:
                self.get_logger().warn(f"{self.label} が終了しました (code={self._proc.returncode})")
                self._proc = None
                self._publish_active(False)

    def shutdown(self):
        with self._lock:
            self._stop()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = SourceControlNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.shutdown()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
