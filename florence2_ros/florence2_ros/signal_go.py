import json
import threading
import time
import uuid

from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


class SignalGoGate:
    def __init__(self, node, robot_id, confirm_frames, heartbeat_topic, waiting_topic,
                 go_topic, ack_topic, callback_group=None,
                 heartbeat_period_sec=1.0, retry_period_sec=0.5):
        if not robot_id.strip():
            raise ValueError("robot_id が空です")
        self._node = node
        self.robot_id = robot_id.strip()
        self.confirm_frames = max(1, int(confirm_frames))
        self.retry_period_sec = retry_period_sec
        self._lock = threading.Lock()
        self._wait_key = None
        self._streak = 0
        self._reason = ""
        self._pending_go = None
        self._last_publish_at = 0.0
        self._last_rejected = False
        self._accepted = set()
        self._session_id = str(uuid.uuid4())
        self._heartbeat_sequence = 0

        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                         reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE)
        self._heartbeat_pub = node.create_publisher(String, heartbeat_topic, qos)
        self._go_pub = node.create_publisher(String, go_topic, qos)
        node.create_subscription(String, waiting_topic, self._on_waiting, qos,
                                 callback_group=callback_group)
        node.create_subscription(String, ack_topic, self._on_ack, qos,
                                 callback_group=callback_group)
        node.create_timer(heartbeat_period_sec, self._on_heartbeat, callback_group=callback_group)
        node.create_timer(retry_period_sec, self._on_retry, callback_group=callback_group)
        node.get_logger().info(
            f"ゴーサイン連携: robot_id={self.robot_id}, confirm_frames={self.confirm_frames}, "
            f"go={self._go_pub.topic_name}")

    def update(self, ok, reason=""):
        with self._lock:
            self._reason = reason
            if self._wait_key is None or self._wait_key in self._accepted:
                self._streak = 0
                return False
            if self._pending_go is not None and self._key(self._pending_go) == self._wait_key:
                return False
            if not ok:
                self._streak = 0
                return False
            self._streak += 1
            if self._streak < self.confirm_frames:
                return False
            route_id, waypoint_index, request_id = self._wait_key
            self._pending_go = {"robot_id": self.robot_id, "route_id": route_id,
                                "waypoint_index": waypoint_index, "request_id": request_id,
                                "command": "go"}
            self._streak = 0
            self._publish_pending_locked()
        self._node.get_logger().info(
            f"ゴーサイン送信: {reason} route={route_id} waypoint={waypoint_index} "
            f"request_id={request_id}")
        return True

    def status_text(self):
        with self._lock:
            if self._wait_key is None:
                return "GO: waiting for robot"
            if self._wait_key in self._accepted:
                return "GO: accepted"
            if self._pending_go is not None and self._key(self._pending_go) == self._wait_key:
                return "GO: sent; waiting for ACK"
            if self._last_rejected:
                return "GO: rejected by robot"
            if self._streak > 0:
                return f"GO: confirming {self._streak}/{self.confirm_frames}"
            return f"GO: hold ({self._reason})" if self._reason else "GO: hold"

    @staticmethod
    def _key(value):
        return (str(value.get("route_id", "")), value.get("waypoint_index", -1),
                str(value.get("request_id", "")))

    def _decode(self, msg, kind):
        if len(msg.data) > 2048:
            self._node.get_logger().warn(f"{kind} を無視: メッセージが大きすぎます")
            return None
        try:
            value = json.loads(msg.data)
        except json.JSONDecodeError as error:
            self._node.get_logger().warn(f"{kind} を無視: JSON 形式が不正です ({error})")
            return None
        return value if isinstance(value, dict) else None

    def _reset_wait_locked(self, key):
        self._wait_key = key
        self._pending_go = None
        self._streak = 0
        self._last_rejected = False

    def _on_waiting(self, msg):
        value = self._decode(msg, "waiting")
        if value is None or value.get("robot_id") != self.robot_id:
            return
        route_id = value.get("route_id")
        waypoint_index = value.get("waypoint_index")
        request_id = value.get("request_id")
        valid = (value.get("state") == "waiting_for_go" and isinstance(route_id, str) and route_id
                 and type(waypoint_index) is int and waypoint_index >= 0
                 and isinstance(request_id, str))
        if valid:
            try:
                request_id = str(uuid.UUID(request_id))
            except ValueError:
                valid = False
        if not valid:
            self._node.get_logger().warn("waiting を無視: 待機要求の形式が不正です")
            with self._lock:
                self._reset_wait_locked(None)
            return
        key = (route_id, waypoint_index, request_id)
        with self._lock:
            if key == self._wait_key:
                return
            self._reset_wait_locked(key)
            is_new = key not in self._accepted
        if is_new:
            self._node.get_logger().info(
                f"信号待ちを受信: route={route_id} waypoint={waypoint_index} request_id={request_id}")

    def _on_heartbeat(self):
        self._heartbeat_sequence += 1
        self._heartbeat_pub.publish(String(data=json.dumps(
            {"robot_id": self.robot_id, "session_id": self._session_id,
             "sequence": self._heartbeat_sequence}, separators=(",", ":"))))

    def _publish_pending_locked(self):
        if self._pending_go is None:
            return
        self._go_pub.publish(String(data=json.dumps(self._pending_go, separators=(",", ":"))))
        self._last_publish_at = time.monotonic()

    def _on_retry(self):
        with self._lock:
            if (self._pending_go is None
                    or time.monotonic() - self._last_publish_at < self.retry_period_sec):
                return
            if self._key(self._pending_go) != self._wait_key:
                self._pending_go = None
                return
            self._publish_pending_locked()

    def _on_ack(self, msg):
        value = self._decode(msg, "ack")
        if value is None or value.get("robot_id") != self.robot_id:
            return
        if (type(value.get("waypoint_index")) is not int or not isinstance(value.get("route_id"), str)
                or not isinstance(value.get("request_id"), str)):
            return
        key = self._key(value)
        with self._lock:
            if self._pending_go is None or key != self._key(self._pending_go):
                return
            accepted = value.get("accepted")
            if accepted is True:
                self._accepted.add(key)
                self._pending_go = None
            elif accepted is False:
                self._pending_go = None
                self._last_rejected = True
            else:
                return
        if accepted:
            self._node.get_logger().info(f"ロボットがゴーサインを受理: route={key[0]} waypoint={key[1]}")
        else:
            self._node.get_logger().warn(f"ゴーサイン拒否: reason={value.get('reason', 'unknown')}")
