#!/usr/bin/env python3
import json
import signal
import threading
import time

import cv2
import numpy as np
import rclpy
import torch
from cv_bridge import CvBridge
from PIL import Image as PILImage
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from sensor_msgs.msg import Image
from std_msgs.msg import String
from transformers import AutoProcessor, Florence2ForConditionalGeneration
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from florence2_ros.signal_go import ServiceGoGate, SignalGoGate

TL_VEHICLE_TASK = "<TRAFFIC_LIGHT_MASK_VEHICLE>"

TASKS_WITH_TEXT = {
    "<CAPTION_TO_PHRASE_GROUNDING>",
    "<REFERRING_EXPRESSION_SEGMENTATION>",
    "<REGION_TO_SEGMENTATION>",
    "<OPEN_VOCABULARY_DETECTION>",
    "<REGION_TO_CATEGORY>",
    "<REGION_TO_DESCRIPTION>",
}


class Florence2Node(Node):
    def __init__(self):
        super().__init__("florence2_node")

        self.declare_parameter("model_id", "florence-community/Florence-2-base")
        self.declare_parameter("task", "<OD>")
        self.declare_parameter("text_input", "")
        self.declare_parameter("process_rate", 2.0)
        self.declare_parameter("max_new_tokens", 1024)
        self.declare_parameter("num_beams", 3)
        self.declare_parameter("publish_annotated", True)
        self.declare_parameter("annotate_every_frame", True)
        self.declare_parameter(
            "mask_rects", [0.0, 0.0, 0.0, 0.0],
            ParameterDescriptor(dynamic_typing=True,
                                description="推論入力で黒く塗る矩形 [x1,y1,x2,y2,...]"),
        )
        self.declare_parameter("max_box_area_ratio", 1.0)
        self.declare_parameter("traffic_light_mode", False)
        self.declare_parameter("tl_label", "traffic light")
        self.declare_parameter("vehicle_labels", ["car", "truck", "bus", "motorcycle"])
        self.declare_parameter("tl_mask_width", 0.5)
        self.declare_parameter("tl_mask_left_ratio", 0.7)
        self.declare_parameter("tl_keep_top_ratio", 0.42)
        self.declare_parameter("tl_hold_sec", 2.0)
        self.declare_parameter("tl_min_lit_ratio", 0.03)
        self.declare_parameter("tl_skip_without_mask", True)
        self.declare_parameter("tl_total_waypoints", 0)
        self.declare_parameter("tl_left_ratio_before_half", 0.8)
        self.declare_parameter("tl_left_ratio_after_half", 0.2)
        self.declare_parameter("tl_trigger_topic", "/traffic_light/trigger")
        self.declare_parameter("tl_before_half_services", ["/mission/control_B1"])
        self.declare_parameter("tl_after_half_services", ["/mission/control_B2"])
        self.declare_parameter("tl_source", "florence")
        self.declare_parameter("tl_yolo_topic", "/traffic_light/yolo")
        self.declare_parameter("tl_yolo_min_conf", 0.4)
        self.declare_parameter("tl_yolo_classes", ["Trafficlight_red", "Trafficlight_blue",
                                                   "Trafficlight_green"])
        self.tl_last = None
        self.yolo_last = None
        self.yolo_seq = 0
        self.yolo_red_conf = 0.0
        self.declare_parameter("go_enable", False)
        self.declare_parameter("go_robot_id", "orne_box")
        self.declare_parameter("go_class", "Trafficlight_blue")
        self.declare_parameter("go_min_confidence", 0.8)
        self.declare_parameter(
            "go_min_vehicle_height", 0.0,
            ParameterDescriptor(description="これ以下の高さの車両bboxはゴー判定で無視する。"
                                            "1.0以下なら画像高さに対する比率、超えるならピクセル"))
        self.declare_parameter("go_confirm_frames", 3)
        self.declare_parameter("go_heartbeat_topic", "/traffic_signal/heartbeat")
        self.declare_parameter("go_waiting_topic", "/traffic_signal/waiting")
        self.declare_parameter("go_topic", "/traffic_signal/go")
        self.declare_parameter("go_ack_topic", "/traffic_signal/ack")
        self.declare_parameter("go_mode", "topic")
        self.declare_parameter("go_service", "/waypoint_sender_node/next_wp")
        self.declare_parameter("go_active_topic", "/traffic_light/active")
        self.declare_parameter("go_control_service", "")
        self.add_on_set_parameters_callback(self._on_set_params)

        model_id = self.get_parameter("model_id").value
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.get_logger().info(f"Loading {model_id} on {self.device} ...")
        self.model = Florence2ForConditionalGeneration.from_pretrained(
            model_id, dtype=self.dtype
        ).to(self.device).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.get_logger().info("Model loaded.")

        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest_msg = None
        self.last_value = None

        self.pub_result = self.create_publisher(String, "~/result", 10)
        self.pub_det = self.create_publisher(Detection2DArray, "~/detections", 10)
        self.pub_img = self.create_publisher(Image, "~/annotated_image", 10)
        self.pub_masked = self.create_publisher(Image, "~/masked_image", 10)
        self.sub = self.create_subscription(
            Image, "image", self._on_image, qos_profile_sensor_data,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

        self.sub_yolo = self.create_subscription(
            String, self.get_parameter("tl_yolo_topic").value, self._on_yolo, 10,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

        self.trigger_service = None
        self.create_subscription(
            String, self.get_parameter("tl_trigger_topic").value, self._on_trigger,
            QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                       reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.TRANSIENT_LOCAL),
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

        self.waypoint = None
        self.create_subscription(
            String, self.get_parameter("go_waiting_topic").value, self._on_waiting,
            QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                       reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.VOLATILE),
            callback_group=MutuallyExclusiveCallbackGroup(),
        )

        self.go_gate = None
        if self.get_parameter("go_enable").value:
            gp = lambda name: self.get_parameter(name).value
            mode = gp("go_mode")
            if mode == "service":
                self.go_gate = ServiceGoGate(
                    self, gp("go_confirm_frames"), gp("go_service"), gp("go_active_topic"),
                    gp("go_control_service"), callback_group=MutuallyExclusiveCallbackGroup())
            elif mode == "topic":
                self.go_gate = SignalGoGate(
                    self, gp("go_robot_id"), gp("go_confirm_frames"), gp("go_heartbeat_topic"),
                    gp("go_waiting_topic"), gp("go_topic"), gp("go_ack_topic"),
                    callback_group=MutuallyExclusiveCallbackGroup())
            else:
                raise ValueError(f'go_mode は "service" か "topic": {mode}')

        rate = self.get_parameter("process_rate").value
        period = 1.0 / rate if rate > 0 else 0.001
        self.timer = self.create_timer(
            period, self._on_timer, callback_group=MutuallyExclusiveCallbackGroup()
        )
        self.get_logger().info(
            f"task={self.get_parameter('task').value} "
            f"text_input='{self.get_parameter('text_input').value}' "
            f"subscribing to {self.sub.topic_name}"
        )

    def _on_set_params(self, params):
        for p in params:
            if p.name == "model_id":
                return SetParametersResult(successful=False, reason="model_id は起動時のみ指定可能")
            if p.name.startswith("go_") and p.name not in ("go_class", "go_min_confidence",
                                                                   "go_min_vehicle_height"):
                return SetParametersResult(successful=False, reason=f"{p.name} は起動時のみ指定可能")
            if p.name == "tl_yolo_topic":
                return SetParametersResult(successful=False, reason="tl_yolo_topic は起動時のみ指定可能")
            if p.name == "tl_source" and p.value not in ("florence", "yolo"):
                return SetParametersResult(successful=False, reason='tl_source は "florence" か "yolo"')
            if p.name == "process_rate":
                return SetParametersResult(successful=False, reason="process_rate は起動時のみ指定可能")
            if p.name == "task" and not (p.value.startswith("<") and p.value.endswith(">")):
                return SetParametersResult(successful=False, reason="task は '<OD>' のような形式で指定")
            if p.name == "mask_rects":
                reason = self._check_mask_rects(p.value)
                if reason:
                    return SetParametersResult(successful=False, reason=reason)
        return SetParametersResult(successful=True)

    @staticmethod
    def _check_mask_rects(value):
        if isinstance(value, (str, bytes)) or not hasattr(value, "__len__"):
            return "mask_rects は [x1, y1, x2, y2, ...] の4の倍数個の数値で指定"
        value = list(value)
        if len(value) % 4 != 0:
            return "mask_rects は [x1, y1, x2, y2, ...] の4の倍数個の数値で指定"
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0
                   for v in value):
            return "mask_rects の値は0以上の数値で指定"
        return None

    def _filter_large_boxes(self, value, shape):
        limit = float(self.get_parameter("max_box_area_ratio").value)
        if limit >= 1.0 or not isinstance(value, dict) or not value.get("bboxes"):
            return value
        h, w = shape[:2]
        keep = [i for i, (x1, y1, x2, y2) in enumerate(value["bboxes"])
                if abs(x2 - x1) * abs(y2 - y1) <= limit * w * h]
        if len(keep) == len(value["bboxes"]):
            return value
        out = dict(value)
        for key in ("bboxes", "labels", "bboxes_labels"):
            if isinstance(value.get(key), list) and len(value[key]) == len(value["bboxes"]):
                out[key] = [value[key][i] for i in keep]
        return out

    def _apply_mask(self, img):
        values = list(self.get_parameter("mask_rects").value or [])
        if self._check_mask_rects(values):
            return img
        h, w = img.shape[:2]
        out = None
        for i in range(0, len(values), 4):
            rect = values[i:i + 4]
            if all(v <= 1.0 for v in rect):
                rect = [rect[0] * w, rect[1] * h, rect[2] * w, rect[3] * h]
            x1, x2 = sorted((int(round(rect[0])), int(round(rect[2]))))
            y1, y2 = sorted((int(round(rect[1])), int(round(rect[3]))))
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            if out is None:
                out = img.copy()
            keep = out.copy()
            out = np.zeros_like(out)
            out[y1:y2, x1:x2] = keep[y1:y2, x1:x2]

        return img if out is None else out

    def _effective_task(self):
        if self.get_parameter("traffic_light_mode").value:
            return TL_VEHICLE_TASK
        return self.get_parameter("task").value

    def _on_waiting(self, msg):
        try:
            value = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(value, dict) or value.get("robot_id") != self.get_parameter("go_robot_id").value:
            return
        index = value.get("waypoint_index")
        if type(index) is not int or index < 0:
            return
        total = value.get("total_waypoints", value.get("waypoint_count"))
        with self.lock:
            self.waypoint = (index, total if type(total) is int and total > 0 else None)

    def _on_trigger(self, msg):
        with self.lock:
            changed = msg.data != self.trigger_service
            self.trigger_service = msg.data
        if changed:
            ratio, _, why = self._mask_left_ratio()
            self.get_logger().info(f"マスク左比率 {ratio:.2f} ({why})")

    def _mask_left_ratio(self):
        with self.lock:
            waypoint = self.waypoint
            trigger = self.trigger_service
        if trigger:
            if trigger in (self.get_parameter("tl_before_half_services").value or []):
                return float(self.get_parameter("tl_left_ratio_before_half").value), None, f"service {trigger}"
            if trigger in (self.get_parameter("tl_after_half_services").value or []):
                return float(self.get_parameter("tl_left_ratio_after_half").value), None, f"service {trigger}"
        default = float(self.get_parameter("tl_mask_left_ratio").value)
        if waypoint is None:
            return default, None, "no waypoint"
        index, total = waypoint
        if total is None:
            total = int(self.get_parameter("tl_total_waypoints").value)
        if total <= 0:
            return default, index, "tl_total_waypoints not set"
        diff = index - total / 2.0
        if diff < 0:
            return float(self.get_parameter("tl_left_ratio_before_half").value), index, f"{index}-{total}/2<0"
        if diff > 0:
            return float(self.get_parameter("tl_left_ratio_after_half").value), index, f"{index}-{total}/2>0"
        return default, index, f"{index}-{total}/2=0"

    def _tl_mask_region(self, tl_box, shape):
        h, w = shape[:2]
        cx = (tl_box[0] + tl_box[2]) / 2.0
        width = float(self.get_parameter("tl_mask_width").value) * w
        left = self._mask_left_ratio()[0]
        x1 = int(round(max(0.0, cx - width * left)))
        x2 = int(round(min(float(w), cx + width * (1.0 - left))))
        keep_y = int(round(float(self.get_parameter("tl_keep_top_ratio").value) * h))
        return x1, x2, max(0, min(h, keep_y))

    @staticmethod
    def _apply_tl_mask(img, region):
        x1, x2, keep_y = region
        out = img.copy()
        keep = out.copy()
        out = np.zeros_like(out)
        out[:, x1:x2] = keep[:, x1:x2]
        h, w = out.shape[:2]
        ratio = 4.0
        cx, half = (x1 + x2) / 2.0, (x2 - x1) / 2.0
        for y in range(keep_y, h):
            t = (y - keep_y) / max(1, h - 1 - keep_y)
            r = 1.0 + (ratio - 1.0) * t
            bx1 = max(0, int(round(cx - half * r)))
            bx2 = min(w, int(round(cx + half * r)))
            out[y, bx1:bx2] = keep[y, bx1:bx2]
        return out

    @staticmethod
    def _lamp_color(img, box):
        h, w = img.shape[:2]
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        crop = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if crop.size == 0:
            return None, 0.0
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        bright = (val > 180) & (sat > 90)
        n = float(hue.size)
        red = float((bright & ((hue < 12) | (hue > 165))).sum()) / n
        green = float((bright & (hue > 70) & (hue < 110)).sum()) / n
        return ("red", red) if red >= green else ("green", green)

    def _on_yolo(self, msg):
        try:
            data = json.loads(msg.data)
            iw = float(data.get("image", {}).get("width") or data["source_width"])
            ih = float(data.get("image", {}).get("height") or data["source_height"])
            preds = data.get("predictions", [])
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            self.get_logger().warn(f"YOLO 結果を読めません: {e}", throttle_duration_sec=5.0)
            return
        min_conf = float(self.get_parameter("tl_yolo_min_conf").value)
        classes = set(self.get_parameter("tl_yolo_classes").value or [])
        cands = [p for p in preds
                 if float(p.get("confidence", 0.0)) >= min_conf
                 and (not classes or p.get("class") in classes)]
        with self.lock:
            self.yolo_seq += 1
            self.yolo_red_conf = max([float(p.get("confidence", 0.0)) for p in preds
                                      if "red" in str(p.get("class", "")).lower()] or [0.0])
            if not cands:
                return
            best = max(cands, key=lambda p: float(p["width"]) * float(p["height"]))
            x, y = float(best["x"]), float(best["y"])
            bw, bh = float(best["width"]), float(best["height"])
            self.yolo_last = {
                "box": [(x - bw / 2) / iw, (y - bh / 2) / ih, (x + bw / 2) / iw, (y + bh / 2) / ih],
                "class": best.get("class"),
                "conf": float(best.get("confidence", 0.0)),
                "time": time.time(),
                "seq": self.yolo_seq,
            }

    def _yolo_traffic_light(self, shape):
        h, w = shape[:2]
        with self.lock:
            last, seq = self.yolo_last, self.yolo_seq
        hold = float(self.get_parameter("tl_hold_sec").value)
        if last is None or time.time() - last["time"] > hold:
            return None, "none", None, None, None
        box = [last["box"][0] * w, last["box"][1] * h, last["box"][2] * w, last["box"][3] * h]
        source = "yolo" if last["seq"] == seq else "held"
        name = str(last["class"] or "").lower()
        color = "red" if "red" in name else "green" if ("blue" in name or "green" in name) \
            else "yellow" if "yellow" in name else None
        return box, source, color, last["class"], last["conf"]

    def _run_traffic_light_mode(self, img):
        h, w = img.shape[:2]
        if self.get_parameter("tl_source").value == "yolo":
            tl_box, tl_source, tl_color, tl_class, tl_conf = self._yolo_traffic_light(img.shape)
            return self._mask_and_detect_vehicles(img, tl_box, tl_source, tl_color, {
                "traffic_light_class": tl_class, "traffic_light_conf": tl_conf})
        tl_label = self.get_parameter("tl_label").value
        first = self._run(PILImage.fromarray(img), "<OD>", "").get("<OD>", {})
        tl_boxes = [b for b, l in zip(first.get("bboxes", []), first.get("labels", []))
                    if l == tl_label]
        min_lit = float(self.get_parameter("tl_min_lit_ratio").value)
        lit = []
        for b in tl_boxes:
            color, ratio = self._lamp_color(img, b)
            if min_lit <= 0.0 or ratio >= min_lit:
                lit.append((b, color))
        tl_color = None
        now = time.time()
        if lit:
            tl_box, tl_color = max(lit, key=lambda bc: abs(bc[0][2] - bc[0][0]) * abs(bc[0][3] - bc[0][1]))
            self.tl_last = (tl_box, now)
            tl_source = "detected"
        elif (self.tl_last is not None and
              now - self.tl_last[1] <= float(self.get_parameter("tl_hold_sec").value)):
            tl_box = self.tl_last[0]
            tl_source = "held"
        else:
            tl_box, tl_source = None, "none"
        return self._mask_and_detect_vehicles(
            img, tl_box, tl_source, tl_color,
            {"traffic_light_rejected": len(tl_boxes) - len(lit)})

    def _mask_and_detect_vehicles(self, img, tl_box, tl_source, tl_color, extra):
        h, w = img.shape[:2]
        region = self._tl_mask_region(tl_box, img.shape) if tl_box is not None else None
        if region is None and self.get_parameter("tl_skip_without_mask").value:
            value = {"bboxes": [], "labels": [], "traffic_light": None,
                     "traffic_light_source": tl_source, "traffic_light_color": None,
                     "mask_region": None, "florence_skipped": True}
            value.update(extra)
            return value, None
        second_in = self._apply_tl_mask(img, region) if region is not None else img
        second = self._run(PILImage.fromarray(second_in), "<OD>", "").get("<OD>", {})

        wanted = set(self.get_parameter("vehicle_labels").value or [])
        pairs = [(b, l) for b, l in zip(second.get("bboxes", []), second.get("labels", []))
                 if l in wanted]
        value = {
            "bboxes": [b for b, _ in pairs],
            "labels": [l for _, l in pairs],
            "traffic_light": tl_box,
            "traffic_light_source": tl_source,
            "traffic_light_color": tl_color,
            "mask_region": None if region is None else {
                "x1": region[0], "x2": region[1], "keep_y": region[2],
                "width": w, "height": h,
                "outline": self._mask_outline(region, img.shape)},
        }
        if region is not None:
            ratio, index, why = self._mask_left_ratio()
            value["mask_region"].update(
                {"left_ratio": ratio, "waypoint_index": index, "ratio_reason": why})
        value.update(extra)
        return value, second_in

    def _mask_outline(self, region, shape):
        white = np.full((shape[0], shape[1], 3), 255, dtype=np.uint8)
        kept = (self._apply_tl_mask(white, region)[..., 0] > 0).astype(np.uint8)
        contours, _ = cv2.findContours(kept, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for c in contours:
            c = cv2.approxPolyDP(c, 2.0, True)
            polys.append(c.reshape(-1, 2).tolist())
        return polys

    def _on_image(self, msg):
        with self.lock:
            self.latest_msg = msg
            last = self.last_value
        if not (self.get_parameter("publish_annotated").value
                and self.get_parameter("annotate_every_frame").value):
            return
        try:
            vis = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().error(f"cv_bridge error: {e}", throttle_duration_sec=5.0)
            return
        if last is not None and last[0] == self._effective_task():
            vis = self._draw(vis, last[1])
        img_msg = self.bridge.cv2_to_imgmsg(vis, encoding="bgr8")
        img_msg.header = msg.header
        self.pub_img.publish(img_msg)

    def _on_timer(self):
        with self.lock:
            msg, self.latest_msg = self.latest_msg, None
        if msg is not None:
            self._process(msg)

    @torch.inference_mode()
    def _run(self, image, task, text_input):
        prompt = task + text_input if task in TASKS_WITH_TEXT else task
        inputs = self.processor(text=prompt, images=image, return_tensors="pt").to(
            self.device, self.dtype
        )
        ids = self.model.generate(
            **inputs,
            max_new_tokens=self.get_parameter("max_new_tokens").value,
            num_beams=self.get_parameter("num_beams").value,
            do_sample=False,
        )
        text = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
        return self.processor.post_process_generation(text, task=task, image_size=image.size)

    def _process(self, msg):
        task = self._effective_task()
        text_input = self.get_parameter("text_input").value
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
        except Exception as e:
            self.get_logger().error(f"cv_bridge error: {e}")
            return

        t0 = time.time()
        try:
            masked = self._apply_mask(cv_img)
            if task == TL_VEHICLE_TASK:
                value, masked = self._run_traffic_light_mode(masked)
            else:
                result = self._run(PILImage.fromarray(masked), task, text_input)
                value = result.get(task, result)
            if masked is not None and self.pub_masked.get_subscription_count() > 0:
                masked_msg = self.bridge.cv2_to_imgmsg(masked, encoding="rgb8")
                masked_msg.header = msg.header
                self.pub_masked.publish(masked_msg)
        except Exception as e:
            if not rclpy.ok():
                return
            self.get_logger().error(f"inference error ({task}): {e}")
            return
        dt = time.time() - t0
        value = self._filter_large_boxes(value, cv_img.shape)
        if self.go_gate is not None and task == TL_VEHICLE_TASK:
            ok, reason = self._go_condition(value, cv_img.shape[0])
            self.go_gate.update(ok, reason)
            value["go_ok"] = ok
            value["go_reason"] = reason
            value["go_status"] = self.go_gate.status_text()
        self.get_logger().debug(f"{task} {dt:.3f}s: {value}")
        with self.lock:
            self.last_value = (task, value)

        out = String()
        out.data = json.dumps(
            {"stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
             "task": task, "text_input": text_input, "inference_sec": dt, "result": value},
            ensure_ascii=False, default=float,
        )
        self.pub_result.publish(out)

        if isinstance(value, dict) and "bboxes" in value:
            self.pub_det.publish(self._to_detections(msg.header, value))

        if (self.get_parameter("publish_annotated").value
                and not self.get_parameter("annotate_every_frame").value):
            vis = self._draw(cv2.cvtColor(cv_img, cv2.COLOR_RGB2BGR), value)
            img_msg = self.bridge.cv2_to_imgmsg(vis, encoding="bgr8")
            img_msg.header = msg.header
            self.pub_img.publish(img_msg)

    def _go_condition(self, value, img_h):
        if self.get_parameter("tl_source").value != "yolo":
            return False, "tl_source is not yolo"
        if value.get("traffic_light_source") != "yolo":
            return False, f"no traffic light ({value.get('traffic_light_source')})"
        go_class = self.get_parameter("go_class").value
        cls, conf = value.get("traffic_light_class"), value.get("traffic_light_conf") or 0.0
        if cls != go_class:
            return False, f"light={cls}"
        min_conf = float(self.get_parameter("go_min_confidence").value)
        if conf < min_conf:
            return False, f"{cls} {conf:.2f}<{min_conf:.2f}"
        red_conf = self.yolo_red_conf
        if red_conf >= min_conf:
            return False, f"red also detected {red_conf:.2f}"
        min_h = float(self.get_parameter("go_min_vehicle_height").value)
        if 0.0 < min_h <= 1.0:
            min_h *= img_h
        heights = [abs(y2 - y1) for _, y1, _, y2 in (value.get("bboxes") or [])]
        vehicles = [hh for hh in heights if hh > min_h]
        ignored = len(heights) - len(vehicles)
        if vehicles:
            return False, f"vehicles={len(vehicles)} (max h={max(vehicles):.0f}px > {min_h:.0f}px)"
        note = f", ignored {ignored} small (h<={min_h:.0f}px)" if ignored else ""
        return True, f"{cls} {conf:.2f}, no vehicles{note}"

    @staticmethod
    def _to_detections(header, value):
        arr = Detection2DArray()
        arr.header = header
        labels = value.get("labels") or value.get("bboxes_labels") or []
        for i, (x1, y1, x2, y2) in enumerate(value["bboxes"]):
            det = Detection2D()
            det.header = header
            det.bbox.center.position.x = (x1 + x2) / 2.0
            det.bbox.center.position.y = (y1 + y2) / 2.0
            det.bbox.size_x = float(x2 - x1)
            det.bbox.size_y = float(y2 - y1)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = labels[i] if i < len(labels) else ""
            hyp.hypothesis.score = 1.0
            det.results.append(hyp)
            arr.detections.append(det)
        return arr

    @staticmethod
    def _draw(img, value):
        color = (0, 255, 0)
        if isinstance(value, str):
            cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
            cv2.putText(img, value[:120], (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            return img
        if not isinstance(value, dict):
            return img
        region = value.get("mask_region")
        if region:
            sx = img.shape[1] / float(region["width"])
            sy = img.shape[0] / float(region["height"])
            polys = [np.round(np.array(p, dtype=np.float64) * [sx, sy]).astype(np.int32)
                     for p in region.get("outline", []) if len(p) >= 2]
            if polys:
                cv2.polylines(img, polys, True, (0, 0, 255), 2)
        tl = value.get("traffic_light")
        if tl:
            tx1, ty1, tx2, ty2 = map(int, tl)
            cv2.rectangle(img, (tx1, ty1), (tx2, ty2), (0, 255, 255), 2)
            src = value.get("traffic_light_source", "")
            lamp = value.get("traffic_light_color")
            cv2.putText(img, f"traffic light ({src}{', ' + lamp if lamp else ''})",
                        (tx1, max(ty1 - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        go = value.get("go_status")
        if go:
            text = f"{go} | {value.get('go_reason', '')}"
            cv2.rectangle(img, (0, 0), (min(img.shape[1], 12 + 9 * len(text)), 26), (0, 0, 0), -1)
            cv2.putText(img, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 0) if value.get("go_ok") else (0, 200, 255), 1)
        labels = value.get("labels") or value.get("bboxes_labels") or value.get("polygons_labels") or []
        for i, b in enumerate(value.get("bboxes", [])):
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            if i < len(labels) and labels[i]:
                cv2.putText(img, str(labels[i]), (x1, max(y1 - 5, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        for i, q in enumerate(value.get("quad_boxes", [])):
            pts = np.array(q, dtype=np.int32).reshape(-1, 2)
            cv2.polylines(img, [pts], True, color, 2)
            if i < len(labels):
                cv2.putText(img, str(labels[i]).replace("</s>", ""), tuple(pts[0]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        for obj_polys in value.get("polygons", []):
            for poly in obj_polys:
                pts = np.array(poly, dtype=np.int32).reshape(-1, 2)
                if len(pts) >= 3:
                    overlay = img.copy()
                    cv2.fillPoly(overlay, [pts], color)
                    img = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)
                    cv2.polylines(img, [pts], True, color, 2)
        return img


def main(args=None):
    rclpy.init(args=args)
    node = Florence2Node()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
